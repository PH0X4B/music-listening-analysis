"""Build a deterministic reranker sample from the outer training history only."""

import argparse
import json
import random
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

outer = import_module(".06_split_interactions" if __package__ else "06_split_interactions", __package__)
SAMPLE_SIZE = 1000
SAMPLE_SEED = 42
HOLDOUT_SEED = 43
OUTPUT = outer.paths.SAMPLE_INNER
FULL = outer.paths.INNER
FULL_USERS = 115780


def build_sample(source=outer.SPLIT / "train.tsv", destination=OUTPUT, full=False):
    if destination.exists():
        raise FileExistsError(f"Reuse the existing inner split: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as scratch:
        output = Path(scratch) / "split"
        output.mkdir()
        with duckdb.connect(str(Path(scratch) / "work.db"), config={"threads": 4, "memory_limit": "4GB"}) as db:
            db.read_csv(str(source), delimiter="\t", header=True, columns=outer.COLUMNS).create_view("history")
            users = [row[0] for row in db.sql("SELECT DISTINCT user_id FROM history ORDER BY user_id").fetchall()]
            sample = users if full else random.Random(SAMPLE_SEED).sample(users, SAMPLE_SIZE)
            db.execute("CREATE TABLE cohort AS SELECT unnest(?) AS user_id", [sample])
            db.execute("""
                CREATE TABLE ranked AS
                SELECT user_id, track_id, count, row_number() OVER (
                    PARTITION BY user_id ORDER BY hash(?, user_id, track_id), track_id
                ) AS pos
                FROM history JOIN cohort USING (user_id)
            """, [HOLDOUT_SEED])
            groups, smallest, rows, pairs = db.execute("""
                SELECT count(*), min(n), sum(n), sum(tracks) FROM (
                    SELECT user_id, count(*) AS n, count(DISTINCT track_id) AS tracks
                    FROM ranked GROUP BY user_id
                )
            """).fetchall()[0]
            if full and rows != 49_776_262:
                raise ValueError("Unexpected hash42 training size.")
            if groups != (FULL_USERS if full else SAMPLE_SIZE) or smallest < 3 or rows != pairs:
                raise ValueError("Expected at least three distinct tracks and unique pairs per sampled user.")
            for stage, held_out in (("train", False), ("validation", True)):
                db.sql("""
                    SELECT user_id, track_id, count FROM ranked
                    WHERE (pos = 1) = ? ORDER BY user_id, track_id
                """, params=[held_out]).write_csv(str(output / f"{stage}.tsv"), sep="\t", header=True)
            stats = dict(sample_seed=None if full else SAMPLE_SEED, holdout_seed=HOLDOUT_SEED, duckdb=duckdb.__version__,
                         users=groups, sampled_rows=rows, train_rows=rows - groups, target_rows=groups,
                         min_history=smallest - 1)
            (output / "metrics.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
        output.rename(destination)
    print(f"Saved {groups:,} targets and {rows - groups:,} history rows to {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    full = parser.parse_args().full
    build_sample(destination=FULL if full else OUTPUT, full=full)
