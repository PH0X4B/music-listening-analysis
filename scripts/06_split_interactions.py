"""Rebuild the shared, deterministic per-user split using DuckDB."""

import argparse
import bz2
import csv
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory

import duckdb

if __package__:
    from . import project_paths as paths
else:
    import project_paths as paths

DATA = paths.DATA
RAW = DATA / "raw" / "userid_trackid_count.tsv.bz2"
SPLIT = paths.OUTER
SOURCE_ROWS = 50_016_042
SEED = 42
COLUMNS = {"user_id": "VARCHAR", "track_id": "VARCHAR", "count": "BIGINT"}


def build_split(source=RAW, destination=SPLIT, expected_rows=SOURCE_ROWS):
    if destination.exists():
        raise FileExistsError(f"Reuse the existing split: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as scratch:
        work = Path(scratch)
        if source.suffix == ".bz2":
            with bz2.open(source, "rb") as compressed, (work / "raw.tsv").open("wb") as plain:
                copyfileobj(compressed, plain, length=4 << 20)
            source = work / "raw.tsv"

        with source.open(encoding="utf-8", newline="") as file:
            if next(csv.reader(file, delimiter="\t"), None) != list(COLUMNS):
                raise ValueError("Unexpected listening table header.")
        output = work / "split"
        output.mkdir()
        with duckdb.connect(str(work / "work.db"), config={"threads": 4, "memory_limit": "3GB"}) as db:
            db.read_csv(str(source), delimiter="\t", header=True, columns=COLUMNS).create_view("raw")
            db.execute("""
                CREATE TABLE assigned AS
                SELECT user_id, track_id, count,
                       CASE WHEN history_size < 5 THEN 'excluded'
                            WHEN pos = 1 THEN 'validation'
                            WHEN pos = 2 THEN 'test' ELSE 'train' END AS stage
                FROM (
                    SELECT *, count(*) OVER (PARTITION BY user_id) AS history_size,
                           row_number() OVER (
                               PARTITION BY user_id ORDER BY hash(?, user_id, track_id), track_id
                           ) AS pos
                    FROM raw
                )
            """, [SEED])
            sizes = dict(db.sql("SELECT stage, count(*) FROM assigned GROUP BY stage").fetchall())
            if sum(sizes.values()) != expected_rows:
                raise ValueError(f"Expected {expected_rows:,} source rows.")
            eligible = sizes.get("validation", 0)
            if not eligible:
                raise ValueError("No user has at least five tracks.")
            for stage in ("train", "validation", "test"):
                records = db.sql("""
                    SELECT user_id, track_id, count FROM assigned
                    WHERE stage = ? ORDER BY user_id, track_id
                """, params=[stage])
                records.write_csv(str(output / f"{stage}.tsv"), sep="\t", header=True)
        output.rename(destination)
        print(f"Saved split for {eligible:,} users to {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=RAW)
    parser.add_argument("--output", type=Path, default=SPLIT)
    args = parser.parse_args()
    build_split(args.source, args.output)
