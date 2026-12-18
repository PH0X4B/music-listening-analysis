"""Fit a full inner reranker and compare with the existing full validation RRF ranking."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import lightgbm as lgb
import numpy as np

if __package__:
    from . import reranking as rank
else:
    import reranking as rank

INNER = rank.paths.INNER
OUTER_POOL = rank.paths.retrieval(rank.paths.OUTER, "rrf")
BATCH_USERS = 4000


def predict_batches(db, model, scratch, path, batch_users=BATCH_USERS, variant="m1_2"):
    """Use complete user ranges so each min-max window sees every candidate."""
    features = rank.VARIANTS[variant]
    table = rank.enrich(db, "outer_pool", features, rank.paths.OUTER)
    users = [u for u, in db.sql("SELECT user_id FROM cohort ORDER BY user_id").fetchall()]
    parts = []
    for start in range(0, len(users), batch_users):
        batch = users[start:start + batch_users]
        db.execute(f"""
            CREATE OR REPLACE TEMP TABLE pool AS
            SELECT *, row_number() OVER (ORDER BY user_id, track_id) AS idx
            FROM {table} WHERE user_id BETWEEN ? AND ?
        """, [batch[0], batch[-1]])
        if db.sql("SELECT DISTINCT user_id FROM pool ORDER BY user_id").fetchall() != [(u,) for u in batch]:
            raise ValueError("Candidate cohort mismatch.")
        x = rank.matrix(db, "pool", "idx", features)
        scores = model.predict(x, num_threads=4)
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite scores.")
        db.register("predictions", {"idx": np.arange(1, len(scores) + 1), f"{variant}_score": scores})
        parts.append(str(scratch / f"part-{start}.parquet"))
        db.sql(f"""
            SELECT user_id, track_id, rrf_rank, {variant}_score, row_number() OVER (
                PARTITION BY user_id ORDER BY {variant}_score DESC, track_id
            ) AS {variant}_rank
            FROM pool JOIN predictions USING (idx) ORDER BY user_id, {variant}_rank
        """).write_parquet(parts[-1], compression="zstd")
        db.unregister("predictions")
        print(f"Ranked {start + len(batch):,} / {len(users):,} users", flush=True)
    db.read_parquet(parts).write_parquet(str(path), compression="zstd")


def run(variant="m1_2"):
    destination = rank.paths.RERANKING / variant
    features = rank.VARIANTS[variant]
    if destination.exists():
        raise FileExistsError(destination)
    reference = json.loads((OUTER_POOL / "metrics.json").read_text())
    with TemporaryDirectory(dir=destination.parent) as tmp:
        scratch = Path(tmp)
        output = scratch / "results"
        output.mkdir()
        with duckdb.connect(str(scratch / "work.db"), config={"threads": 4, "memory_limit": "5GB"}) as db:
            model, groups, size = rank.train(db, output, features, INNER)
            print(f"Trained on {size:,} rows in {groups:,} groups", flush=True)
            db.read_csv(str(INNER / "validation.tsv"), delimiter="\t", header=True,
                        all_varchar=True).project("user_id").create_view("cohort")
            db.read_parquet(str(OUTER_POOL / "candidates.parquet")).create_view("outer_pool")
            path = output / "candidates.parquet"
            predict_batches(db, model, scratch, path, variant=variant)
            report = rank.evaluate_ranks(db, path, output, ["rrf", variant],
                                         rank.inner.FULL_USERS, reference["candidate_rows"])
            if report["pool_hits"] != reference["pool_hits"] or any(
                not np.isclose(value, reference[key], rtol=0, atol=1e-12)
                for key, value in report["rrf"].items()
            ):
                raise ValueError("Failed to reproduce the full RRF baseline.")
        report.update(stage="outer_validation", train_groups=groups, train_rows=size,
                      lightgbm=lgb.__version__, features=list(features),
                      params=rank.PARAMS, rounds=model.current_iteration())
        text = json.dumps(report, indent=2)
        (output / "metrics.json").write_text(text + "\n", encoding="utf-8")
        output.rename(destination)
        print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=rank.VARIANTS, default="m1_2")
    run(parser.parse_args().variant)
