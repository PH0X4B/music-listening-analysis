"""Run a reranking experiment on the archived 1,000-user cohort."""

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

RESULTS = rank.paths.SAMPLE_RERANKING


def evaluate(db, model, output, variant="m1"):
    # Only IDs define the cohort, including users with no inner positive.
    db.read_csv(str(rank.paths.SAMPLE_INNER / "validation.tsv"), delimiter="\t", header=True,
                all_varchar=True).project("user_id").create_view("cohort")
    db.read_parquet(str(rank.paths.retrieval(rank.OUTER, "rrf") /
                        "candidates.parquet")).create_view("outer_pool")
    db.execute("""
        CREATE TEMP TABLE pool AS
        SELECT *, row_number() OVER (ORDER BY user_id, track_id) AS idx
        FROM outer_pool SEMI JOIN cohort USING (user_id)
    """)
    features = rank.VARIANTS[variant]
    if model.feature_name() != list(features):
        raise ValueError("Unexpected prediction features.")
    table = rank.enrich(db, "pool", features, rank.OUTER)
    scores = model.predict(rank.matrix(db, table, "idx", features), num_threads=4)
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite predictions.")
    db.register("predictions", {"idx": np.arange(1, len(scores) + 1), f"{variant}_score": scores})
    methods = ["rrf", *list(rank.VARIANTS)[:list(rank.VARIANTS).index(variant) + 1]]
    reference = extra = ""
    if variant != "m1":
        previous = RESULTS / methods[-2]
        extra = "".join(f"{method}_rank, " for method in methods[1:-1])
        db.read_parquet(str(previous / "candidates.parquet")).create_view("previous")
        if db.sql("""
            SELECT 1 FROM pool FULL JOIN previous USING (user_id, track_id, rrf_rank)
            WHERE idx IS NULL OR m1_rank IS NULL LIMIT 1
        """).fetchall():
            raise ValueError("M1 candidate keys or RRF ranks changed.")
        reference = "JOIN previous USING (user_id, track_id, rrf_rank)"
    path = output / "candidates.parquet"
    if "genre_match" in features:
        extra += "genre_match, "
    db.sql(f"""
        SELECT user_id, track_id, rrf_rank, {extra} {variant}_score, row_number() OVER (
            PARTITION BY user_id ORDER BY {variant}_score DESC, track_id
        ) AS {variant}_rank
        FROM {table} JOIN predictions USING (idx) {reference} ORDER BY user_id, {variant}_rank
    """).write_parquet(str(path), compression="zstd")
    return rank.evaluate_ranks(db, path, output, methods, rank.inner.SAMPLE_SIZE, len(scores))


def run(variant="m1"):
    destination, features = RESULTS / variant, rank.VARIANTS[variant]
    if destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory(dir=destination.parent) as scratch:
        output = Path(scratch) / "results"
        output.mkdir()
        with duckdb.connect(config={"threads": 4}) as db:
            model, groups, size = rank.train(db, output, features, rank.paths.SAMPLE_INNER)
            report = evaluate(db, model, output, variant)
            if variant == "m3":
                report["missing_genre_match"] = {
                    stage: db.sql(f"SELECT count(*) FROM {table}_enriched WHERE genre_match IS NULL").fetchall()[0][0]
                    for stage, table in (("inner", "training"), ("outer", "pool"))
                }
            if variant == "m2":
                report["catalog_tracks"] = {
                    stage: db.sql(f"SELECT count(*) FROM {table}_catalog").fetchall()[0][0]
                    for stage, table in (("inner", "training"), ("outer", "pool"))
                }
        report.update(stage="outer_validation", train_groups=groups, train_rows=size,
                      lightgbm=lgb.__version__, features=list(features), params=rank.PARAMS,
                      rounds=model.current_iteration())
        text = json.dumps(report, indent=2)
        (output / "metrics.json").write_text(text + "\n", encoding="utf-8")
        output.rename(destination)
        print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=rank.VARIANTS, default="m1")
    run(parser.parse_args().variant)
