"""Fuse three hash42 validation retrieval lists by equal-weight reciprocal rank."""

import argparse
import json
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

baseline = import_module(".07_popularity" if __package__ else "07_popularity", __package__)
SOURCES = {"popularity": "popularity", "als": "als_linear", "two_tower": "two_tower_genre"}
RRF_K = 60


def fused_candidates(db):
    # FULL joins keep songs returned by just one source. A missing rank contributes zero.
    return db.sql(f"""
        WITH merged AS (
            SELECT *, (
                (popularity_rank IS NOT NULL)::INT + (als_rank IS NOT NULL)::INT
                + (two_tower_rank IS NOT NULL)::INT
            ) AS source_count,
            round(coalesce(1.0 / ({RRF_K} + popularity_rank), 0)
                + coalesce(1.0 / ({RRF_K} + als_rank), 0)
                + coalesce(1.0 / ({RRF_K} + two_tower_rank), 0), 15) AS rrf_score
            FROM popularity FULL JOIN als USING (user_id, track_id)
            FULL JOIN two_tower USING (user_id, track_id)
        )
        SELECT *, row_number() OVER (
            PARTITION BY user_id ORDER BY rrf_score DESC, track_id
        ) AS rrf_rank FROM merged ORDER BY user_id, rrf_rank
    """)


def run(split):
    destination = baseline.paths.retrieval(split, "rrf")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"Results already exist: {destination}")
    with TemporaryDirectory(dir=split.parent) as scratch:
        output = Path(scratch) / "results"
        output.mkdir()
        with duckdb.connect(str(Path(scratch) / "work.db"),
                            config={"threads": 4, "memory_limit": "3GB"}) as db:
            for alias, model in SOURCES.items():
                folder = baseline.paths.retrieval(split, model)
                columns = {"user_id": "VARCHAR", "track_id": "VARCHAR", f"{alias}_rank": "INTEGER",
                           f"{alias}_score": "BIGINT" if alias == "popularity" else "DOUBLE"}
                db.read_csv(str(folder / "candidates.tsv.gz"), delimiter="\t", header=True,
                            columns=columns).create_view(alias)
            path = output / "candidates.parquet"
            fused_candidates(db).write_parquet(str(path), compression="zstd")
            db.read_parquet(str(path)).create_view("candidates")
            # Holdout labels enter only after the ranking has been persisted.
            targets = baseline.load_holdouts(split / "validation.tsv")
            db.read_csv(str(split / "validation.tsv"), delimiter="\t", header=True,
                        all_varchar=True).create_view("targets")
            ranks = db.sql("""
                SELECT t.user_id, c.rrf_rank, c.two_tower_rank FROM targets t
                LEFT JOIN candidates c USING (user_id, track_id)
            """).fetchall()
            if len(ranks) != len(targets):
                raise ValueError("Repeated target in the candidate pool.")
            report = baseline.evaluate_ranks([rank for _, rank, _ in ranks])
            distribution = dict(db.sql("""
                SELECT pool_size, count(*) FROM (
                    SELECT user_id, count(*) AS pool_size FROM candidates GROUP BY user_id
                ) GROUP BY pool_size ORDER BY pool_size
            """).fetchall())
            if not distribution or sum(distribution.values()) != len(targets):
                raise ValueError("Candidate and validation user counts must match.")
            pool_hits = sum(rank is not None for _, rank, _ in ranks)
            total = sum(size * users for size, users in distribution.items())
            tower = baseline.evaluate_ranks([rank for _, _, rank in ranks])
            report.update(stage="validation", rrf_constant=RRF_K, sources=SOURCES,
                          candidate_rows=total, pool_hits=pool_hits, pool_recall=pool_hits / len(targets),
                          mean_pool_size=total / len(targets), pool_size_histogram=distribution,
                          genre_tower_recall_at_100=tower["recall@100"])
            (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        output.rename(destination)
        print(f"Saved {total:,} candidates to {destination}")
        print(f"Pool coverage: {pool_hits:,} / {len(targets):,}; Recall@100: {report['recall@100']:.4%}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, default=baseline.SPLIT)
    run(parser.parse_args().split)
