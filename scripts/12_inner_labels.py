"""Label the complete inner RRF pool and export informative LambdaRank groups."""

import argparse
import json
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

inner = import_module(".11_inner_split" if __package__ else "11_inner_split", __package__)
SPLIT = inner.OUTPUT
paths = inner.outer.paths
POOL = paths.retrieval(SPLIT, "rrf")
OUTPUT = paths.label_dir(SPLIT)


def export_labels(db, output, metrics):
    db.execute("""
        CREATE OR REPLACE TEMP TABLE labeled AS
        SELECT c.*, (t.track_id IS NOT NULL)::TINYINT AS label
        FROM candidates c LEFT JOIN targets t USING (user_id, track_id)
    """)
    db.execute("""
        CREATE OR REPLACE TEMP TABLE groups_by_user AS
        SELECT user_id, count(*) AS group_size, sum(label)::INTEGER AS positives
        FROM labeled GROUP BY user_id
    """)
    if db.sql("""
        SELECT user_id FROM groups_by_user FULL JOIN targets USING (user_id)
        GROUP BY user_id HAVING count(*) <> 1 OR count(group_size) <> 1
            OR count(targets.track_id) <> 1 OR max(positives) > 1
    """).fetchall():
        raise ValueError("Expected one target and one candidate group per user.")
    if db.sql("""
        SELECT user_id, track_id FROM labeled GROUP BY user_id, track_id HAVING count(*) > 1
        UNION ALL
        SELECT user_id, track_id FROM labeled SEMI JOIN history USING (user_id, track_id)
    """).fetchall():
        raise ValueError("Duplicate or previously heard candidate.")
    groups = db.sql("""
        SELECT user_id, group_size FROM groups_by_user WHERE positives = 1 ORDER BY user_id
    """).fetchall()
    users, rows = db.sql("SELECT count(*), sum(group_size) FROM groups_by_user").fetchall()[0]
    if (users, rows, len(groups)) != (metrics["users"], metrics["candidate_rows"], metrics["pool_hits"]):
        raise ValueError("Label counts disagree with the RRF report.")
    train_rows = sum(size for _, size in groups)
    db.sql("SELECT * FROM labeled ORDER BY user_id, rrf_rank").write_parquet(
        str(output / "labeled.parquet"), compression="zstd")
    db.sql("""
        SELECT l.* FROM labeled l JOIN groups_by_user USING (user_id)
        WHERE positives = 1 ORDER BY user_id, rrf_rank
    """).write_parquet(str(output / "train.parquet"), compression="zstd")
    db.sql("""
        SELECT user_id, group_size FROM groups_by_user WHERE positives = 1 ORDER BY user_id
    """).write_csv(str(output / "groups.tsv"), sep="\t", header=True)
    report = dict(users=users, candidate_rows=rows, positives=len(groups), zero_groups=users-len(groups),
                  train_groups=len(groups), train_rows=train_rows, train_negatives=train_rows-len(groups))
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def run(split=SPLIT):
    destination = paths.label_dir(split)
    pool = paths.retrieval(split, "rrf")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"Results already exist: {destination}")
    if not pool.exists():
        rrf = import_module(".10_rrf" if __package__ else "10_rrf", __package__)
        rrf.run(split)
    metrics = json.loads((pool / "metrics.json").read_text(encoding="utf-8"))
    with TemporaryDirectory(dir=split.parent) as scratch:
        output = Path(scratch) / "results"
        output.mkdir()
        with duckdb.connect(str(Path(scratch) / "work.db"), config={"threads": 4, "memory_limit": "5GB"}) as db:
            db.read_parquet(str(pool / "candidates.parquet")).create_view("candidates")
            for name, stage in (("targets", "validation"), ("history", "train")):
                db.read_csv(str(split / f"{stage}.tsv"), delimiter="\t", header=True,
                            all_varchar=True).create_view(name)
            report = export_labels(db, output, metrics)
        output.rename(destination)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    run(inner.FULL if parser.parse_args().full else SPLIT)
