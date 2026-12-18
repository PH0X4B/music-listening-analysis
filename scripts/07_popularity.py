"""Rank unseen songs by visible play counts and evaluate one holdout per user."""

import argparse
import csv
import gzip
import json
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

if __package__:
    from . import project_paths as paths
    from .retrieval_metrics import CUTOFFS, evaluate_ranks
else:
    import project_paths as paths
    from retrieval_metrics import CUTOFFS, evaluate_ranks

SPLIT = paths.OUTER
HEADER = ["user_id", "track_id", "count"]


def interactions(path):
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.reader(file, delimiter="\t")
        if next(reader) != HEADER:
            raise ValueError(f"Unexpected columns in {path}")
        yield from reader


def load_holdouts(path):
    targets = {}
    for user, track, _ in interactions(path):
        if user in targets:
            raise ValueError(f"Expected one holdout per user in {path}")
        targets[user] = track
    return targets


def train_popularity(paths):
    with duckdb.connect(config={"threads": 4}) as db:
        return dict(db.execute("""
            SELECT track_id, sum(count) AS plays
            FROM read_csv(?, delim='\t', header=true,
                          columns={'user_id':'VARCHAR','track_id':'VARCHAR','count':'BIGINT'})
            GROUP BY track_id ORDER BY plays DESC, track_id
        """, [[str(path) for path in paths]]).fetchall())


def evaluate(split=SPLIT, stage="validation"):
    destination = paths.retrieval(split, "popularity", stage=stage)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"Results already exist: {destination}")
    train = split / "train.tsv"
    visible = [train]
    targets = load_holdouts(split / f"{stage}.tsv")
    extra_history = {}
    if stage == "test":
        validation = load_holdouts(split / "validation.tsv")
        if validation.keys() != targets.keys():
            raise ValueError("Validation and test users must match.")
        visible.append(split / "validation.tsv")
        extra_history = validation
    totals = train_popularity(visible)
    remaining = targets.copy()
    target_ranks = []
    with TemporaryDirectory(dir=split.parent) as scratch:
        output = Path(scratch) / "results"
        output.mkdir()
        with gzip.open(
            output / "candidates.tsv.gz", "wt", encoding="utf-8", newline="", compresslevel=1
        ) as candidates:
            writer = csv.writer(candidates, delimiter="\t", lineterminator="\n")
            writer.writerow(["user_id", "track_id", "popularity_rank", "popularity_score"])
            # The split builder writes each user's training rows contiguously.
            for user, rows in groupby(interactions(train), key=lambda row: row[0]):
                target = remaining.pop(user)
                seen = {row[1] for row in rows}
                if stage == "test":
                    seen.add(extra_history[user])
                if target in seen:
                    raise ValueError(f"Holdout overlaps visible history for user {user}")
                rank = 0
                target_rank = None
                for track in totals:
                    if track in seen:
                        continue
                    rank += 1
                    writer.writerow((user, track, rank, totals[track]))
                    if track == target:
                        target_rank = rank
                    if rank == CUTOFFS[-1]:
                        break
                target_ranks.append(target_rank)
        if remaining:
            raise ValueError("Evaluation requires training history for every holdout user.")
        metrics = {
            "stage": stage, "ranked_tracks": len(totals),
            "targets_outside_catalog": sum(track not in totals for track in targets.values()),
            **evaluate_ranks(target_ranks),
        }
        report = json.dumps(metrics, indent=2)
        (output / "metrics.json").write_text(report + "\n", encoding="utf-8")
        output.rename(destination)
        print(report)
        print(f"Saved results to {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["validation", "test"], default="validation")
    parser.add_argument("--split", type=Path, default=SPLIT)
    args = parser.parse_args()
    evaluate(split=args.split, stage=args.stage)
