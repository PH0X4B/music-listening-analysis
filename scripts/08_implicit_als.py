"""Fit implicit ALS on the shared training split and evaluate validation retrieval."""

import argparse
import csv
import gzip
import json
import random
from array import array
from importlib import import_module
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
from implicit.cpu.als import AlternatingLeastSquares
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

baseline = import_module(".07_popularity" if __package__ else "07_popularity", __package__)
SEED = 42
FACTORS = 32
ITERATIONS = 10
REGULARIZATION = 0.1
TOP_K = baseline.CUTOFFS[-1]


def training_matrix(path, targets):
    """Build CSR directly from the user-grouped training TSV."""
    users, track_index = [], {}
    offsets, columns, plays = array("i", [0]), array("i"), array("f")
    for user, rows in groupby(baseline.interactions(path), key=lambda row: row[0]):
        if user not in targets:
            continue
        users.append(user)
        for _, track, count in rows:
            if track == targets[user]:
                raise ValueError(f"Training overlaps validation for {user}")
            columns.append(track_index.setdefault(track, len(track_index)))
            plays.append(int(count))
        offsets.append(len(columns))
    if len(users) != len(targets) or set(users) != targets.keys():
        raise ValueError("Expected one training history per selected user.")
    matrix = csr_matrix((plays, columns, offsets), shape=(len(users), len(track_index)))
    matrix.sort_indices()
    return matrix, users, list(track_index)


def confidence_matrix(counts, weighting):
    weights = counts.data.copy()
    if weighting == "log":
        np.log1p(weights, out=weights)
    weights += 1
    return csr_matrix((weights, counts.indices, counts.indptr), shape=counts.shape)


def popularity_hits(split, targets):
    results = split.parent / f"{split.name}_popularity_validation"
    hits = set()
    with gzip.open(results / "candidates.tsv.gz", "rt", encoding="utf-8", newline="") as file:
        reader = csv.reader(file, delimiter="\t")
        if next(reader) != ["user_id", "track_id", "popularity_rank", "popularity_score"]:
            raise ValueError("Unexpected popularity candidate columns.")
        for user, track, rank, _ in reader:
            if targets[user] == track and int(rank) <= TOP_K:
                hits.add(user)
    reference = json.loads((results / "metrics.json").read_text())
    if len(hits) != reference[f"hits@{TOP_K}"] or len(targets) != reference["users"]:
        raise ValueError("Popularity candidates do not match the validation split.")
    return hits


def export_candidates(model, matrix, users, tracks, targets, output, source="als"):
    ranks, hit_users = [], set()
    with gzip.open(output, "wt", encoding="utf-8", newline="", compresslevel=1) as file:
        writer = csv.writer(file, delimiter="\t", lineterminator="\n")
        writer.writerow(["user_id", "track_id", f"{source}_rank", f"{source}_score"])
        for start in range(0, len(users), 128):
            batch = np.arange(start, min(start + 128, len(users)), dtype=np.int32)
            ids, scores = model.recommend(batch, matrix[batch], N=min(TOP_K, len(tracks)),
                                          filter_already_liked_items=True)
            for u, items, values in zip(batch, ids.tolist(), scores.tolist()):
                seen = set(matrix.indices[matrix.indptr[u]:matrix.indptr[u + 1]].tolist())
                # The library pads results if fewer than K unseen tracks exist.
                n = min(TOP_K, len(tracks) - len(seen))
                selected = items[:n]
                if len(set(selected)) != n or seen.intersection(selected):
                    raise ValueError("Duplicate or previously heard candidate.")
                user = users[u]
                target_rank = None
                for rank, (item, score) in enumerate(zip(selected, values[:n]), 1):
                    track = tracks[item]
                    writer.writerow((user, track, rank, format(score, ".9g")))
                    if track == targets[user]:
                        target_rank = rank
                        hit_users.add(user)
                ranks.append(target_rank)
    return baseline.evaluate_ranks(ranks), hit_users


def run(split, variants, sample_users, threads):
    targets = baseline.load_holdouts(split / "validation.tsv")
    suffix = ""
    if sample_users:
        selected = random.Random(SEED).sample(sorted(targets), sample_users)
        targets = {user: targets[user] for user in selected}
        suffix = f"_sample{sample_users}"
    destinations = {v: split.parent / f"{split.name}_als_{v}_validation{suffix}" for v in variants}
    for destination in destinations.values():
        if destination.exists():
            raise FileExistsError(f"Results already exist: {destination}")

    counts, users, tracks = training_matrix(split / "train.tsv", targets)
    catalog = set(tracks)
    outside = sum(target not in catalog for target in targets.values())
    print(f"Training matrix: {counts.shape}, interactions: {counts.nnz:,}", flush=True)
    popular = None if sample_users else popularity_hits(split, targets)
    for variant, destination in destinations.items():
        with TemporaryDirectory(dir=split.parent) as scratch, threadpool_limits(limits=1, user_api="blas"):
            output = Path(scratch) / "results"
            output.mkdir()
            matrix = confidence_matrix(counts, variant)
            model = AlternatingLeastSquares(factors=FACTORS, iterations=ITERATIONS,
                                            regularization=REGULARIZATION, alpha=1,
                                            random_state=SEED, num_threads=threads)
            started = monotonic()
            model.fit(matrix, show_progress=False)
            print(f"Finished {variant} training in {monotonic() - started:.1f}s", flush=True)
            if not all(np.isfinite(f).all() for f in (model.user_factors, model.item_factors)):
                raise ValueError("Non-finite ALS factors.")
            metrics, hits = export_candidates(model, matrix, users, tracks, targets, output / "candidates.tsv.gz")
            metrics.update(stage="validation", weighting=variant, seed=SEED, factors=FACTORS,
                           iterations=ITERATIONS, regularization=REGULARIZATION, alpha=1,
                           ranked_tracks=len(tracks), train_interactions=counts.nnz,
                           targets_outside_catalog=outside)
            if popular is not None:
                metrics["overlap_at_100"] = {"both": len(hits & popular), "als_only": len(hits - popular),
                                            "popularity_only": len(popular - hits), "union": len(hits | popular)}
            model.save(str(output / "model.npz"))
            (output / "ids.json").write_text(json.dumps({"users": users, "tracks": tracks}), encoding="utf-8")
            report = json.dumps(metrics, indent=2)
            (output / "metrics.json").write_text(report + "\n", encoding="utf-8")
            output.rename(destination)
            print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, default=baseline.SPLIT)
    parser.add_argument("--weighting", choices=["both", "linear", "log"], default="both")
    parser.add_argument("--sample-users", type=int, default=0, help="Zero includes all users.")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.sample_users < 0 or args.threads < 1:
        parser.error("Sample size must be nonnegative and thread count positive.")
    run(args.split, ["log", "linear"] if args.weighting == "both" else [args.weighting],
        args.sample_users, args.threads)
