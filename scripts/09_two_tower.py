"""Train paired PyTorch retrieval models on the existing hash42 training histories."""

import argparse
import csv
import gzip
import json
import random
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

als = import_module(".08_implicit_als" if __package__ else "08_implicit_als", __package__)
SEED = als.SEED
DIM = 32
GROUP = 128
BATCH = 4096
LR = 0.003
TEMPERATURE = 0.12
GENRES = als.baseline.SPLIT.parent / "track_genre_features.tsv"


def content_features(tracks, path):
    """Return a normalized genre profile per training song; missing profiles are zero."""
    index = {track: i for i, track in enumerate(tracks)}
    genres = {}
    rows, cols, values = [], [], []
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file, delimiter="\t"):
            item = index.get(row["track_id"])
            if item is not None:
                rows.append(item)
                cols.append(genres.setdefault(row["genre"], len(genres)))
                values.append(int(row["value"]))
    features = np.zeros((len(tracks), len(genres)), dtype=np.float32)
    features[rows, cols] = values
    features /= np.maximum(features.sum(axis=1, keepdims=True), 1)
    return torch.from_numpy(features), list(genres)


class TwoTower(nn.Module):
    def __init__(self, user_count, song_count, features=None):
        super().__init__()
        self.users = nn.Embedding(user_count, DIM)
        self.songs = nn.Embedding(song_count, DIM)
        for layer in (self.users, self.songs):
            nn.init.normal_(layer.weight, std=0.05)
        self.register_buffer("features", features, persistent=False)
        if features is not None:
            self.genre_vectors = nn.Parameter(torch.empty(features.shape[1], DIM))
            nn.init.normal_(self.genre_vectors, std=0.05)

    def encode_users(self, ids):
        return F.normalize(self.users(ids), dim=-1)

    def encode_songs(self, ids):
        vectors = self.songs(ids)
        if self.features is not None:
            vectors = vectors + self.features[ids] @ self.genre_vectors
        return F.normalize(vectors, dim=-1)


def packed_history(matrix):
    """One bit per user/song allows cheap masking of all known training positives."""
    bits = np.zeros((matrix.shape[0], (matrix.shape[1] + 7) // 8), dtype=np.uint8)
    for start in range(0, matrix.shape[0], 1024):
        block = matrix[start:start + 1024].tocoo()
        np.bitwise_or.at(bits[start:start + 1024], (block.row, block.col // 8),
                         (1 << (block.col % 8)).astype(np.uint8))
    return bits


def batch_loss(model, users, items, weights, history):
    # Each group supplies its own in-batch negatives. Mask padding and other positives.
    n = len(items)
    width = min(GROUP, n)
    pad = (-n) % width
    u = F.pad(users, (0, pad)).reshape(-1, width)
    i = F.pad(items, (0, pad)).reshape(-1, width)
    logits = model.encode_users(u) @ model.encode_songs(i).transpose(1, 2) / TEMPERATURE
    bits = history[u.unsqueeze(2), (i // 8).unsqueeze(1)]
    seen = ((bits >> (i % 8).unsqueeze(1).to(torch.uint8)) & 1).bool()
    positions = torch.arange(width, device=u.device)
    seen[:, positions, positions] = False
    if pad:
        seen[-1, :, -pad:] = True
    logits = logits.masked_fill(seen, -torch.inf).reshape(-1, width)[:n]
    labels = positions.repeat(u.shape[0])[:n]
    losses = F.cross_entropy(logits, labels, reduction="none")
    return (losses * weights).sum() / weights.sum()


def fit(model, matrix, history, epochs, device):
    ptr = torch.as_tensor(matrix.indptr[1:], device=device)
    items = torch.as_tensor(matrix.indices, device=device)
    weights = torch.as_tensor(matrix.data, device=device).log1p().add_(1)
    generator = torch.Generator(device=device).manual_seed(SEED)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, fused=device.type == "cuda")
    for epoch in range(epochs):
        start = monotonic()
        order = torch.randperm(matrix.nnz, device=device, generator=generator)
        total_loss = torch.zeros((), device=device)
        for batch in order.split(BATCH):
            users = torch.searchsorted(ptr, batch.int(), right=True).long()
            loss = batch_loss(model, users, items[batch].long(), weights[batch], history)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += loss.detach() * len(batch)
        average = (total_loss / matrix.nnz).item()
        if not np.isfinite(average):
            raise ValueError("Non-finite training loss.")
        print(f"Epoch {epoch + 1}: loss={average:.5f}, seconds={monotonic()-start:.1f}", flush=True)


class ExactRetrieval:
    """Score the training catalog in batches using the shared candidate exporter."""
    def __init__(self, model, device):
        self.device = device
        self.users = F.normalize(model.users.weight.detach(), dim=-1)
        ids = torch.arange(model.songs.num_embeddings, device=device)
        self.songs = torch.cat([model.encode_songs(chunk) for chunk in ids.split(BATCH)])

    def recommend(self, userids, user_items, N, filter_already_liked_items):
        scores = self.users[torch.as_tensor(userids, device=self.device)] @ self.songs.T
        if filter_already_liked_items:
            rows, cols = user_items.nonzero()
            scores[torch.as_tensor(rows, device=self.device), torch.as_tensor(cols, device=self.device)] = -torch.inf
        values, ids = scores.topk(N)
        return ids.cpu().numpy(), values.cpu().numpy()


def linear_als_hits(split, suffix, targets):
    folder = split.parent / f"{split.name}_als_linear_validation{suffix}"
    hits = set()
    with gzip.open(folder / "candidates.tsv.gz", "rt", encoding="utf-8", newline="") as file:
        reader = csv.reader(file, delimiter="\t")
        if next(reader) != ["user_id", "track_id", "als_rank", "als_score"]:
            raise ValueError("Unexpected ALS candidate columns.")
        for user, song, rank, _ in reader:
            if targets[user] == song and int(rank) <= als.TOP_K:
                hits.add(user)
    reference = json.loads((folder / "metrics.json").read_text())
    if reference["users"] != len(targets) or reference["hits@100"] != len(hits):
        raise ValueError("ALS candidates do not match this validation cohort.")
    return hits


def run(split, variants, sample, epochs, device):
    targets = als.baseline.load_holdouts(split / "validation.tsv")
    suffix = ""
    if sample:
        cohort = random.Random(SEED).sample(sorted(targets), sample)
        targets = {u: targets[u] for u in cohort}
        suffix = f"_sample{sample}"
    outputs = {v: split.parent / f"{split.name}_two_tower_{v}_validation{suffix}" for v in variants}
    for path in outputs.values():
        if path.exists():
            raise FileExistsError(path)
    matrix, users, songs = als.training_matrix(split / "train.tsv", targets)
    print(f"Training on {matrix.nnz:,} pairs, {len(users):,} users, {len(songs):,} songs on {device}.", flush=True)
    history = torch.from_numpy(packed_history(matrix)).to(device)
    reference_dir = split.parent / f"{split.name}_als_linear_validation{suffix}"
    reference = linear_als_hits(split, suffix, targets) if reference_dir.exists() else None
    catalog = set(songs)
    for variant, path in outputs.items():
        features, genres = content_features(songs, GENRES) if variant == "genre" else (None, [])
        torch.manual_seed(SEED)
        model = TwoTower(len(users), len(songs), features).to(device)
        print(f"Training {variant} tower.", flush=True)
        fit(model, matrix, history, epochs, device)
        with TemporaryDirectory(dir=split.parent) as scratch, torch.inference_mode():
            output = Path(scratch) / "results"
            output.mkdir()
            retrieval = ExactRetrieval(model.eval(), device)
            metrics, hits = als.export_candidates(retrieval, matrix, users, songs, targets,
                                                  output / "candidates.tsv.gz", source="two_tower")
            metrics.update(stage="validation", variant=variant, device=str(device), seed=SEED,
                           epochs=epochs, dimension=DIM, batch_size=BATCH, group_size=GROUP,
                           temperature=TEMPERATURE, learning_rate=LR, train_interactions=matrix.nnz,
                           ranked_tracks=len(songs), targets_outside_catalog=sum(t not in catalog for t in targets.values()))
            if reference is not None:
                metrics["overlap_with_linear_als_at_100"] = {
                    "both": len(hits & reference), "tower_only": len(hits - reference),
                    "als_only": len(reference - hits), "union": len(hits | reference)}
            torch.save({"state_dict": model.state_dict(), "song_vectors": retrieval.songs.cpu(),
                        "user_vectors": retrieval.users.cpu()}, output / "model.pt")
            (output / "ids.json").write_text(json.dumps(dict(users=users, tracks=songs, genres=genres)), encoding="utf-8")
            report = json.dumps(metrics, indent=2)
            (output / "metrics.json").write_text(report + "\n", encoding="utf-8")
            output.rename(path)
            print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, default=als.baseline.SPLIT)
    parser.add_argument("--variant", choices=["both", "id", "genre"], default="both")
    parser.add_argument("--sample-users", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.epochs < 1 or args.sample_users < 0:
        parser.error("Epochs must be positive and sample size nonnegative.")
    torch.set_num_threads(4)
    run(args.split, ["id", "genre"] if args.variant == "both" else [args.variant],
        args.sample_users, args.epochs, torch.device(args.device))
