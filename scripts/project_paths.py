"""Shared locations for metadata, splits, retrieval and reranking experiments."""

from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
PROCESSED = DATA / "processed"
METADATA = PROCESSED / "metadata"
GENRES = METADATA / "track_genre_features.tsv"
SAMPLE = PROCESSED / "archive" / "sample1000"
OUTER = PROCESSED / "splits" / "hash42"
INNER = PROCESSED / "splits" / "inner43"
SAMPLE_INNER = SAMPLE / "splits" / "inner43"
RERANKING = PROCESSED / "reranking"
SAMPLE_RERANKING = SAMPLE / "reranking"


def retrieval(split, model, sample=0, stage="validation"):
    """Keep custom splits isolated and reserve separate directories for test outputs."""
    split = split.resolve()
    if split == OUTER:
        root = PROCESSED / "archive" / f"sample{sample}" if sample else PROCESSED
        layer = "outer"
    elif split in (INNER, SAMPLE_INNER) and not sample:
        root = SAMPLE if split == SAMPLE_INNER else PROCESSED
        layer = "inner"
    else:
        suffix = f"_sample{sample}" if sample else ""
        return split.parent / f"{split.name}_{model}_{stage}{suffix}"
    return root / "retrieval" / (layer if stage == "validation" else stage) / model


def label_dir(split):
    if split.resolve() == INNER:
        return RERANKING / "labels"
    if split.resolve() == SAMPLE_INNER:
        return SAMPLE_RERANKING / "labels"
    return split.with_name(f"{split.name}_labels")
