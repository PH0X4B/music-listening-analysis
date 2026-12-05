"""Build weighted track genres and measure their coverage of listening activity."""

import ast
from collections import defaultdict
from importlib import import_module
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

tag_filter = import_module(
    ".04_filter_genre_tags" if __package__ else "04_filter_genre_tags", __package__
)
PROCESSED = tag_filter.OUTPUT_PATH.parent


def genre_lookup(reference):
    standards = {}
    aliases = defaultdict(set)
    for genre, alias_text in reference[["genre", "aliases"]].itertuples(index=False):
        key = tag_filter.comparison_name(genre)
        if not key or standards.setdefault(key, genre) != genre:
            raise ValueError(f"Invalid or conflicting standard genre: {genre!r}")
        names = ast.literal_eval(alias_text)
        if not isinstance(names, list):
            raise ValueError(f"Expected an alias list for {genre!r}")
        for name in names:
            aliases[tag_filter.comparison_name(name)].add(genre)
    return standards, aliases


def resolve_tags(tags, standards, aliases):
    genres = {}
    review = {}
    for tag, weight in tags.items():
        key = tag_filter.comparison_name(tag)
        if key in standards:
            genre = standards[key]
        elif key not in aliases:
            raise ValueError(f"Filtered tag missing from genre reference: {tag!r}")
        elif len(aliases[key]) == 1:
            genre = next(iter(aliases[key]))
        else:
            review[tag] = sorted(aliases[key])
            continue
        genres[genre] = max(weight, genres.get(genre, weight))
    return sorted(genres.items()), review


def verify_sample():
    reference = pd.DataFrame(
        [("Rock", "['rock music', 'shared']"), ("Pop", "['rock', 'shared']")],
        columns=["genre", "aliases"],
    )
    lookup = genre_lookup(reference)
    tags = {" ROCK ": 1, "rock music": 100, "shared": 80}
    expected = ([("Rock", 100)], {"shared": ["Pop", "Rock"]})
    assert resolve_tags(tags, *lookup) == expected
    assert resolve_tags(dict(reversed(tags.items())), *lookup) == expected
    assert resolve_tags({"Rock Music": 12}, *lookup) == ([("Rock", 12)], {})
    assert resolve_tags({}, *lookup) == ([], {})
    print("Sample passed: standard priority, aliases, maximum weight, empty tags.")


def save_or_verify(frame, path, *, upgrade_binary=False):
    upgrading = False
    if path.exists():
        saved = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
        expected = frame.astype(str)
        if saved.equals(expected):
            print(f"Verified existing {path.name}")
            return
        if not upgrade_binary:
            pd.testing.assert_frame_equal(saved, expected)
        # Only migrate a legacy file with identical keys and all values equal to 1.
        pd.testing.assert_frame_equal(saved, expected.assign(value="1"))
        upgrading = True
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent, delete_on_close=False
    ) as output:
        frame.to_csv(output, sep="\t", index=False)
        output.close()
        if upgrading:
            Path(output.name).replace(path)
        else:
            Path(output.name).rename(path)
    print(f"Saved {path.name}")


def main():
    verify_sample()
    reference = pd.read_csv(tag_filter.REFERENCE_PATH, keep_default_na=False)
    lookup = genre_lookup(reference)
    tags = tag_filter.load_track_tags(tag_filter.OUTPUT_PATH)
    pairs = []
    pending = []
    for track_id, tag_dict in tags.itertuples(index=False):
        genres, review = resolve_tags(tag_dict, *lookup)
        pairs.extend((track_id, genre, weight) for genre, weight in genres)
        pending.extend((track_id, tag, repr(targets)) for tag, targets in review.items())

    features = pd.DataFrame(pairs, columns=["track_id", "genre", "value"])
    review = pd.DataFrame(pending, columns=["track_id", "tag", "candidate_genres"])
    save_or_verify(review, PROCESSED / "track_genre_alias_review.tsv")
    save_or_verify(features, PROCESSED / "track_genre_features.tsv", upgrade_binary=True)

    totals = pd.read_csv(
        PROCESSED / "listening_track_play_totals.tsv", sep="\t", dtype={"track_id": str}
    ).set_index("track_id")
    if not totals.index.is_unique:
        raise ValueError("Listening totals must have one row per track.")
    covered = totals.index.isin(features["track_id"].unique())
    plays = totals["total_plays"]
    covered_plays = plays[covered].sum()
    print(f"Track-genre pairs: {len(features):,}, genres: {features['genre'].nunique():,}")
    print(f"Tag-table tracks covered: {features['track_id'].nunique():,} / {len(tags):,}")
    print(f"Ambiguous track-tag entries: {len(review):,}")
    print(f"Listening tracks covered: {covered.sum():,} / {len(totals):,} ({covered.mean():.2%})")
    print(f"Plays covered: {covered_plays:,} / {plays.sum():,} ({covered_plays / plays.sum():.2%})")


if __name__ == "__main__":
    main()
