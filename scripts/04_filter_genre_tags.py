"""Keep track tags that match a MusicBrainz genre name or alias."""

import ast
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

if __package__:
    from . import project_paths as paths
else:
    import project_paths as paths

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
REFERENCE_PATH = DATA_DIR / "reference" / "musicbrainz_genre_aliases.csv"
TAG_PATH = paths.METADATA / "id_tags_dict.tsv"
OUTPUT_PATH = TAG_PATH.with_name("id_tags_genres_only.tsv")
TAG_COLUMN = "(tag, weight)"


def comparison_name(name: str) -> str:
    return name.strip().casefold()


def load_genre_names(path: Path) -> tuple[set[str], set[str]]:
    reference = pd.read_csv(
        path, dtype="string", keep_default_na=False, encoding="utf-8-sig"
    )
    standard_names = set()
    alias_names = set()
    for genre, alias_text in zip(reference["genre"], reference["aliases"]):
        aliases = ast.literal_eval(alias_text)
        if (
            not genre.strip()
            or not isinstance(aliases, list)
            or any(not isinstance(alias, str) or not alias.strip() for alias in aliases)
        ):
            raise ValueError(f"Invalid genre name or aliases for {genre!r} in {path}")

        standard_names.add(comparison_name(genre))
        alias_names.update(comparison_name(alias) for alias in aliases)

    if not standard_names:
        raise ValueError(f"The genre reference is empty: {path}")
    return standard_names, alias_names


def load_track_tags(path: Path) -> pd.DataFrame:
    tags = pd.read_csv(
        path, sep="\t", usecols=["id", TAG_COLUMN], dtype="string", keep_default_na=False
    )
    if tags["id"].str.strip().eq("").any() or not tags["id"].is_unique:
        raise ValueError("The tag table must contain unique, non-empty track IDs.")

    tags["tag_dict"] = tags.pop(TAG_COLUMN).map(ast.literal_eval)
    if not tags["tag_dict"].map(lambda tag_dict: isinstance(tag_dict, dict)).all():
        raise ValueError("Every track must have a tag dictionary.")
    return tags


def save_genre_tags(
    tags: pd.DataFrame, allowed_names: set[str], output_path: Path
) -> None:
    if output_path.exists():
        raise FileExistsError(f"Genre tag output already exists: {output_path}")

    # The comparison key is used only for membership. Keep original names and weights.
    filtered = tags[["id"]].copy()
    filtered[TAG_COLUMN] = tags["tag_dict"].map(
        lambda tag_dict: {
            name: weight
            for name, weight in tag_dict.items()
            if comparison_name(name) in allowed_names
        }
    )
    with NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="",
        dir=output_path.parent,
        suffix=".tmp",
        delete_on_close=False,
    ) as output:
        filtered.to_csv(output, sep="\t", index=False)
        output.close()
        Path(output.name).rename(output_path)


def main() -> None:
    standard_names, alias_names = load_genre_names(REFERENCE_PATH)
    tags = load_track_tags(TAG_PATH)
    save_genre_tags(tags, standard_names | alias_names, OUTPUT_PATH)
    print(f"Saved {len(tags):,} tracks to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
