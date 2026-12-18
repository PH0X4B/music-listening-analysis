"""Remove duplicate track IDs after checking their tag dictionaries."""

import ast
from pathlib import Path

import pandas as pd

if __package__:
    from . import project_paths as paths
else:
    import project_paths as paths

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_PATH = PROJECT_ROOT / "data" / "raw" / "id_tags_dict.tsv.bz2"
OUTPUT_PATH = paths.METADATA / "id_tags_dict.tsv"
TAG_COLUMN = "(tag, weight)"


def clean_tags(input_path: Path, output_path: Path) -> None:
    if input_path.resolve() == output_path.resolve():
        raise ValueError("Output path must differ from input path.")

    # Read the complete tag table so duplicates are checked globally.
    tags = pd.read_csv(
        input_path,
        sep="\t",
        usecols=["id", TAG_COLUMN],
        dtype={"id": "string", TAG_COLUMN: "string"},
        keep_default_na=False,
    )
    if tags["id"].str.strip().eq("").any():
        raise ValueError("Missing track IDs found; deduplication stopped.")

    # Include every occurrence of a duplicated ID, including the first one.
    duplicate_rows = tags.loc[tags["id"].duplicated(keep=False)]
    duplicate_id_count = duplicate_rows["id"].nunique()
    for track_id, group in duplicate_rows.groupby("id", sort=False):
        tag_dicts = []
        for raw_tags in group[TAG_COLUMN]:
            try:
                tag_dict = ast.literal_eval(raw_tags)
            except (ValueError, SyntaxError) as exc:
                raise ValueError(f"Invalid tag literal for duplicate ID {track_id}") from exc
            if not isinstance(tag_dict, dict):
                raise ValueError(f"Expected a tag dictionary for duplicate ID {track_id}")
            tag_dicts.append(tag_dict)
        if any(tag_dict != tag_dicts[0] for tag_dict in tag_dicts[1:]):
            raise ValueError(f"Conflicting tag dictionaries for ID {track_id}")

    # Keep original row order and tag text, including empty dictionaries.
    cleaned = tags.drop_duplicates(subset=["id"], keep="first").reset_index(drop=True)
    if not cleaned["id"].is_unique:
        raise ValueError("Output track IDs are not unique.")
    if len(cleaned) != tags["id"].nunique():
        raise ValueError("Output row count does not match the unique input ID count.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(output_path, sep="\t", index=False, encoding="utf-8")

    print("Input rows:", f"{len(tags):,}")
    print("Duplicate track IDs:", f"{duplicate_id_count:,}")
    print("Removed duplicate rows:", f"{len(tags) - len(cleaned):,}")
    print("Output rows:", f"{len(cleaned):,}")
    print("Output IDs are unique:", cleaned["id"].is_unique)
    print("Saved to:", output_path)


if __name__ == "__main__":
    clean_tags(INPUT_PATH, OUTPUT_PATH)
