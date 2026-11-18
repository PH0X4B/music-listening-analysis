"""Preview the downloaded Music4All-Onion files without loading them in full."""

import argparse
import ast
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "raw"


def preview(data_dir: Path, rows: int) -> None:
    files = ["userid_trackid_count.tsv.bz2", "id_tags_dict.tsv.bz2"]
    for filename in files:
        path = data_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"Missing data file: {path}")
        print(f"\n{filename}")
        # pandas infers bz2 compression; nrows keeps the preview small.
        frame = pd.read_csv(path, sep="\t", nrows=rows, encoding="utf-8")
        if filename.startswith("id_tags"):
            # Parse dictionary literals without executing code.
            frame["(tag, weight)"] = frame["(tag, weight)"].apply(ast.literal_eval)
        print("Columns:", frame.columns.tolist())
        print(frame.to_string(index=False))
    print("\nPreview only: these rows are not a representative user sample.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--rows", type=int, default=3)
    args = parser.parse_args()
    if args.rows < 1:
        parser.error("--rows must be positive")
    preview(args.data_dir, args.rows)
