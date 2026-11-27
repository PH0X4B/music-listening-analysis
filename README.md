# Music Listening Analysis

An analysis of listening behavior and track tags using Music4All-Onion. The project prepares genre features for a first music recommendation experiment.

## Project progress

- [x] Profile the full listening table and verify that every user–track pair is unique
- [x] Check raw tag ID coverage, compare duplicate dictionaries, and deduplicate the tag table
- [x] Validate tag dictionaries, names, and weights, and measure non-empty tag coverage
- [x] Match MusicBrainz standard genre names and aliases, then export the matching tags
- [ ] Build user genre profiles and evaluate a first recommendation baseline

## Data and notebooks

Download the two Music4All-Onion files into `data/raw/`. The listening table's `track_id` corresponds to `id` in the tag table. Listening counts are cumulative plays per user and track. The tag table stores a dictionary of names and weights for each track. [Music4All-Onion dataset](https://zenodo.org/records/15394646)

| Input file | Contents |
|---|---|
| `data/raw/userid_trackid_count.tsv.bz2` | `user_id`, `track_id`, and cumulative `count` |
| `data/raw/id_tags_dict.tsv.bz2` | Track `id` and a serialized `(tag, weight)` dictionary |

| Notebook | Purpose |
|---|---|
| [01_data_overview.ipynb](01_data_overview.ipynb) | Profiles listening records, checks user–track uniqueness, compares duplicate tag records, and saves per-track play totals |
| [02_tag_quality.ipynb](02_tag_quality.ipynb) | Validates deduplicated tags and establishes the non-empty tag coverage baseline |
| [03_tag_review.ipynb](03_tag_review.ipynb) | Compares MusicBrainz standard-name and alias matching and measures coverage |

The `data/` and `.venv/` directories are Git-ignored. Set them up locally using the steps below.

## Reproduce the analysis

Run the PowerShell commands from the repository root. The workflow was verified with Python 3.15.2. Select the project's `.venv` as the Notebook kernel.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

1. Place the compressed input files in `data/raw/`. [`01_preview_data.py`](scripts/01_preview_data.py) is an optional preview.
2. Run [01_data_overview.ipynb](01_data_overview.ipynb) through **Save per-track play totals** to create `data/processed/listening_track_play_totals.tsv`. The full listening scan reads 100,000 rows at a time and uses about 400 MB of temporary disk space for the exact user–track uniqueness check.
3. Deduplicate the tag table, then run [02_tag_quality.ipynb](02_tag_quality.ipynb). [`02_clean_tags.py`](scripts/02_clean_tags.py) checks the dictionaries within duplicate groups and writes `data/processed/id_tags_dict.tsv`.

   ```powershell
   .\.venv\Scripts\python.exe .\scripts\02_clean_tags.py
   ```

4. Generate `data/reference/musicbrainz_genre_aliases.csv`, then run [03_tag_review.ipynb](03_tag_review.ipynb). [`03_fetch_musicbrainz_genres.py`](scripts/03_fetch_musicbrainz_genres.py) reads the official genre list and queries each alias page. The request delay alone accounts for about 74 minutes for the snapshot used here. Rerun the same command to resume an interrupted download. [MusicBrainz genre list](https://musicbrainz.org/genres)

   ```powershell
   .\.venv\Scripts\python.exe .\scripts\03_fetch_musicbrainz_genres.py --aliases
   ```

5. Export the genre-only table with [`04_filter_genre_tags.py`](scripts/04_filter_genre_tags.py). The script creates `data/processed/id_tags_genres_only.tsv` and preserves all track IDs. Each retained tag keeps its original name and weight. Tracks without a matching tag have an empty dictionary. Reuse the export if it already exists.

   ```powershell
   .\.venv\Scripts\python.exe .\scripts\04_filter_genre_tags.py
   ```

## Findings

- The listening table has **50,016,042 unique user–track pairs**, **119,140 users**, **56,512 tracks**, and **252,984,396 plays**. All three columns were complete and all play counts were positive.
- The raw tag table had **974 repeated IDs**. The dictionaries agreed within every duplicate group. Removing **983 extra rows** produced **108,286 unique track IDs**. All dictionaries parsed successfully, and their **3,643,410** weights were integers in the observed range **1–100**.
- **99.37%** of listening tracks match a tag table ID. The table below measures how many listening tracks and plays are covered when at least one relevant tag is required.

| Tag criterion | Listening tracks covered | Listening plays covered |
|---|---:|---:|
| Any non-empty tag dictionary | 45,589 / 56,512 (80.67%) | 246,305,104 / 252,984,396 (97.36%) |
| MusicBrainz standard genre name | 42,865 / 56,512 (75.85%) | 243,229,840 / 252,984,396 (96.14%) |
| MusicBrainz standard name or alias | 43,280 / 56,512 (76.59%) | 244,015,753 / 252,984,396 (96.45%) |

Adding aliases increased the number of matched original tag names from **1,000 to 1,352** and covered **415 additional listening tracks**. Matching compares the complete name after trimming outer whitespace and folding case. These results use a MusicBrainz snapshot with **2,226 standard genre names**.

## Next experiment

Use canonical genre features to build a content-based recommendation baseline. Hold out some tracks per sampled user, compare the top recommendations with a popularity baseline derived from the training split, and measure Recall@10 and the share of held-out tracks eligible for genre-based ranking. Spelling review and additional tag categories can be evaluated in later experiments.
