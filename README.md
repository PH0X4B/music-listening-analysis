# Music Listening Analysis

A music listening behavior and track tag analysis project using the Music4All-Onion dataset.

## Project Goals

- Explore music listening behavior across users.
- Assess the quality and coverage of track tags.
- Prepare data for music preference analysis and recommendation experiments.

## Current Progress

- [x] Preview the data and understand its fields
- [x] Compute basic statistics for the full listening dataset
- [x] Check track ID coverage in the tag table
- [x] Identify duplicate track IDs and compare their tag dictionaries
- [ ] Remove duplicate tag records
- [ ] Check empty tags and usable tag coverage
- [ ] Analyze user preferences
- [ ] Develop and evaluate recommendation methods

## Data

Source: [Music4All-Onion](https://zenodo.org/records/15394646).

This project uses the following files:

| File | Description |
|---|---|
| `userid_trackid_count.tsv.bz2` | Cumulative play counts for user–track pairs |
| `id_tags_dict.tsv.bz2` | Track tags and their corresponding weights |

The `track_id` column in the listening table corresponds to the `id` column in the tag table.

Tag weights are neither user ratings nor play counts.

The raw data is not included in this repository. Download the files separately and place them in `data/raw/`.

## Project Structure

```text
Data_Project/
    README.md
    requirements.txt
    .gitignore
    01_data_overview.ipynb
    scripts/
        01_preview_data.py
    data/
        raw/
```

The `data/` and `.venv/` directories are stored locally and excluded from Git.

## Getting Started

Run the following commands in PowerShell from the project root.

### 1. Create a Virtual Environment

```powershell
python -m venv .venv
```

### 2. Install Dependencies

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. Preview the Data

```powershell
.\.venv\Scripts\python.exe scripts/01_preview_data.py --rows 3
```

### 4. Run the Analysis

Open `01_data_overview.ipynb` in VS Code, select the Python interpreter in the project's `.venv` as the notebook kernel, and run the cells in order.

Full-dataset statistics require scanning the listening data file. Runtime depends on your hardware.

## Current Findings

| Metric | Result |
|---|---:|
| Unique users | 119,140 |
| Unique tracks in the listening data | 56,512 |
| Rows in the listening table | 50,016,042 |
| Total play count | 252,984,396 |
| Track ID coverage in the tag table | 99.37% |
| Track IDs appearing more than once in the tag table | 974 |
| Extra rows due to duplicate track IDs | 983 |
| Duplicate track IDs with conflicting tag dictionaries | 0 |

### Preliminary Conclusions

- No missing values were detected in the three listening table columns, and all play counts are positive.
- Most tracks in the listening data have matching IDs in the tag table.
- Tag dictionaries are identical within each duplicate ID group, supporting deduplication by retaining one record per ID.

### Current Limitations

- A matching track ID does not guarantee non-empty or valid tags.
- The uniqueness of user–track pairs in the listening table has not yet been verified.
- A cleaned tag file has not yet been generated.
- Recommendation models have not yet been trained or evaluated.

## Next Steps

1. Deduplicate the tag data using a standalone script.
2. Check empty tags and the distribution of tag counts.
3. Calculate tag coverage weighted by play counts.
4. Analyze user listening behavior and music preferences.