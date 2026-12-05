# Music4All-Onion Music Recommendation

This project uses cumulative listening counts to retrieve songs with Popularity, implicit ALS and PyTorch two-tower models. It tests whether MusicBrainz genre features improve retrieval and combines the three candidate lists with reciprocal rank fusion (RRF).

## Project progress

- [x] Profile the full listening table and verify that every user–track pair is unique
- [x] Check raw tag ID coverage, compare duplicate dictionaries, and deduplicate the tag table
- [x] Validate tag dictionaries, names, and weights, and measure non-empty tag coverage
- [x] Match MusicBrainz standard genre names and aliases, then export the matching tags
- [x] Build weighted canonical genre features and verify track and play coverage
- [x] Implement shared per-user splits and a popularity retrieval baseline
- [x] Compare ALS confidence weights and test the contribution of genre features in two-tower retrieval
- [x] Fuse three top-100 lists and evaluate the merged ranking
- [ ] Train a LightGBM reranker and compare it with RRF on the same candidates

## Validation results

All six methods use the same hash42 split with one validation song per user and 115,780 users. The experiment measures recovery of randomly held-out songs from cumulative listening histories. Final test evaluation is reserved until after model selection.

| Method | Recall@10 | Recall@50 | Recall@100 | NDCG@10 |
|---|---:|---:|---:|---:|
| Popularity | 0.6754% | 2.2318% | 3.8444% | 0.003091 |
| ALS, logarithmic confidence | 6.1004% | 14.6787% | 20.9829% | 0.034858 |
| ALS, linear confidence | 6.4053% | 15.3869% | 21.8742% | 0.036479 |
| Two-tower, ID only | 7.3674% | 17.2638% | 23.8202% | 0.041363 |
| Two-tower, ID and genres | 7.5825% | 17.4236% | 23.9895% | 0.042627 |
| RRF, three sources | 7.8191% | 17.8701% | 23.8573% | 0.043923 |

The genre tower achieved the highest Recall@100. RRF placed 274 more validation songs in the top 10 than the genre tower and 153 fewer in the top 100.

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

Git excludes the datasets, generated candidates, model checkpoints and both virtual environments. Use `.venv` for the notebooks and scripts 01–05, then `.venv-recs` for scripts 06–10.

## Reproduce the analysis

Run the PowerShell commands from the repository root. The workflow was verified with Python 3.15.2. Select the project's `.venv` as the Notebook kernel.

```powershell
py -3.15 -m venv .venv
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

6. Build canonical track genres and check coverage against the saved per-track listening totals. [05_build_genre_features.py](scripts/05_build_genre_features.py) first checks the mapping rules on a small fixture. A standard name takes priority over an alias. An alias with one target resolves to that genre. Multi-target aliases go to `track_genre_alias_review.tsv` with their track IDs and possible targets. In `track_genre_features.tsv`, each track–genre pair keeps its original tag weight. When several tags resolve to the same genre, the pair takes the maximum of their original weights. Tracks without resolved genres have no rows. Both files live in `data/processed/`. Existing outputs are checked against the computed rows. A legacy all-ones feature file with identical keys is upgraded in place.

   ```powershell
   .\.venv\Scripts\python.exe .\scripts\05_build_genre_features.py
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
| At least one resolved canonical genre | 43,280 / 56,512 (76.59%) | 244,015,753 / 252,984,396 (96.45%) |

The 662,741 filtered track–tag entries yield **637,216 weighted track–genre pairs** across **83,772 tracks** and **1,075 canonical genres**. No observed tag required ambiguity review after applying standard-name priority.

Adding aliases increased the number of matched original tag names from **1,000 to 1,352** and covered **415 additional listening tracks**. Matching compares the complete name after trimming outer whitespace and folding case. These results use a MusicBrainz snapshot with **2,226 standard genre names**.

## Shared split and popularity baseline

Use the separate Python 3.12 recommendation environment from the project root. DuckDB handles sorting and aggregating the listening data. The recommendation dependencies include SciPy and implicit for ALS and the CUDA 12.8 build of PyTorch 2.9.1 for the two-tower models. The reported GPU runs used an NVIDIA GeForce RTX 4080 Laptop GPU on Windows.

```powershell
py -3.12 -m venv .venv-recs
.\.venv-recs\Scripts\python.exe -m pip install -r requirements-recs.txt
.\.venv-recs\Scripts\python.exe .\scripts\06_split_interactions.py
.\.venv-recs\Scripts\python.exe .\scripts\07_popularity.py
```

The split includes users with at least five distinct tracks. Within each user, DuckDB sorts songs by `hash(42, user_id, track_id)`, breaking ties by track ID. The first song becomes the validation holdout and the second becomes the test holdout. The remaining songs form the training history. Each file in `data/processed/listening_split_hash42/` contains the original user ID, track ID and cumulative count. The validation file also serves as the cohort list because it contains exactly one row per included user.

The split builder accepts the original compressed TSV or a decompressed TSV via `--source` and checks the source row count. With the pinned DuckDB version, each user's holdouts are independent of the source row order and of other users. Each exported TSV is ordered by user ID and track ID. Reuse existing outputs for subsequent models. To regenerate separately, pass a new directory to `06_split_interactions.py --output` and the same directory to `07_popularity.py --split`.

Popularity aggregates visible counts in DuckDB and scans the resulting song list for each user until it fills the candidate set. [retrieval_metrics.py](scripts/retrieval_metrics.py) takes one rank per holdout user, starting at one. Pass `None` for a missed target, including targets outside the training catalog.

For validation, sum training play counts per track, sort by descending plays and break ties by ascending track ID. Skip each user's training songs and take up to 100 candidates. The stage-specific results directory contains `candidates.tsv.gz` with user ID, track ID, popularity rank and raw score, and `metrics.json` with Recall@10/50/100 and NDCG@10. Every holdout user contributes to the denominator, including users whose target has no visible plays. With one target per user, Hit Rate@K equals Recall@K. Reserve `07_popularity.py --stage test` for final evaluation after model selection. It rebuilds the scores and histories using training plus validation.

The full split includes 115,780 users and 49,776,262 training rows. Validation and test each have 115,780 rows. All validation targets appeared in the training catalog of 56,512 tracks.

## Implicit ALS retrieval

[08_implicit_als.py](scripts/08_implicit_als.py) fits CPU ALS on the same hash42 training histories. Both runs use 32 factors, 10 alternating updates of each factor matrix, regularization 0.1 and random seed 42. The sparse matrix stores confidence for observed user–track pairs: `1 + log1p(count)` or `1 + count`. The model multiplier is 1. Training uses the original cumulative counts. Validation holdouts provide the evaluation labels.

```powershell
.\.venv-recs\Scripts\python.exe .\scripts\08_implicit_als.py --sample-users 1000
.\.venv-recs\Scripts\python.exe .\scripts\08_implicit_als.py
```

The sample run selects users with a fixed seed and limits the training catalog to their histories. The full run compares both variants against the existing hash42 Popularity candidates. To run one variant, use `--weighting log` or `--weighting linear`. Each variant saves `model.npz`, its ordered user and track ID mappings, the top 100 unseen candidates with ranks and scores, and validation metrics in its own directory under `data/processed/`. An existing result directory is protected from overwrites.

Among the 115,780 validation users, linear ALS alone retrieved the target for 22,365 users missed by Popularity. Popularity added 1,490 users missed by linear ALS, and 2,961 users were hits for both. Their union covers 26,816 users with up to 200 candidates per user. Use linear confidence as the ALS reference for subsequent retrieval comparisons.

## PyTorch two-tower retrieval

[09_two_tower.py](scripts/09_two_tower.py) compares ID-only embeddings against the same model with a weighted sum of learned genre embeddings added to the song tower. Each song's genre weights sum to one when a profile exists. Missing profiles contribute a zero vector. Both towers output unit vectors, and their dot product scores each user–song pair.

```powershell
.\.venv-recs\Scripts\python.exe .\scripts\09_two_tower.py --sample-users 1000
.\.venv-recs\Scripts\python.exe .\scripts\09_two_tower.py
```

The two variants use the same ID initialization and shuffle seed (42). Each epoch visits every training interaction once. Groups of up to 128 pairs supply in-batch negatives. The loss masks other known training positives and duplicate positive songs for each user. It weights each observed pair by `1 + log1p(count)`. Defaults are 32 dimensions, 2 epochs, Adam with learning rate 0.003, batch size 4,096 and softmax temperature 0.12.

Validation scores the full training catalog in batches, excludes previously heard songs and exports up to 100 candidates per user. Each variant saves the weights and encoded user/song vectors in `model.pt`, ordered ID mappings, ranked candidates and metrics. The overlap report uses linear ALS on the same split and cohort. Sample and full runs have separate output directories. Use `--variant id` or `--variant genre` for a single model.

Adding genres brought 2,923 new top-100 hits and lost 2,727 ID-only hits, a net gain of 196 users. The genre tower retrieved 14,624 targets missed by linear ALS. Adding it to the union of Popularity and linear ALS covered 41,430 of 115,780 validation users, with up to 300 candidates per user. The final test set remains reserved for evaluation after model selection.

## Reciprocal rank fusion

Run [10_rrf.py](scripts/10_rrf.py) after generating the three full validation candidate files.

```powershell
.\.venv-recs\Scripts\python.exe .\scripts\10_rrf.py
```

For each user and song, sum `1 / (60 + rank)` over the sources that retrieved the song. Popularity, linear ALS and the genre tower have equal weight. Scores are rounded to 15 decimal places for tie handling, then ordered descending with track ID ascending as the tiebreaker. The full union is saved in `data/processed/listening_split_hash42_rrf_validation/candidates.parquet`. Each row includes the user and track ID, three source ranks and raw scores (null when absent), source count, RRF score and RRF rank. Holdout labels are used only during evaluation. The accompanying `metrics.json` includes the candidate count histogram.

The union contains 31,231,102 user–track pairs. Candidate counts per user range from 186 to 300, with a median of 271 and a mean of 269.75. The union covers 41,430 validation targets (35.7834%).

Use RRF as the pre-reranking baseline when comparing LightGBM on these exact candidates.

## Run the tests

From the project root, use the recommendation environment to check the two-tower training mask, genre weighting and RRF merge and tie rules on small fixtures.

```powershell
.\.venv-recs\Scripts\python.exe -m unittest discover -s tests
```
