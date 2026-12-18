# Music4All-Onion Music Recommendation

This project recommends unheard songs from cumulative Music4All-Onion listening counts. Popularity, implicit ALS and a PyTorch two-tower model each retrieve up to 100 songs per user. Reciprocal rank fusion (RRF) provides a baseline ranking of their union. LightGBM LambdaRank then learns to reorder that same pool using retrieval signals, song popularity and MusicBrainz genre preferences.

**Best validation result** — M3.1 placed the held-out song in the top ten for 10,882 of 115,780 users, up from 9,053 with RRF. Recall@10 rose from 7.8191% to **9.3989%** and NDCG@10 from 0.043923 to **0.054698**. The final test set remains reserved for evaluation after model selection.

[Validation results](#validation-results) · [Data and notebooks](#data-and-notebooks) · [Experiment storage](#experiment-storage) · [Full reranker validation](#full-reranker-validation)

## Project progress

- [x] Profile the full listening table and verify that every user–track pair is unique
- [x] Check raw tag ID coverage, compare duplicate dictionaries, and deduplicate the tag table
- [x] Validate tag dictionaries, names, and weights, and measure non-empty tag coverage
- [x] Match MusicBrainz standard genre names and aliases, then export the matching tags
- [x] Build weighted canonical genre features and verify track and play coverage
- [x] Implement shared per-user splits and a popularity retrieval baseline
- [x] Compare ALS confidence weights and test the contribution of genre features in two-tower retrieval
- [x] Fuse three top-100 lists and evaluate the merged ranking
- [x] Train a LightGBM reranker and compare it with RRF on the same candidates
- [x] Evaluate six full-data reranker variants, including separate and combined popularity and genre features
- [ ] Select the final model and evaluate it on the reserved test set

## Validation results

All methods use the same hash42 split with one validation song per user. This measures recovery of a hidden song from cumulative listening histories. Recall@10 is the share of users with the target in the first ten positions. NDCG@10 gives more credit for higher positions.

| Method | Recall@10 | Recall@50 | Recall@100 | NDCG@10 |
|---|---:|---:|---:|---:|
| Popularity | 0.6754% | 2.2318% | 3.8444% | 0.003091 |
| ALS, logarithmic confidence | 6.1004% | 14.6787% | 20.9829% | 0.034858 |
| ALS, linear confidence | 6.4053% | 15.3869% | 21.8742% | 0.036479 |
| Two-tower, ID only | 7.3674% | 17.2638% | 23.8202% | 0.041363 |
| Two-tower, ID and genres | 7.5825% | 17.4236% | 23.9895% | 0.042627 |
| RRF, three sources | 7.8191% | 17.8701% | 23.8573% | 0.043923 |
| LightGBM M1 | 8.9022% | 18.3624% | 25.2047% | 0.051882 |
| LightGBM M1.1 | 8.8789% | 18.9420% | 25.8007% | 0.051282 |
| LightGBM M1.2 | 8.8487% | 18.0238% | 24.4507% | 0.051768 |
| LightGBM M2 | 9.2123% | 19.4775% | 27.0124% | 0.053565 |
| LightGBM M3 | 9.2434% | 18.3754% | 25.5243% | 0.053706 |
| LightGBM M3.1 | 9.3989% | 20.0872% | 27.5877% | 0.054698 |

RRF and all six rerankers use the same 31,231,102 validation candidates. The 74,350 users whose targets fell outside this pool contribute zero to both top-ten metrics. Each reranker uses the three source ranks, presence flags and number of sources.

| Variant | Additional features | Hits@10 |
|---|---|---:|
| M1 | Raw retrieval scores | 10,307 |
| M1.1 | None | 10,280 |
| M1.2 | Per-user, per-source min-max scores | 10,245 |
| M2 | M1.2 scores and catalog popularity percentile | 10,666 |
| M3 | M1.2 scores and user–song genre match | 10,702 |
| M3.1 | M1.2 scores, popularity percentile and genre match | 10,882 |

M3.1 led all four metrics. Compared with M3, it moved 1,074 targets into the top ten and 894 out, a net gain of 180 users. It also reached 216 more users than M2 and 637 more than M1.2.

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

Git excludes the entire `data/` directory, including raw files, reference data, generated candidates, metrics and model checkpoints. Use `.venv` for the notebooks and scripts 01–05, then `.venv-recs` for scripts 06–14 and the tests.

## Reproduce the analysis

Run the PowerShell commands from the repository root. The workflow was verified with Python 3.15.2. Select the project's `.venv` as the Notebook kernel.

```powershell
py -3.15 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

1. Place the compressed input files in `data/raw/`. [`01_preview_data.py`](scripts/01_preview_data.py) is an optional preview.
2. Run [01_data_overview.ipynb](01_data_overview.ipynb) through **Save per-track play totals** to create `data/processed/metadata/listening_track_play_totals.tsv`. The full listening scan reads 100,000 rows at a time and uses about 400 MB of temporary disk space for the exact user–track uniqueness check.
3. Deduplicate the tag table, then run [02_tag_quality.ipynb](02_tag_quality.ipynb). [`02_clean_tags.py`](scripts/02_clean_tags.py) checks the dictionaries within duplicate groups and writes `data/processed/metadata/id_tags_dict.tsv`.

   ```powershell
   .\.venv\Scripts\python.exe .\scripts\02_clean_tags.py
   ```

4. Generate `data/reference/musicbrainz_genre_aliases.csv`, then run [03_tag_review.ipynb](03_tag_review.ipynb). [`03_fetch_musicbrainz_genres.py`](scripts/03_fetch_musicbrainz_genres.py) reads the official genre list and queries each alias page. The request delay alone accounts for about 74 minutes for the snapshot used here. Rerun the same command to resume an interrupted download. [MusicBrainz genre list](https://musicbrainz.org/genres)

   ```powershell
   .\.venv\Scripts\python.exe .\scripts\03_fetch_musicbrainz_genres.py --aliases
   ```

5. Export the genre-only table with [`04_filter_genre_tags.py`](scripts/04_filter_genre_tags.py). The script creates `data/processed/metadata/id_tags_genres_only.tsv` and preserves all track IDs. Each retained tag keeps its original name and weight. Tracks without a matching tag have an empty dictionary. Reuse the export if it already exists.

   ```powershell
   .\.venv\Scripts\python.exe .\scripts\04_filter_genre_tags.py
   ```

6. Build canonical track genres and check coverage against the saved per-track listening totals. [05_build_genre_features.py](scripts/05_build_genre_features.py) first checks the mapping rules on a small fixture. A standard name takes priority over an alias. An alias with one target resolves to that genre. Multi-target aliases go to `track_genre_alias_review.tsv` with their track IDs and possible targets. In `track_genre_features.tsv`, each track–genre pair keeps its original tag weight. When several tags resolve to the same genre, the pair takes the maximum of their original weights. Tracks without resolved genres have no rows. Both files live in `data/processed/metadata/`. Existing outputs are checked against the computed rows. A legacy all-ones feature file with identical keys is upgraded in place.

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

The split includes users with at least five distinct tracks. Within each user, DuckDB sorts songs by `hash(42, user_id, track_id)`, breaking ties by track ID. The first song becomes the validation holdout and the second becomes the test holdout. The remaining songs form the training history. Each file in `data/processed/splits/hash42/` contains the original user ID, track ID and cumulative count. The validation file also serves as the cohort list because it contains exactly one row per included user.

The split builder accepts the original compressed TSV or a decompressed TSV via `--source` and checks the source row count. With the pinned DuckDB version, each user's holdouts are independent of the source row order and of other users. Each exported TSV is ordered by user ID and track ID. Reuse existing outputs for subsequent models. To regenerate separately, pass a new directory to `06_split_interactions.py --output` and the same directory to `07_popularity.py --split`.

Popularity aggregates visible counts in DuckDB and scans the resulting song list for each user until it fills the candidate set. [retrieval_metrics.py](scripts/retrieval_metrics.py) takes one rank per holdout user, starting at one. Pass `None` for a missed target, including targets outside the training catalog.

For validation, sum training play counts per track, sort by descending plays and break ties by ascending track ID. Skip each user's training songs and take up to 100 candidates. The stage-specific results directory contains `candidates.tsv.gz` with user ID, track ID, popularity rank and raw score, and `metrics.json` with Recall@10/50/100 and NDCG@10. Every holdout user contributes to the denominator, including users whose target has no visible plays. With one target per user, Hit Rate@K equals Recall@K. Reserve `07_popularity.py --stage test` for final evaluation after model selection. It rebuilds the scores and histories using training plus validation.

The full split includes 115,780 users and 49,776,262 training rows. Validation and test each have 115,780 rows. All validation targets appeared in the training catalog of 56,512 tracks.

## Experiment storage

[project_paths.py](scripts/project_paths.py) defines the layout under `data/processed/`.
Run commands from the project root. Existing output directories are protected against overwrites.

| Location | Contents |
|---|---|
| `metadata/` | Tags, genre weights, alias review and play totals |
| `splits/hash42/`, `splits/inner43/` | Outer split and inner reranker histories and targets |
| `retrieval/outer/<source>/` | Validation retrieval runs and the shared RRF pool |
| `retrieval/inner/<source>/` | Retrieval runs for training the reranker |
| `reranking/labels/` | Training rows, group sizes and counts |
| `reranking/<variant>/` | Model, outer rankings, target ranks and metrics |
| `archive/sample1000/` | Sample inner split, retrieval and reranking in the same layout |

Both [13_rerank_sample.py](scripts/13_rerank_sample.py) and
[14_rerank_full.py](scripts/14_rerank_full.py) use [reranking.py](scripts/reranking.py)
for features, LambdaRank training and evaluation. Select `--variant m1`, `m1_1`,
`m1_2`, `m2`, `m3` or `m3_1`. The sample defaults to M1 and carries forward earlier
rankings in the sequence below. The full runner defaults to M1.2 and compares
each variant independently with the full RRF baseline.

Full reranking reuses `reranking/labels/train.parquet`, `reranking/labels/groups.tsv`
and `retrieval/outer/rrf/candidates.parquet`. Keep both split directories and
`metadata/track_genre_features.tsv` available for feature generation.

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

For each user and song, sum `1 / (60 + rank)` over the sources that retrieved the song. Popularity, linear ALS and the genre tower have equal weight. Scores are rounded to 15 decimal places for tie handling, then ordered descending with track ID ascending as the tiebreaker. The full union is saved in `data/processed/retrieval/outer/rrf/candidates.parquet`. Each row includes the user and track ID, three source ranks and raw scores (null when absent), source count, RRF score and RRF rank. Holdout labels are used only during evaluation. The accompanying `metrics.json` includes the candidate count histogram.

The union contains 31,231,102 user–track pairs. Candidate counts per user range from 186 to 300, with a median of 271 and a mean of 269.75. The union covers 41,430 validation targets (35.7834%).

Use RRF as the pre-reranking baseline when comparing LightGBM on these exact candidates.

## Reranker training sample

Run `./.venv-recs/Scripts/python.exe scripts/11_inner_split.py` once to build
`data/processed/archive/sample1000/splits/inner43/` from the outer training TSV alone.
The script samples 1,000 sorted user IDs with Python seed 42, matching the ALS and two-tower
sample cohort. Within each user it holds out the first track by DuckDB
`hash(43, user_id, track_id)`, breaking ties by track ID. The inner `train.tsv` contains
438,587 history rows. The inner `validation.tsv` holds 1,000 reranker training targets
with their original counts. Use only the inner history to fit retrieval models and build
training features. Reuse existing output instead of overwriting it.

Run the three retrieval scripts on the same inner split without sampling again.
Each writes `candidates.tsv.gz` and `metrics.json` under the sample
`retrieval/inner/<source>/` directory. Here `validation` refers to the inner targets only.

```powershell
$split = 'data/processed/archive/sample1000/splits/inner43'
.\.venv-recs\Scripts\python.exe scripts/07_popularity.py --split $split
.\.venv-recs\Scripts\python.exe scripts/08_implicit_als.py --split $split --weighting linear
.\.venv-recs\Scripts\python.exe scripts/09_two_tower.py --split $split --variant genre --epochs 2
```

| Inner sample | Recall@10 | Recall@50 | Recall@100 | NDCG@10 | Unique hits at 100 |
|---|---:|---:|---:|---:|---:|
| Popularity | 0.6% | 2.0% | 3.1% | 0.002525 | 11 |
| Linear ALS | 4.5% | 11.2% | 16.6% | 0.021952 | 105 |
| Genre two-tower | 2.4% | 7.3% | 10.9% | 0.010980 | 65 |

Each source returned 100 unseen tracks per user. Unique hits count targets missed by
both other sources. The union covers 242 of 1,000 targets across 281,338 distinct
user–track pairs. All metrics include the 14 users whose targets are absent from
the 47,086-track inner catalog.

Run `./.venv-recs/Scripts/python.exe scripts/12_inner_labels.py` to reuse the inner
`retrieval/inner/rrf/candidates.parquet` or build it with `10_rrf.py` if absent.
The inner RRF ranking hits 43, 102 and 142 targets at 10, 50 and 100, with NDCG@10
of 0.023595 across all 1,000 users.

The sample `reranking/labels/` directory contains the complete `labeled.parquet` with one
binary label per candidate and `train.parquet` with all 67,721 rows from the
242 groups containing a positive. The 758 all-zero groups remain in the full table.
Both tables are ordered by user ID and RRF rank. Use `groups.tsv` in file order
for the training group sizes and keep the same row order when adding features.
Exclude IDs and the label from the feature matrix. Never use this filtered training
table as the evaluation cohort.

### Rerankers on the 1,000-user outer validation cohort

Run `./.venv-recs/Scripts/python.exe scripts/13_rerank_sample.py` after building the inner labels
and the full outer RRF pool. Native LightGBM LambdaRank fits 100 fixed rounds on
67,721 rows in 242 inner groups. Inputs are each source's raw score, rank and
presence flag, plus source count. Missing scores and ranks remain NaN.

All rankings use all 270,458 outer candidates for the same 1,000 users. Only
355 targets are in the pool. The other 645 users contribute zero to both metrics.
M1 breaks score ties by ascending track ID.

| Ranking | Hits@10 | Recall@10 | NDCG@10 |
|---|---:|---:|---:|
| RRF | 75 | 7.5% | 0.042715 |
| M1 | 56 | 5.6% | 0.032999 |
| M1.1 | 62 | 6.2% | 0.032960 |
| M1.2 | 68 | 6.8% | 0.038447 |
| M2 | 47 | 4.7% | 0.023379 |
| M3 | 49 | 4.9% | 0.024819 |

M1 gained 15 hits and lost 34. The median nonmissing popularity score was 1,003
in the small training pool and 89,188 in the outer pool from full-scale retrieval.
Treat this run as a pipeline check. The sample `reranking/m1/` directory
contains `model.txt`, `candidates.parquet`, `target_ranks.tsv` and `metrics.json`.

After M1, run `./.venv-recs/Scripts/python.exe scripts/13_rerank_sample.py --variant m1_1`.
M1.1 removes all three raw scores, keeping ranks, presence flags and source count.
Training groups, hyperparameters, candidate keys and tie handling stay fixed.
The `reranking/m1_1/` directory includes all three rankings in
`candidates.parquet` and `target_ranks.tsv`. Compared with M1, M1.1 gained 22
top-ten hits and lost 16. First-place hits fell from 15 to 10.

After M1.1, run `./.venv-recs/Scripts/python.exe scripts/13_rerank_sample.py --variant m1_2`.
M1.2 scales each source's scores to [0, 1] separately for each user in each split.
Missing scores stay missing and constant observed scores map to zero. Ranks,
presence flags and source count are unchanged. The `reranking/m1_2/`
directory includes all four rankings. M1.2 gained 19 top-ten hits and lost 13
against M1.1, gaining 14 and losing 21 against RRF.

After M1.2, run `./.venv-recs/Scripts/python.exe scripts/13_rerank_sample.py --variant m2`.
M2 adds one feature to M1.2. Sum visible plays by track and apply ascending
`percent_rank()` across the entire catalog before joining candidates. Tracks with
equal play totals share a percentile. Use only the inner training TSV for fitting
(47,086 tracks) and the full outer training TSV for validation (56,512 tracks).
The `reranking/m2/` directory contains all five rankings. M2 gained 11
top-ten hits and lost 32 relative to M1.2.

Run `./.venv-recs/Scripts/python.exe scripts/13_rerank_sample.py --variant m3` after M2
to carry its saved ranking into the comparison. M3 adds only `genre_match` to M1.2.
Normalize genre weights per song, average tagged history vectors by play count,
then take the dot product with each candidate's normalized vector. Build profiles
separately from the inner and outer training histories. Disjoint genres score zero.
Missing profiles or untagged candidates yield NULL (1,240 training rows and 7,338
outer rows). The `reranking/m3/` directory includes all six rankings and
the candidate-level genre match. M3 gained 11 hits and lost 30 against M1.2.

## Full reranker validation

Start from the shared hash42 training file and the full outer RRF pool generated
by scripts 06–10. The 1,000-user sample is optional. Run each step once.
After building the full inner labels, run just the `m3_1` variant to reproduce
the best validation model, or run all six commands for the comparison.

```powershell
$split = 'data/processed/splits/inner43'
$python = '.\.venv-recs\Scripts\python.exe'
& $python scripts/11_inner_split.py --full
& $python scripts/07_popularity.py --split $split
& $python scripts/08_implicit_als.py --split $split --weighting linear
& $python scripts/09_two_tower.py --split $split --variant genre --epochs 2 --device cuda
& $python scripts/12_inner_labels.py --full
& $python scripts/14_rerank_full.py --variant m1
& $python scripts/14_rerank_full.py --variant m1_1
& $python scripts/14_rerank_full.py --variant m1_2
& $python scripts/14_rerank_full.py --variant m2
& $python scripts/14_rerank_full.py --variant m3
& $python scripts/14_rerank_full.py --variant m3_1
```

The full inner split hides one track per user with seed 43 and retains 49,660,482
interactions. The label script builds the inner RRF pool if missing. Its 31,279,057
pairs cover 40,914 targets. All six variants train for 100 rounds on 11,007,609
rows in those 40,914 groups. M1 uses raw source scores, M1.1 omits them, and M1.2
uses per-user, per-source min-max scaling. Prediction batches keep each user's
full pool together. M2 adds only the catalog-wide play-count percentile to M1.2.
M3 adds only the genre match to M1.2. M3.1 adds both features to M1.2 for a
total of 12 inputs. Each feature uses the corresponding inner
or outer training history. Genre matching processes up to 4,000 users at once
to limit memory use before expanding tracks into genres.
The model, candidate rankings, per-user target ranks and metrics are saved under
`data/processed/reranking/<variant>/`.

## Run the tests

From the project root, use the recommendation environment to check two-tower masking, RRF merging and ties, label grouping, feature calculations and batched ranking on small fixtures.

```powershell
.\.venv-recs\Scripts\python.exe -m unittest discover -s tests
```
