"""Feature definitions, LambdaRank training and validation shared by both run sizes."""

import csv
from importlib import import_module

import lightgbm as lgb
import numpy as np

if __package__:
    from . import project_paths as paths
    from .retrieval_metrics import evaluate_ranks as score_ranks
else:
    import project_paths as paths
    from retrieval_metrics import evaluate_ranks as score_ranks

OUTER = paths.OUTER
GENRES = paths.GENRES
inner = import_module(".11_inner_split" if __package__ else "11_inner_split", __package__)
rrf = import_module(".10_rrf" if __package__ else "10_rrf", __package__)
FEATURES = {}
for source in rrf.SOURCES:
    for field in ("score", "rank"):
        name = f"{source}_{field}"
        FEATURES[name] = name
    FEATURES[f"{source}_hit"] = f"({source}_rank IS NOT NULL)::INTEGER"
FEATURES["source_count"] = "source_count"
M11_FEATURES = {k: v for k, v in FEATURES.items() if not k.endswith("_score")}


def minmax(column):
    low = f"min({column}) OVER (PARTITION BY user_id)"
    high = f"max({column}) OVER (PARTITION BY user_id)"
    return (f"CASE WHEN {column} IS NULL THEN NULL WHEN {high} = {low} THEN 0.0 "
            f"ELSE ({column} - {low}) / ({high} - {low}) END")


M12_FEATURES = {}
for name, expr in FEATURES.items():
    if name.endswith("_score"):
        M12_FEATURES[name + "_minmax"] = minmax(name)
    else:
        M12_FEATURES[name] = expr
M2_FEATURES = dict(M12_FEATURES, popularity_percentile="popularity_percentile")
M3_FEATURES = dict(M12_FEATURES, genre_match="genre_match")
M31_FEATURES = M2_FEATURES | M3_FEATURES
VARIANTS = {"m1": FEATURES, "m1_1": M11_FEATURES, "m1_2": M12_FEATURES,
            "m2": M2_FEATURES, "m3": M3_FEATURES, "m3_1": M31_FEATURES}
PARAMS = dict(objective="lambdarank", metric="ndcg", eval_at=[10], learning_rate=0.05,
              num_leaves=15, seed=42, num_threads=4, deterministic=True, force_col_wise=True)
ROUNDS = 100


def add_popularity(db, table, history):
    # Rank the complete visible catalog before restricting to candidate tracks.
    catalog = f"{table}_catalog"
    db.read_csv(str(history), header=True, delimiter="\t",
                columns=inner.outer.COLUMNS).create_view(f"{table}_history")
    db.execute(f"""
        CREATE TEMP TABLE {catalog} AS
        SELECT track_id, sum(count) AS plays,
               percent_rank() OVER (ORDER BY sum(count)) AS popularity_percentile
        FROM {table}_history GROUP BY track_id
    """)
    joined = f"{table}_enriched"
    db.execute(f"""
        CREATE TEMP VIEW {joined} AS
        SELECT * FROM {table} LEFT JOIN {catalog} USING (track_id)
    """)
    if db.sql(f"""
        SELECT 1 FROM {joined}
        WHERE popularity_percentile IS NULL OR popularity_score <> plays LIMIT 1
    """).fetchall():
        raise ValueError("Candidate missing from visible history or inconsistent popularity score.")
    return joined


def add_genre_match(db, table, history, genres=GENRES, batch_users=4000):
    """Dot product of play-weighted user preferences and normalized track genres."""
    db.read_csv(str(genres), delimiter="\t", header=True, columns={
        "track_id": "VARCHAR", "genre": "VARCHAR", "value": "INTEGER"
    }).create_view(f"{table}_tags")
    db.read_csv(str(history), header=True, delimiter="\t",
                columns=inner.outer.COLUMNS).create_view(f"{table}_history")
    db.execute(f"""
        CREATE TEMP TABLE {table}_songs AS
        SELECT track_id, genre, value / sum(value) OVER (PARTITION BY track_id) AS weight
        FROM {table}_tags;

        CREATE TEMP TABLE {table}_visible AS
        SELECT * FROM {table}_history SEMI JOIN (SELECT DISTINCT user_id FROM {table}) USING (user_id)
        ORDER BY user_id;
        CREATE TEMP TABLE {table}_matches (user_id VARCHAR, track_id VARCHAR, genre_match DOUBLE);
    """)
    # Restrict both inputs before expanding tracks into genre rows.
    users = [u for u, in db.sql(f"SELECT DISTINCT user_id FROM {table} ORDER BY user_id").fetchall()]
    for start in range(0, len(users), batch_users):
        batch = users[start:start + batch_users]
        db.execute(f"""
            INSERT INTO {table}_matches
            WITH mass AS (
                SELECT user_id, genre, sum(h.count * s.weight) AS plays
                FROM {table}_visible h JOIN {table}_songs s USING (track_id)
                WHERE user_id BETWEEN $1 AND $2 GROUP BY user_id, genre
            ), profiles AS MATERIALIZED (
                SELECT user_id, genre, plays / sum(plays) OVER (PARTITION BY user_id) AS preference
                FROM mass
            )
            SELECT c.user_id, c.track_id,
                   round(coalesce(sum(s.weight * p.preference), 0), 12) AS genre_match
            FROM (SELECT user_id, track_id FROM {table} WHERE user_id BETWEEN $1 AND $2) c
            SEMI JOIN profiles USING (user_id)
            JOIN {table}_songs s USING (track_id)
            LEFT JOIN profiles p USING (user_id, genre)
            GROUP BY c.user_id, c.track_id ORDER BY c.user_id
        """, [batch[0], batch[-1]])
        print(f"Genre matches for {table}: {start + len(batch):,} / {len(users):,} users", flush=True)
    db.execute(f"""
        DROP TABLE {table}_visible;
        DROP TABLE {table}_songs;
        CREATE TEMP VIEW {table}_enriched AS
        SELECT * FROM {table} LEFT JOIN {table}_matches USING (user_id, track_id)
    """)
    return f"{table}_enriched"


def matrix(db, table, order, features=FEATURES):
    columns = ", ".join(f"({expr})::DOUBLE AS f{i}" for i, expr in enumerate(features.values()))
    arrays = db.execute(f"SELECT {columns} FROM {table} ORDER BY {order}").fetchnumpy()
    return np.column_stack([np.ma.filled(col, np.nan) for col in arrays.values()])


def enrich(db, table, features, split, genres=GENRES):
    if "genre_match" in features:
        table = add_genre_match(db, table, split / "train.tsv", genres)
    if "popularity_percentile" in features:
        table = add_popularity(db, table, split / "train.tsv")
    return table


def train(db, output, features, split):
    label_dir = paths.label_dir(split)
    db.read_parquet(str(label_dir / "train.parquet")).create_view("training")
    with (label_dir / "groups.tsv").open(encoding="utf-8", newline="") as stream:
        groups = [(r["user_id"], int(r["group_size"])) for r in csv.DictReader(stream, delimiter="\t")]
    actual = db.sql("""
        SELECT user_id, count(*), sum(label) FROM training GROUP BY user_id ORDER BY user_id
    """).fetchall()
    if actual != [(u, n, 1) for u, n in groups]:
        raise ValueError("Training groups or positive counts do not match.")
    order = "user_id, rrf_rank"
    table = enrich(db, "training", features, split)
    x = matrix(db, table, order, features)
    y = db.execute(f"SELECT label FROM training ORDER BY {order}").fetchnumpy()["label"]
    data = lgb.Dataset(x, label=y, group=[n for _, n in groups], feature_name=list(features))
    model = lgb.train(PARAMS, data, num_boost_round=ROUNDS)
    model.save_model(str(output / "model.txt"))
    return model, len(groups), len(y)


def evaluate_ranks(db, path, output, methods, expected_users, expected_rows):
    db.read_parquet(str(path)).create_view("ranked")
    if db.sql("""
        SELECT user_id FROM ranked GROUP BY user_id
        HAVING count(*) != count(DISTINCT track_id) OR min(rrf_rank) != 1
            OR max(rrf_rank) != count(*) OR count(DISTINCT rrf_rank) != count(*)
    """).fetchall():
        raise ValueError("Invalid candidate keys or baseline ranks.")
    # Read outer targets only after all rankings have been persisted.
    db.read_csv(str(OUTER / "validation.tsv"), delimiter="\t", header=True,
                all_varchar=True).create_view("targets")
    rank_names = [f"{name}_rank" for name in methods]
    rows = db.sql(f"""
        SELECT c.user_id, t.track_id, {", ".join(rank_names)} FROM cohort c
        LEFT JOIN targets t USING (user_id)
        LEFT JOIN ranked r USING (user_id, track_id) ORDER BY c.user_id
    """).fetchall()
    users, total = db.sql("SELECT count(DISTINCT user_id), count(*) FROM ranked").fetchall()[0]
    if (len(rows) != users or users != expected_users or total != expected_rows
            or any(t is None or len({r is None for r in ranks}) != 1 for _, t, *ranks in rows)):
        raise ValueError("Incomplete validation cohort or rankings.")
    with (output / "target_ranks.tsv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(["user_id", "track_id", *rank_names])
        writer.writerows(rows)
    metrics = {name: score_ranks([r[i] for r in rows])
               for i, name in enumerate(methods, 2)}
    return dict(candidate_rows=total, pool_hits=sum(r[2] is not None for r in rows),
                gained_at_10=sum(r[-1] <= 10 < r[2] for r in rows if r[2]),
                lost_at_10=sum(r[2] <= 10 < r[-1] for r in rows if r[2]), **metrics)
