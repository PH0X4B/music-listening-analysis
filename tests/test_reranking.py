import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import numpy as np

from scripts import reranking


class GenreMatchTest(unittest.TestCase):
    def test_joint_features_keep_candidates_and_match_separate_runs(self):
        with TemporaryDirectory() as tmp, duckdb.connect() as db:
            split = Path(tmp)
            tags = split / "tags.tsv"
            tags.write_text("track_id\tgenre\tvalue\na\trock\t1\nb\trock\t1\nb\tpop\t3\n")
            (split / "train.tsv").write_text("user_id\ttrack_id\tcount\nu\ta\t3\nv\tb\t5\nv\tc\t1\n")
            db.execute("""
                CREATE TABLE sample AS FROM (VALUES ('u','b',5), ('u','c',NULL))
                t(user_id, track_id, popularity_score)
            """)
            for variant in ("m2", "m3", "m3_1"):
                db.execute(f"CREATE VIEW {variant} AS FROM sample")
                view = reranking.enrich(db, variant, reranking.VARIANTS[variant], split, tags)
                db.execute(f"CREATE VIEW result_{variant} AS FROM {view}")
            rows = db.sql("""
                SELECT j.popularity_percentile, j.genre_match, p.popularity_percentile, g.genre_match
                FROM result_m3_1 j JOIN result_m2 p USING (user_id, track_id)
                JOIN result_m3 g USING (user_id, track_id) ORDER BY track_id
            """).fetchall()
            self.assertEqual(rows, [(1, 0.25, 1, 0.25), (0, None, 0, None)])
            self.assertEqual(list(reranking.M31_FEATURES),
                             [*reranking.M12_FEATURES, "popularity_percentile", "genre_match"])

    def test_play_weights_missing_and_disjoint_genres(self):
        with TemporaryDirectory() as tmp, duckdb.connect() as db:
            tags = Path(tmp) / "tags.tsv"
            tags.write_text("track_id\tgenre\tvalue\na\trock\t3\na\tpop\t1\nb\tpop\t1\n"
                            "c\trock\t1\nc\tpop\t3\nd\tjazz\t1\n")
            history = Path(tmp) / "train.tsv"
            history.write_text("user_id\ttrack_id\tcount\nu\ta\t3\nu\tb\t1\nu\tx\t7\nv\tx\t1\n")
            db.execute("""
                CREATE TABLE sample AS FROM (VALUES ('u','c'), ('u','d'), ('u','z'), ('v','c'))
                t(user_id, track_id)
            """)
            view = reranking.add_genre_match(db, "sample", history, tags, batch_users=1)
            rows = db.sql(f"SELECT genre_match FROM {view} ORDER BY user_id, track_id").fetchall()
            self.assertEqual(rows, [(0.46875,), (0,), (None,), (None,)])
            self.assertEqual(list(reranking.M3_FEATURES), [*reranking.M12_FEATURES, "genre_match"])


class PopularityTest(unittest.TestCase):
    def test_full_catalog_ties_and_separate_histories(self):
        with TemporaryDirectory() as tmp, duckdb.connect() as db:
            for stage, count, expected in (("inner_pool", 1, 1 / 3), ("outer_pool", 8, 0)):
                history = Path(tmp) / f"{stage}.tsv"
                history.write_text("user_id\ttrack_id\tcount\n"
                                   f"u\ta\t{count}\nu\tb\t2\nv\tb\t1\nv\tc\t3\nu\td\t5\n")
                db.execute(f"""
                    CREATE TABLE {stage} AS FROM (VALUES ('b', NULL), ('c', 3))
                    t(track_id, popularity_score)
                """)
                view = reranking.add_popularity(db, stage, history)
                values = db.sql(f"SELECT popularity_percentile FROM {view}").fetchall()
                self.assertEqual(values, [(expected,), (expected,)])


class MinMaxTest(unittest.TestCase):
    def test_per_user_per_source_and_missing_values(self):
        with duckdb.connect() as db:
            db.execute("""
                CREATE TABLE sample AS FROM (VALUES
                    ('a', 1, 10, 2, -3, 2, NULL, NULL, 2),
                    ('a', 2, 30, 1, -1, 1, 0.5, 1, 3),
                    ('a', 3, 15, 3, NULL, NULL, 0.5, 2, 2),
                    ('b', 1, 30, 2, NULL, NULL, NULL, NULL, 1),
                    ('b', 2, 50, 1, NULL, NULL, NULL, NULL, 1)
                ) t(user_id, idx, popularity_score, popularity_rank, als_score, als_rank,
                    two_tower_score, two_tower_rank, source_count)
            """)
            x = reranking.matrix(db, "sample", "user_id, idx", reranking.M12_FEATURES)
            raw = reranking.matrix(db, "sample", "user_id, idx")
        np.testing.assert_allclose(x[:, [0, 3, 6]], [
            [0, 0, np.nan], [1, 1, 0], [0.25, np.nan, 0],
            [0, np.nan, np.nan], [1, np.nan, np.nan],
        ], equal_nan=True)
        unchanged = [1, 2, 4, 5, 7, 8, 9]
        np.testing.assert_array_equal(x[:, unchanged], raw[:, unchanged])
