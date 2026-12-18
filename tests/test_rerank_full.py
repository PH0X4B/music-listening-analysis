import unittest
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

full = import_module("scripts.14_rerank_full")


class RankByFirstFeature:
    def predict(self, x, num_threads):
        return x[:, 0]


class BatchTest(unittest.TestCase):
    def test_complete_user_windows_and_ties(self):
        with TemporaryDirectory() as tmp, duckdb.connect() as db:
            db.execute("""
                CREATE TABLE cohort AS SELECT * FROM (VALUES ('1'), ('10'), ('2')) t(user_id);
                CREATE TABLE outer_pool AS
                SELECT user_id, track_id, r AS rrf_rank, r AS popularity_rank,
                       score + CAST(user_id AS INTEGER) AS popularity_score,
                       NULL::DOUBLE AS als_score, NULL::INTEGER AS als_rank,
                       NULL::DOUBLE AS two_tower_score, NULL::INTEGER AS two_tower_rank,
                       1 AS source_count
                FROM cohort CROSS JOIN (VALUES ('c', 1, 4), ('a', 2, 4), ('b', 3, 1)) t(track_id,r,score)
            """)
            path = Path(tmp) / "scores.parquet"
            full.predict_batches(db, RankByFirstFeature(), Path(tmp), path, batch_users=2)
            db.read_parquet(str(path)).create_view("result")
            rows = db.sql("""
                SELECT track_id, m1_2_score, m1_2_rank FROM result ORDER BY user_id, m1_2_rank
            """).fetchall()
            self.assertEqual(rows, [("a", 1, 1), ("c", 1, 2), ("b", 0, 3)] * 3)
