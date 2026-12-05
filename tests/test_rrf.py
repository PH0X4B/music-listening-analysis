import unittest
from importlib import import_module

import duckdb

rrf = import_module("scripts.10_rrf")


class ReciprocalRankTests(unittest.TestCase):
    def test_union_scores_missing_sources_and_ties(self):
        with duckdb.connect() as db:
            def source(name, rows):
                db.execute(f"CREATE TABLE {name} (user_id VARCHAR, track_id VARCHAR, "
                           f"{name}_rank INTEGER, {name}_score DOUBLE)")
                db.executemany(f"INSERT INTO {name} VALUES (?, ?, ?, ?)", rows)

            source("popularity", [("01", "x", 1, 999), ("01", "b", 2, 100), ("1", "z", 1, 20)])
            source("als", [("01", "x", 1, 0.1), ("01", "a", 2, -1.0)])
            source("two_tower", [("01", "c", 1, 0.7), ("01", "x", 2, 0.3)])
            rows = rrf.fused_candidates(db).fetchall()
            self.assertEqual([(r[0], r[1], r[-1]) for r in rows],
                             [("01", "x", 1), ("01", "c", 2), ("01", "a", 3),
                              ("01", "b", 4), ("1", "z", 1)])
            self.assertEqual(rows[0][2:9], (1, 999, 1, 0.1, 2, 0.3, 3))
            self.assertAlmostEqual(rows[0][-2], 2 / 61 + 1 / 62)
            self.assertEqual(rows[2][2:9], (None, None, 2, -1.0, None, None, 1))
