import json
import unittest
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

labels = import_module("scripts.12_inner_labels")


class InnerLabelTest(unittest.TestCase):
    def test_keep_missed_user_only_in_full_pool(self):
        with TemporaryDirectory() as tmp, duckdb.connect() as db:
            db.execute("""
                CREATE TABLE candidates AS FROM (VALUES
                    ('b','x',1), ('a','x',2), ('a','y',1)
                ) c(user_id, track_id, rrf_rank);
                CREATE TABLE targets AS FROM (VALUES ('a','x'), ('b','z')) t(user_id, track_id);
                CREATE TABLE history AS FROM (VALUES ('a','z')) h(user_id, track_id);
            """)
            output = Path(tmp)
            metrics = dict(users=2, candidate_rows=3, pool_hits=1)
            labels.export_labels(db, output, metrics)
            self.assertEqual(db.read_parquet(str(output / "labeled.parquet")).fetchall(),
                             [('a', 'y', 1, 0), ('a', 'x', 2, 1), ('b', 'x', 1, 0)])
            self.assertEqual(db.read_parquet(str(output / "train.parquet")).fetchall(),
                             [('a', 'y', 1, 0), ('a', 'x', 2, 1)])
            self.assertEqual((output / "groups.tsv").read_text().splitlines(), ["user_id\tgroup_size", "a\t2"])
            self.assertEqual(json.loads((output / "metrics.json").read_text())["zero_groups"], 1)
            db.execute("INSERT INTO history VALUES ('a','y')")
            with self.assertRaisesRegex(ValueError, "previously heard"):
                labels.export_labels(db, output, metrics)
