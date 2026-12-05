import unittest
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from scipy.sparse import csr_matrix

tower = import_module("scripts.09_two_tower")


class TwoTowerTests(unittest.TestCase):
    def test_mask_matches_explicit_negative_selection_with_partial_group(self):
        torch.manual_seed(42)
        model = tower.TwoTower(3, 12)
        users = torch.arange(131) % 3
        items = torch.arange(131) % 12
        weights = 1 + torch.arange(131) % 4
        known = np.zeros((3, 12), dtype=bool)
        known[users.numpy(), items.numpy()] = True
        known[0, 11] = True
        bits = torch.from_numpy(tower.packed_history(csr_matrix(known)))
        actual = tower.batch_loss(model, users, items, weights, bits)

        terms = []
        for position, (user, item) in enumerate(zip(users.tolist(), items.tolist())):
            start = position // tower.GROUP * tower.GROUP
            group = items[start:start + tower.GROUP].tolist()
            negatives = [other for other in group if not known[user, other]]
            scores = model.encode_songs(torch.tensor([item] + negatives)) @ model.encode_users(users[position])
            terms.append(-torch.log_softmax(scores / tower.TEMPERATURE, dim=0)[0])
        expected = (torch.stack(terms) * weights).sum() / weights.sum()
        torch.testing.assert_close(actual, expected)

    def test_genre_weights_and_missing_profile(self):
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "genres.tsv"
            source.write_text("track_id\tgenre\tvalue\na\trock\t75\na\tpop\t25\nx\trare\t1\n")
            profiles, genres = tower.content_features(["a", "b"], source)
            self.assertEqual(genres, ["rock", "pop"])
            torch.testing.assert_close(profiles, torch.tensor([[0.75, 0.25], [0., 0.]]))


if __name__ == "__main__":
    unittest.main()
