"""Run on generated tensors only. No external resources are read."""

import unittest

import numpy as np
import torch

from deal_ddi import DEALDDI
from deal_ddi.cold_start import _choose_event


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        rng = np.random.default_rng(9)
        nodes = np.arange(12)
        cls.train = np.column_stack((nodes, np.roll(nodes, -1), nodes % 3))
        cls.pairs = np.column_stack((nodes, np.roll(nodes, -2)))
        cls.validation = np.column_stack((nodes, np.roll(nodes, -3), nodes % 3))
        cls.views = [rng.standard_normal((len(nodes) + 2, 8)) for _ in range(2)]
        cls.model = DEALDDI(*cls.views, cls.train).fit(
            epochs=2, metric_steps=2, validation=cls.validation, patience=1
        )

    def test_predictions(self):
        self.assertIn(self.model.selected_epoch, (1, 2))
        scores = self.model.score_pairs(self.pairs)
        self.assertEqual(scores.shape, (len(self.pairs), self.model.n_classes))
        self.assertTrue(np.isfinite(scores).all())
        np.testing.assert_array_equal(scores.argmax(1), self.model.predict(self.pairs))

    def test_no_query_labels_or_reversed_overlap(self):
        for invalid in (self.validation, self.train[:, :2], self.train[:, 1::-1]):
            with self.assertRaises(ValueError):
                self.model.score_pairs(invalid)
        fresh = DEALDDI(*self.views, self.train)
        with self.assertRaises(ValueError):
            fresh.fit(epochs=1, validation=self.train, metric_steps=1)

    def test_two_unseen_drugs_are_rejected(self):
        unseen = np.flatnonzero(~self.model.seen)
        with self.assertRaises(ValueError):
            self.model.predict(unseen.reshape(1, 2))

    def test_each_direction_uses_only_neighbors_of_the_anchor(self):
        rows = self.model.references(self.pairs)
        for pair, directions in zip(self.pairs, rows):
            for side, refs in enumerate(directions):
                self.assertEqual(len(refs), 2)
                self.assertGreaterEqual(refs[0].cosine, refs[1].cosine)
                for ref in refs:
                    self.assertNotEqual(ref.drug, pair[1 - side])
                    self.assertEqual(self.model.metric.edge[pair[side], ref.drug].item(), ref.event)

    def test_structural_ties(self):
        labels = np.arange(5) % 2
        scores = np.zeros(len(labels))
        scores[:2] = 1
        self.assertEqual(_choose_event(scores, labels, np.bincount(labels)), 0)
        self.assertEqual(_choose_event(scores, 1 - labels, np.bincount(1 - labels)), 1)


if __name__ == "__main__":
    unittest.main()
