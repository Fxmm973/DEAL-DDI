"""Numerical and isolation checks on synthetic interaction graphs."""

import unittest

import numpy as np
import torch
from scipy.sparse import csr_matrix

from deal_ddi import DEALDDI, ES2DML
from deal_ddi.partitions import (
    exclude_shared_pairs, frequency_groups, held_drug_split, pair_key,
    single_label_records, stratified_split,
)
from deal_ddi.redvr import correction, support
from deal_ddi.references import rank_references
from deal_ddi.three_view import ThreeViewVote, reference_graph_rows


class EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        nodes = np.arange(8)
        cls.train = np.column_stack((nodes, np.roll(nodes, -1), nodes % 2))
        rng = np.random.default_rng(11)
        cls.views = [rng.normal(size=(10, 8)).astype("f") for _ in range(3)]

    def test_observed_vs_expected_support(self):
        k = np.zeros((5, 5))
        k[0, 1:] = [0.7, 0.5, 0.2, 0.0]
        k[1:, 0] = k[0, 1:]
        adj = csr_matrix((np.ones(2), ([1, 2], [4, 4])), shape=k.shape)
        result = support(k, adj, np.array([[0, 4], [0, 3]]))
        expected = np.log((0.7 + 0.5 + 0.15) / (2 * k[0].sum() / 4 + 0.15))
        np.testing.assert_allclose(result, [expected, 0])

    def test_reverse_both_roles(self):
        x = torch.tensor(self.views[0])
        query = np.array([[0, 3], [6, 2]])
        a = correction(self.train, query, x, 2)
        b = correction(self.train[:, [1, 0, 2]], query[:, ::-1], x, 2)
        np.testing.assert_allclose(a, b)

    def test_first_max_gradient_on_tied_neighbors(self):
        train = np.array([[0, 1, 0], [0, 2, 1], [0, 3, 1], [1, 3, 1]])
        metric = ES2DML(self.views[1][:5], train, 2)
        vec = torch.tensor([[0.], [1.], [1.], [0.25], [1.]], requires_grad=True)
        score = metric(torch.tensor([[0, 4]]), embedding=vec)[0, 0]
        score.backward()
        sims = vec[1:4, 0].detach().clone().requires_grad_()
        weights = (8 * (sims - sims[0])).exp()
        background = (1 + 3 * metric.prior[0]) / 6
        prob = (weights[0] + 1.5 * background) / (weights.sum() + 1.5)
        expected = (prob.log() + metric.prior[0].log()) / 2
        expected.backward()
        torch.testing.assert_close(score.detach(), expected.detach())
        torch.testing.assert_close(vec.grad[1:4, 0], sims.grad)

    def test_masked_edge_cannot_vote_in_either_direction(self):
        metric = ES2DML(self.views[1], self.train, 2)
        pairs = torch.tensor([[0, 1], [1, 0]])
        edge = metric.edge.clone()
        edge[0, 1] = edge[1, 0] = -1
        torch.testing.assert_close(metric(pairs), metric(pairs, edge=edge))
        no_neighbors = metric.correction(torch.tensor([[8, 9]]))
        torch.testing.assert_close(no_neighbors, torch.zeros_like(no_neighbors))

    def test_rank_ties_use_drug_ids(self):
        metric = ES2DML(np.ones_like(self.views[1]), self.train, 2)
        ids = list(reversed(range(10)))
        left, right = rank_references(metric, torch.tensor([[0, 3]]), drug_ids=ids)[0]
        self.assertEqual([r.drug for r in left], [7, 1])
        self.assertEqual([r.drug for r in right], [4, 2])

    def test_classifier_order_preserves_metric_sampling_order(self):
        model = DEALDDI(*self.views[:2], self.train, seed=3)
        shuffled = self.train[np.random.RandomState(3).permutation(len(self.train))]
        np.testing.assert_array_equal(model.classifier_rows.numpy(), shuffled)
        np.testing.assert_array_equal(model.graph[0][:, ::2].T.numpy(), shuffled[:, :2])
        np.testing.assert_array_equal(model.graph[0][:, 1::2].T.numpy(), shuffled[:, 1::-1])
        np.testing.assert_array_equal(model.triples.numpy(), self.train)

    def test_private_observation_does_not_change_base_history(self):
        model = DEALDDI(*self.views[:2], self.train).fit(epochs=1, metric_steps=2)
        baseline = model.score_pairs([[1, 3]])
        original = model.metric.edge.clone()
        for obs in ([8, 1, 0], [1, 8, 1]):
            result = model.score_after_observation(obs, [[8, 2], [3, 8]])
            self.assertTrue(np.isfinite(result).all())
            torch.testing.assert_close(model.metric.edge, original)
            np.testing.assert_array_equal(model.score_pairs([[1, 3]]), baseline)
        for query in ([[1, 8]], [[8, 9]], [[2, 4]]):
            with self.assertRaises(ValueError):
                model.score_after_observation([8, 1, 0], query)

    def test_three_view_mask_and_graph(self):
        rows = np.vstack((self.train, [[1, 0, 1], [3, 3, 0]]))
        np.testing.assert_array_equal(reference_graph_rows(rows), self.train)
        valid = np.arange(10) % 2 == 0
        metric = ThreeViewVote(*self.views, valid, rows, 2).fit(steps=2)
        query = [[0, 3], [1, 6]]
        original = metric.correction(query)
        self.assertTrue(torch.isfinite(original).all())
        metric.features_2[~metric.mask_2] = 77
        torch.testing.assert_close(original, metric.correction(query))
        with self.assertRaises(ValueError):
            metric.correction([[1, 0]])


class PartitionTests(unittest.TestCase):
    def test_unordered_overlap_keeps_orientation(self):
        sample = [(2, 0, 1), (2, 1, 0), (1, 2, 1)]
        self.assertEqual(single_label_records(sample), [(2, 0, 1)])
        self.assertEqual(exclude_shared_pairs(sample, [(1, 2, 0)]), [(2, 0, 1)])

    def test_stratification_and_held_drugs(self):
        data = [(i, i + 1, i % 3) for i in range(30)]
        parts = stratified_split(data, seed=1)
        self.assertEqual(parts, stratified_split(data[::-1], seed=1))
        self.assertCountEqual(sum(parts, []), data)
        self.assertEqual(len({pair_key(x) for rows in parts for x in rows}), len(data))
        train, test = held_drug_split(data, {2, 3})
        self.assertEqual(test, [data[1], data[3]])
        self.assertFalse({2, 3} & {j for row in train for j in row[:2]})

    def test_event_frequency_boundaries(self):
        rows = [(i, i + 1, c) for c, n in enumerate([15, 16, 50, 51]) for i in range(n)]
        self.assertEqual(frequency_groups(rows), {0: "Rare", 1: "Fewer", 2: "Fewer", 3: "Common"})


if __name__ == "__main__":
    unittest.main()
