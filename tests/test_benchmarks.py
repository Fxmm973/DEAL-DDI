"""Exercise the input pipeline on temporary, synthetic records only."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from deal_ddi.benchmarks import load_split
from deal_ddi.standard import aligned_features, run, training_options


class InputTests(unittest.TestCase):
    def setUp(self):
        sandbox = tempfile.TemporaryDirectory()
        self.addCleanup(sandbox.cleanup)
        self.root = Path(sandbox.name)
        self.data = self.root / "Deng" / "split_0"
        self.data.mkdir(parents=True)
        self.ids = list("abcdefgh")
        molecules = "".join(f"{name},CC\n" for name in self.ids)
        (self.data.parent / "drugs.csv").write_text("drug_id,smiles\n" + molecules)
        train = "".join(f"{name},{self.ids[(i + 1) % 8]},{i % 2}\n"
                        for i, name in enumerate(self.ids))
        self.write_records("train", train)
        self.write_records("validation", "a,c,0\nc,e,1\n")
        self.write_records("test", "a,e,0\nb,f,1\n")
        self.archive = self.root / "features.npz"
        self.x = np.random.default_rng(7).normal(size=(8, 4))
        np.savez(self.archive, drug_ids=np.array(self.ids[::-1]),
                 sequence=self.x[::-1], bond_graph=-self.x[::-1])

    def write_records(self, part, body):
        (self.data / f"{part}.csv").write_text("d1,d2,type\n" + body)

    def test_check_feature_identifiers(self):
        values = aligned_features(self.archive, self.ids)
        np.testing.assert_array_equal(values["sequence"], self.x)
        with self.assertRaises(ValueError):
            aligned_features(self.archive, self.ids[1:])

    def test_reject_cross_partition_pairs_in_reverse_order(self):
        self.write_records("test", "b,a,1\n")
        with self.assertRaises(ValueError):
            load_split("Deng", directory=self.root)

    def test_standard_input_path(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        split = load_split("Deng", directory=self.root)
        np.testing.assert_array_equal(split.queries, [[0, 4], [1, 5]])
        self.assertLess(training_options("Ryu")["min_epochs"], training_options("Ryu")["epochs"])
        args = SimpleNamespace(directory=self.root, dataset="Deng", split=0, seed=0,
                               features=self.archive, bpe_codes=None, vocabulary=None, device="cpu")
        with patch("deal_ddi.standard.training_options", return_value=dict(epochs=1, metric_steps=2)):
            result = run(args)
        self.assertEqual(result.shape, (2,))


if __name__ == "__main__":
    unittest.main()
