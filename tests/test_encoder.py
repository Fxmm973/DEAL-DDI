"""Check the encoder interface with randomly initialized layers and abstract graphs."""

import unittest
from types import SimpleNamespace

import torch
from torch_geometric.data import Batch, Data

from deal_ddi import MolecularEncoder


def chain(size):
    source = torch.arange(size - 1)
    edges = torch.stack((source, source + 1))
    edges = torch.cat((edges, edges.flip(0)), 1)
    positions = torch.arange(size)
    distance = torch.zeros(1, 50, 50, dtype=torch.long)
    distance[0, :size, :size] = (positions[:, None] - positions[None, :]).abs()
    return Data(
        x=torch.zeros(size, 2, dtype=torch.long),
        edge_index=edges,
        edge_attr=torch.zeros(edges.shape[1], 3, dtype=torch.long),
        distance=distance,
        tokens=torch.zeros(1, 50, dtype=torch.long),
        active=torch.arange(50)[None] < size,
    )


class EncoderTests(unittest.TestCase):
    def test_reserved_embedding_row(self):
        from unittest.mock import patch

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        encoder = MolecularEncoder(vocab_size=8)
        tokenizer = SimpleNamespace(tokens=range(7))
        with patch("deal_ddi.molecular.encoder.molecule_graph", return_value=chain(3)):
            seq, bond = encoder.encode(["input"], tokenizer)
        self.assertEqual(seq.shape, bond.shape)
        tokenizer.tokens = range(9)
        with self.assertRaises(ValueError):
            encoder.encode(["input"], tokenizer)

    def test_weight_loading_and_batch_order(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        model = MolecularEncoder(vocab_size=8).eval()
        state = {"module." + name: value for name, value in model.state_dict().items()}
        frozen = MolecularEncoder.from_state({"cl_model": state})
        self.assertFalse(any(p.requires_grad for p in frozen.parameters()))
        graphs = [chain(size) for size in (1, 4, 6)]
        with torch.no_grad():
            expected = [model(Batch.from_data_list([g])) for g in graphs]
            outputs = frozen(Batch.from_data_list(graphs))
        for view, parts in zip(outputs, zip(*expected)):
            self.assertEqual(view.shape, (len(graphs), 128))
            torch.testing.assert_close(view, torch.cat(parts), atol=3e-6, rtol=2e-5)


if __name__ == "__main__":
    unittest.main()
