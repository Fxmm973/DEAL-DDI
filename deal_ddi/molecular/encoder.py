"""Frozen feature extraction from caller-supplied molecular encoder weights."""

from collections.abc import Mapping

import torch
from torch import nn
from torch_geometric.data import Batch

from .bond import AtomEncoder, GraphReadout
from .featurization import molecule_graph
from .sequence import SequenceEncoder


class MolecularEncoder(nn.Module):
    """The two downstream views of MHAFR-DDI, before projection heads."""

    def __init__(self, vocab_size):
        super().__init__()
        self.model_1d = SequenceEncoder(vocab_size)
        self.model_2d = AtomEncoder()
        self.model_T_2d = GraphReadout()

    @classmethod
    def from_state(cls, checkpoint, *, device="cpu"):
        """Accept a state dict or a checkpoint containing a cl_model state dict."""
        if not isinstance(checkpoint, Mapping):
            raise TypeError("Supply a mapping of pretrained parameters.")
        state = checkpoint.get("cl_model", checkpoint)
        if not isinstance(state, Mapping):
            raise TypeError("Expected an encoder state dict.")
        weights = {k.removeprefix("module."): v for k, v in state.items()}
        token_key = "model_1d.emb.word_embeddings.weight"
        if token_key not in weights:
            raise ValueError("Missing pretrained token embeddings.")
        model = cls(weights[token_key].shape[0])
        # Discard pretraining-only heads, 3D parameters and unrelated modules.
        keys = model.state_dict().keys()
        selected = {key: weights[key] for key in keys if key in weights}
        model.load_state_dict(selected, strict=True)
        return model.to(device).requires_grad_(False).eval()

    def forward(self, batch):
        seq_low, seq_high = self.model_1d(batch.tokens, batch.active)
        bond_low, nodes = self.model_2d(batch)
        bond_high = self.model_T_2d(nodes, batch)
        return (seq_low + seq_high) * 0.5, (bond_low + bond_high) * 0.5

    @torch.no_grad()
    def encode(self, smiles, tokenizer, *, batch_size=32):
        """Return two CPU tensors whose row indices follow the input order."""
        if isinstance(smiles, str) or not len(smiles) or batch_size < 1:
            raise ValueError("Supply a sequence of molecules and a positive batch size.")
        # Some pretrained encoders reserve one additional embedding row.
        size = len(tokenizer.tokens)
        if self.model_1d.emb.word_embeddings.num_embeddings not in (size, size + 1):
            raise ValueError("Token vocabulary and pretrained embedding size differ.")
        self.eval()
        device = next(self.parameters()).device
        sequences, graphs = [], []
        for start in range(0, len(smiles), batch_size):
            items = [molecule_graph(s, tokenizer) for s in smiles[start:start + batch_size]]
            batch = Batch.from_data_list(items).to(device)
            seq, bond = self(batch)
            if not torch.isfinite(seq).all() or not torch.isfinite(bond).all():
                raise FloatingPointError("Non-finite molecular descriptors.")
            sequences.append(seq.cpu())
            graphs.append(bond.cpu())
        return torch.cat(sequences), torch.cat(graphs)
