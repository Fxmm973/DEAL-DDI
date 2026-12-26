"""Bond-aware GIN and graph Transformer for the downstream 2D view."""

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import global_mean_pool
from torch_geometric.utils import add_self_loops, degree, to_dense_batch

from .attention import Transformer, masked_mean


class BondGIN(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, 128))
        self.edge_embedding1 = nn.Embedding(5, 128)
        self.edge_embedding2 = nn.Embedding(6, 128)
        self.edge_embedding3 = nn.Embedding(3, 128)

    def forward(self, x, edge_index, attributes):
        edges, _ = add_self_loops(edge_index, num_nodes=len(x))
        loops = attributes.new_zeros((len(x), 3))
        loops[:, 0] = 4
        kind, stereo, direction = torch.cat((attributes, loops), 0).T
        bonds = (
            self.edge_embedding1(kind)
            + self.edge_embedding2(stereo)
            + self.edge_embedding3(direction)
        )
        messages = x[edges[0]] + bonds
        aggregated = torch.zeros_like(x).index_add_(0, edges[1], messages)
        return self.mlp(aggregated)


class AtomEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.x_embedding1 = nn.Embedding(120, 128)
        self.x_embedding2 = nn.Embedding(6, 128)
        self.gnns = nn.ModuleList(BondGIN() for _ in range(3))
        self.batch_norms = nn.ModuleList(nn.BatchNorm1d(128) for _ in self.gnns)

    def forward(self, batch):
        start = self.x_embedding1(batch.x[:, 0]) + self.x_embedding2(batch.x[:, 1])
        x = start
        for i, (conv, norm) in enumerate(zip(self.gnns, self.batch_norms)):
            x = norm(conv(x, batch.edge_index, batch.edge_attr))
            if i < len(self.gnns) - 1:
                x = F.relu(x)
            x = F.dropout(x, 0.1, training=self.training)
        return global_mean_pool(x, batch.batch), x + start


class GraphReadout(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Transformer(layers=4, heads=4, hidden=256, graph=True)

    def forward(self, atoms, batch):
        # Pool all atoms in the GIN branch. Only the attention view is capped.
        def dense(values):
            return to_dense_batch(
                values, batch.batch, max_num_nodes=50, batch_size=batch.num_graphs
            )

        nodes, active = dense(atoms)
        degrees = [dense(degree(side, num_nodes=len(atoms)).long())[0]
                   for side in batch.edge_index]
        structure = (*degrees, batch.distance)
        layers = self.encoder(nodes, active, structure)
        return masked_mean(layers[-1], active)
