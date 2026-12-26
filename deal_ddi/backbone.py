"""Relational classification head adapted from MHAFR-DDI."""

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import RGCNConv


def training_graph(triples):
    """Message passing is bidirectional. The classifier still uses ordered pairs."""
    endpoints = triples[:, :2]
    edges = torch.stack((endpoints, endpoints.flip(1)), dim=1)
    return edges.reshape(-1, 2).T.contiguous(), triples[:, 2].repeat_interleave(2)


class PairHead(nn.Module):
    """Map frozen molecular features and labeled training edges to event logits."""

    def __init__(self, n_classes, feature_dim=256):
        super().__init__()
        self.rgcn1 = RGCNConv(feature_dim, 64, num_relations=n_classes)
        self.rgcn2 = RGCNConv(64, 32, num_relations=n_classes)
        self.weights = nn.Parameter(torch.tensor([0.5, 0.5]))
        self.mlp = nn.Sequential(
            nn.Linear(2 * (feature_dim + 64 + 32), 256),
            nn.ELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Dropout(0.1),
            nn.Linear(128, n_classes),
        )

    def encode_nodes(self, features, edges, relations):
        h = F.dropout(F.relu(self.rgcn1(features, edges, relations)), 0.5, self.training)
        h2 = self.rgcn2(h, edges, relations)
        return torch.cat((self.weights[0] * h, self.weights[1] * h2, features), dim=1)

    def predict_pairs(self, nodes, pairs):
        ordered = torch.cat((nodes[pairs[:, 0]], nodes[pairs[:, 1]]), dim=1)
        return self.mlp(ordered)

    def forward(self, features, edges, relations, pairs):
        return self.predict_pairs(self.encode_nodes(features, edges, relations), pairs)
