"""Transformer layers shared by the sequence and bond-graph encoders."""

import copy
import math

import torch
from torch import nn
from torch.nn import functional as F


class LayerNorm(nn.Module):
    """Preserve the normalization and parameter names of the pretrained layers."""

    def __init__(self, width):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(width))
        self.beta = nn.Parameter(torch.zeros(width))

    def forward(self, x):
        centered = x - x.mean(-1, keepdim=True)
        variance = centered.square().mean(-1, keepdim=True)
        return self.gamma * (centered / torch.sqrt(variance + 1e-12)) + self.beta


class MultiHeadAttention(nn.Module):
    def __init__(self, width, heads, graph):
        super().__init__()
        self.heads = heads
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.dropout = nn.Dropout(0.1)
        if graph:
            self.in_degree_encoder = nn.Embedding(50, width, padding_idx=0)
            self.out_degree_encoder = nn.Embedding(50, width, padding_idx=0)
            self.spatial_pos_encoder = nn.Embedding(512, heads)

    def forward(self, x, mask, structure):
        if structure is not None:
            incoming, outgoing, distance = structure
            degree = self.in_degree_encoder(incoming) + self.out_degree_encoder(outgoing)
            x = x + degree

        def project(layer):
            return layer(x).unflatten(-1, (self.heads, -1)).transpose(1, 2)

        q, k, v = map(project, (self.query, self.key, self.value))
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(q.shape[-1])
        if structure is not None:
            scores = scores + self.spatial_pos_encoder(distance).permute(0, 3, 1, 2)
        attention = self.dropout((scores + mask).softmax(dim=-1))
        return (attention @ v).transpose(1, 2).contiguous().view_as(x)


class Residual(nn.Module):
    def __init__(self, inputs, width):
        super().__init__()
        self.dense = nn.Linear(inputs, width)
        self.dropout = nn.Dropout(0.1)
        self.LayerNorm = LayerNorm(width)

    def forward(self, value, skip):
        return self.LayerNorm(self.dropout(self.dense(value)) + skip)


class Attention(nn.Module):
    def __init__(self, width, heads, graph):
        super().__init__()
        self.self = MultiHeadAttention(width, heads, graph)
        self.output = Residual(width, width)

    def forward(self, x, mask, structure):
        return self.output(self.self(x, mask, structure), x)


class TransformerBlock(nn.Module):
    def __init__(self, width, heads, hidden, graph):
        super().__init__()
        self.attention = Attention(width, heads, graph)
        self.intermediate = nn.Module()
        self.intermediate.dense = nn.Linear(width, hidden)
        self.output = Residual(hidden, width)

    def forward(self, x, mask, structure):
        h = self.attention(x, mask, structure)
        return self.output(F.relu(self.intermediate.dense(h)), h)


class Transformer(nn.Module):
    def __init__(self, *, layers, heads, hidden, graph=False):
        super().__init__()
        block = TransformerBlock(128, heads, hidden, graph)
        self.layer = nn.ModuleList(copy.deepcopy(block) for _ in range(layers))

    def forward(self, x, active, structure=None):
        mask = (1.0 - active[:, None, None, :].float()) * -10000.0
        states = []
        for block in self.layer:
            x = block(x, mask, structure)
            states.append(x)
        return states


def masked_mean(x, active):
    weights = active.unsqueeze(-1)
    return (x * weights).sum(1) / weights.sum(1).clamp_min(1)
