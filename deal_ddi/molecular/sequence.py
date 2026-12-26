"""Token convolution, position encoding and two-depth sequence readout."""

import math

import torch
from torch import nn

from .attention import LayerNorm, Transformer, masked_mean


class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.word_embeddings = nn.Embedding(vocab_size, 128)
        self.ssm = nn.Sequential(
            nn.Conv1d(128, 128, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(128, 128, kernel_size=1),
        )
        self.gate = nn.Linear(128, 128)
        self.LayerNorm = LayerNorm(128)
        self.dropout = nn.Dropout(0.1)

    def forward(self, ids):
        words = self.word_embeddings(ids)
        x = self.ssm(words.transpose(1, 2)).transpose(1, 2)
        gated = torch.sigmoid(self.gate(x)) * x
        return self.dropout(self.LayerNorm(gated))


class Positions(nn.Module):
    def __init__(self):
        super().__init__()
        position = torch.arange(50, dtype=torch.float32)[:, None]
        freq = torch.exp(torch.arange(0, 128, 2).float() * (-math.log(10000.0) / 128))
        phase = position * freq
        self.register_buffer("pe", torch.stack((phase.sin(), phase.cos()), -1).reshape(1, 50, 128))
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        return self.dropout(self.pe[:, :x.shape[1]])


class SequenceEncoder(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.emb = TokenEmbedding(vocab_size)
        self.encoder = Transformer(layers=8, heads=8, hidden=512)
        self.encoder.position_embeddings = Positions()

    def forward(self, tokens, active):
        x = self.emb(tokens)
        x = x + self.encoder.position_embeddings(x)
        layers = self.encoder(x, active)
        return masked_mean(layers[3], active), masked_mean(layers[7], active)
