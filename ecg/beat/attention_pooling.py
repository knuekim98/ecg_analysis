"""Masked gated MIL pooling; ECG record labels supervise the final output only."""
import torch
from torch import nn


class GatedBeatPooling(nn.Module):
    def __init__(self, heads):
        super().__init__()
        self.value = nn.Linear(128, 64)
        self.gate = nn.Linear(128, 64)
        self.score = nn.Linear(64, heads, bias=False)
        # Start as mean pooling, with the same encoder/classifier initialization.
        nn.init.zeros_(self.score.weight)

    def forward(self, encoded, mask):
        scores = self.score(self.value(encoded).tanh() * self.gate(encoded).sigmoid())
        present = mask.any(dim=1)
        weights = scores.new_zeros(scores.shape)
        if present.any():
            valid_scores = scores[present].masked_fill(~mask[present, :, None], -torch.inf)
            weights[present] = valid_scores.softmax(dim=1)
        return torch.einsum("bnh,bnd->bhd", weights, encoded), weights
