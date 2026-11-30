"""Preserve the joint 12-lead encoder and add a nonlinear signed-contrast path."""
import torch
from torch import nn

from .geometry import CABRERA_ORDER

CONTRAST_NAMES = ("beat-contrast-neighbor-jitter", "beat-contrast-scrambled-jitter")
SCRAMBLED_FRONTAL = (0, 2, 3, 5, 1, 4)
SCRAMBLED_CHEST = (6, 9, 7, 11, 8, 10)


def contrast_matrix(scrambled=False):
    frontal = SCRAMBLED_FRONTAL if scrambled else CABRERA_ORDER
    chest = SCRAMBLED_CHEST if scrambled else tuple(range(6, 12))
    sign = [1, 1, 1, -1, 1, 1, 1, 1, 1, 1, 1, 1]
    matrix = torch.zeros(10, 12)
    for plane, order in enumerate((frontal, chest)):
        for i, (left, right) in enumerate(zip(order[:-1], order[1:])):
            matrix[plane * 5 + i, right] = sign[right]
            matrix[plane * 5 + i, left] = -sign[left]
    return matrix


class ContrastBeatEncoder(nn.Module):
    def __init__(self, raw_encoder, name):
        super().__init__()
        if name not in CONTRAST_NAMES:
            raise ValueError(f"Unknown contrast model: {name}")
        self.raw = raw_encoder
        self.register_buffer("matrix", contrast_matrix(name == CONTRAST_NAMES[1]))
        # Nonlinearity acts on each contrast before edges mix; it cannot fold into Conv12.
        self.features = nn.Sequential(
            nn.Conv1d(1, 8, 7, padding=3), nn.BatchNorm1d(8), nn.GELU(),
            nn.Conv1d(8, 16, 5, stride=2, padding=2), nn.BatchNorm1d(16), nn.GELU(),
            nn.Conv1d(16, 16, 5, stride=2, padding=2), nn.BatchNorm1d(16), nn.GELU(),
            nn.Flatten(), nn.Linear(16 * 20, 32), nn.GELU(),
        )
        self.projection = nn.Linear(10 * 32, 128)
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

    def forward(self, beats, mask):
        raw = self.raw(beats, mask)
        auxiliary = beats.new_zeros((*mask.shape, 128))
        if mask.any():
            edges = torch.matmul(self.matrix, beats[mask])
            encoded = self.features(edges.reshape(-1, 1, 80)).reshape(-1, 10 * 32)
            auxiliary[mask] = self.projection(encoded)
        return raw + auxiliary
