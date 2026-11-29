"""Lead-preserving beat encoders with explicit, approximate spatial priors."""
import math

import torch
from torch import nn
from torch.nn import functional as F

STAGE2_NAMES = ("beat-plane-native-jitter", "beat-plane-cabrera-jitter",
                "beat-lead-attention-jitter", "beat-lead-geometry-jitter")
TIME_NAMES = ("beat-time-lead-attention-jitter", "beat-time-lead-geometry-jitter")
SPATIAL_NAMES = STAGE2_NAMES + TIME_NAMES
CABRERA_ORDER = (4, 0, 3, 1, 5, 2)  # AVL, I, -AVR, II, AVF, III.


def geometry_relations():
    """Nominal frontal directions, chest ordinal distance, and plane identity.

    Index 3 denotes -AVR. Chest leads have no invented angular coordinates.
    These are soft relational features, not patient-specific lead fields.
    """
    prior = torch.zeros(3, 12, 12)
    angles = torch.tensor([0., 60., 120., 30., -30., 90.]) * math.pi / 180
    prior[0, :6, :6] = (angles[:, None] - angles[None, :]).cos()
    positions = torch.arange(6)
    prior[1, 6:, 6:] = (-(positions[:, None] - positions[None, :]).abs().float()).exp()
    prior[2, :6, :6] = 1
    prior[2, 6:, 6:] = 1
    return prior


class PlaneLeadMix(nn.Module):
    def __init__(self, cabrera):
        super().__init__()
        order = torch.tensor(CABRERA_ORDER if cabrera else tuple(range(6)))
        self.register_buffer("order", order)
        self.register_buffer("inverse", order.argsort())
        self.frontal = nn.Conv1d(32, 32, 3, padding=1)
        self.chest = nn.Conv1d(32, 32, 3, padding=1)
        for layer in (self.frontal, self.chest):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, tokens):
        frontal = tokens[:, :6].index_select(1, self.order).transpose(1, 2)
        frontal = frontal + F.gelu(self.frontal(frontal))
        frontal = frontal.transpose(1, 2).index_select(1, self.inverse)
        chest = tokens[:, 6:].transpose(1, 2)
        chest = (chest + F.gelu(self.chest(chest))).transpose(1, 2)
        # Restore canonical IDs before readout; only the message neighbourhood changes.
        return torch.cat([frontal, chest], dim=1)


class LeadAttentionMix(nn.Module):
    def __init__(self, geometric):
        super().__init__()
        self.qkv = nn.Linear(32, 96)
        self.projection = nn.Linear(32, 32)
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)
        self.geometric = geometric
        if geometric:
            self.register_buffer("relations", geometry_relations())
            self.strength = nn.Parameter(torch.zeros(4, 3))

    def forward(self, tokens):
        n = len(tokens)
        q, k, v = self.qkv(tokens).reshape(n, 12, 3, 4, 8).permute(2, 0, 3, 1, 4).unbind(0)
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(8)
        if self.geometric:
            # Signed bounded strengths can learn proximity or contrast, or ignore the prior.
            scores = scores + torch.einsum("hf,fij->hij", self.strength.tanh(), self.relations)[None]
        attended = torch.matmul(scores.softmax(dim=-1), v).transpose(1, 2).reshape(n, 12, 32)
        return tokens + self.projection(attended)


class SpatialBeatEncoder(nn.Module):
    def __init__(self, name):
        super().__init__()
        if name not in SPATIAL_NAMES:
            raise ValueError(f"Unknown spatial model: {name}")
        self.time_preserving = name in TIME_NAMES
        # Shared feature statistics across all leads; no input lead-wise normalization.
        self.temporal = nn.Sequential(
            nn.Conv1d(1, 8, 7, padding=3), nn.BatchNorm1d(8), nn.GELU(),
            nn.Conv1d(8, 16, 5, stride=2, padding=2), nn.BatchNorm1d(16), nn.GELU(),
            nn.Conv1d(16, 16, 5, stride=2, padding=2), nn.BatchNorm1d(16), nn.GELU(),
            nn.Flatten(), nn.Linear(16 * 20, 32), nn.GELU(),
        )
        self.lead_embedding = nn.Parameter(torch.zeros(12, 32))
        self.fusion = nn.Sequential(nn.Flatten(), nn.Linear(12 * 32, 128), nn.GELU())
        self.register_buffer("sign", torch.tensor([1, 1, 1, -1, 1, 1, 1, 1, 1, 1, 1, 1], dtype=torch.float32))
        # Construct mixers last: all variants share initial temporal/readout weights.
        self.mixer = (PlaneLeadMix(name == "beat-plane-cabrera-jitter") if "plane-" in name else
                      LeadAttentionMix("geometry" in name))

    def forward(self, beats, mask):
        output = beats.new_zeros((*mask.shape, 128))
        if mask.any():
            valid = beats[mask] * self.sign[None, :, None]
            waveforms = valid.reshape(-1, 1, 80)
            if self.time_preserving:
                # Attend across leads at each pair of adjacent temporal feature positions.
                features = self.temporal[:9](waveforms).reshape(-1, 12, 16, 10, 2)
                patches = features.permute(0, 3, 1, 2, 4).reshape(-1, 12, 32)
                mixed = self.mixer(patches + self.lead_embedding[None])
                features = mixed.reshape(-1, 10, 12, 16, 2).permute(0, 2, 3, 1, 4)
                tokens = self.temporal[9:](features.reshape(-1, 16, 20)).reshape(-1, 12, 32)
            else:
                tokens = self.temporal(waveforms).reshape(-1, 12, 32)
                tokens = self.mixer(tokens + self.lead_embedding[None])
            output[mask] = self.fusion(tokens)
        return output
