"""Lead-input controls and lead-preserving spatial beat encoders."""
import torch
from torch import nn

from approach_a.models import ApproachAModel
from .geometry import SPATIAL_NAMES, SpatialBeatEncoder
from .contrast import CONTRAST_NAMES, ContrastBeatEncoder

LEAD_INPUT_NAMES = ("beat-8lead-jitter", "beat-reconstructed-jitter", "beat-lead-gated-jitter")
MODEL_NAMES = LEAD_INPUT_NAMES + SPATIAL_NAMES + CONTRAST_NAMES
INDEPENDENT_INDICES = (0, 1, 6, 7, 8, 9, 10, 11)  # I, II, V1-V6 in the validated raw cache.
INDEPENDENT_LEADS = ("I", "II", "V1", "V2", "V3", "V4", "V5", "V6")
# Output order: I, II, III, AVR, AVL, AVF, V1-V6.
RECONSTRUCTION = (
    (1, 0, 0, 0, 0, 0, 0, 0), (0, 1, 0, 0, 0, 0, 0, 0),
    (-1, 1, 0, 0, 0, 0, 0, 0), (-.5, -.5, 0, 0, 0, 0, 0, 0),
    (1, -.5, 0, 0, 0, 0, 0, 0), (-.5, 1, 0, 0, 0, 0, 0, 0),
    (0, 0, 1, 0, 0, 0, 0, 0), (0, 0, 0, 1, 0, 0, 0, 0),
    (0, 0, 0, 0, 1, 0, 0, 0), (0, 0, 0, 0, 0, 1, 0, 0),
    (0, 0, 0, 0, 0, 0, 1, 0), (0, 0, 0, 0, 0, 0, 0, 1),
)


class LeadAdapter(nn.Module):
    def __init__(self, name):
        super().__init__()
        if name not in LEAD_INPUT_NAMES:
            raise ValueError(f"Unknown lead model: {name}")
        self.name = name
        self.register_buffer("matrix", torch.tensor(RECONSTRUCTION, dtype=torch.float32))
        if name == "beat-lead-gated-jitter":
            self.gate = nn.Sequential(nn.Linear(16, 16), nn.GELU(), nn.Linear(16, 8))
            # Initial gains are exactly one; start with the fixed reconstruction.
            nn.init.zeros_(self.gate[-1].weight)
            nn.init.zeros_(self.gate[-1].bias)

    def forward(self, beats):
        independent = beats[..., INDEPENDENT_INDICES, :]
        if self.name == "beat-8lead-jitter":
            return independent
        if self.name == "beat-lead-gated-jitter":
            rms = independent.square().mean(dim=-1).add(1e-8).sqrt()
            peak = independent.abs().amax(dim=-1)
            gain = 2 * self.gate(torch.cat([rms, peak], dim=-1)).sigmoid()
            independent = independent * gain[..., None]
        return torch.matmul(self.matrix, independent)


class LeadBeatModel(nn.Module):
    def __init__(self, name, num_classes=5):
        super().__init__()
        if name not in MODEL_NAMES:
            raise ValueError(f"Unknown lead model: {name}")
        self.backbone = ApproachAModel("beat-class-attention-jitter", num_classes)
        if name in CONTRAST_NAMES:
            self.backbone.local.encoder = ContrastBeatEncoder(self.backbone.local.encoder, name)
            self.leads = nn.Identity()
            return
        if name in SPATIAL_NAMES:
            self.backbone.local.encoder = SpatialBeatEncoder(name)
            self.leads = nn.Identity()
            return
        self.leads = LeadAdapter(name)
        if name == "beat-8lead-jitter":
            original = self.backbone.local.encoder.features[0]
            folded = nn.Conv1d(8, 32, 7, padding=3)
            # R before Conv12 is equivalent to Conv8 with W8[o,i,t] = sum_c W12[o,c,t] R[c,i].
            with torch.no_grad():
                folded.weight.copy_(torch.einsum("ock,ci->oik", original.weight, self.leads.matrix))
                folded.bias.copy_(original.bias)
            self.backbone.local.encoder.features[0] = folded

    def forward(self, batch):
        return self.backbone({**batch, "beats": self.leads(batch["beats"])})
