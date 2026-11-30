"""Coarse within-beat readout versus flattened readout, both with two-view JS."""
import torch
from torch import nn
from torch.nn import functional as F

from approach_a.models import ApproachAModel

MODEL_NAMES = ("beat-readout-control", "beat-readout-coarse")
WEIGHTS = dict.fromkeys(MODEL_NAMES, 1.0)
PARAMETERS = dict(zip(MODEL_NAMES, (215461, 133541)))
READOUT_CONFIGS = {
    MODEL_NAMES[0]: dict(method="flatten", positions=20, projection_input=1280),
    MODEL_NAMES[1]: dict(method="bin_mean_max", bins=5, kernel=4, stride=4, projection_input=640),
}
PROJECTION_PREFIX = "local.encoder.features.10."


class CoarseReadout(nn.Module):
    def forward(self, features):
        # Five ordered bins of four feature positions, not anatomical wave segments.
        mean = F.avg_pool1d(features, kernel_size=4, stride=4)
        peak = F.max_pool1d(features, kernel_size=4, stride=4)
        return torch.cat((mean, peak), dim=1).flatten(1)


class ReadoutModel(ApproachAModel):
    def __init__(self, name):
        if name not in MODEL_NAMES:
            raise ValueError(f"Unknown readout model: {name}")
        super().__init__("beat-class-attention-jitter")
        self.name = name
        if name == MODEL_NAMES[1]:
            self.local.encoder.features[9] = CoarseReadout()
            # Keep shared initialization and subsequent RNG identical to the control.
            with torch.random.fork_rng(devices=[]):
                self.local.encoder.features[10] = nn.Linear(640, 128)
