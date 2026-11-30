"""Matched temporal-receptive-field experiment; original 5-class attention head."""
import torch
from torch import nn

from approach_a.models import ApproachAModel

MODEL_NAMES = ("beat-scale-control-jitter", "beat-scale-multi-jitter")


class MultiScaleConv(nn.Module):
    """Split existing output filters across dilations without adding parameters."""
    def __init__(self, original, dilations=(1, 2, 4)):
        super().__init__()
        self.branches = nn.ModuleList()
        start = 0
        # Construction must not change the subsequent data-loader RNG stream.
        with torch.random.fork_rng(devices=[]):
            for width, dilation in zip((22, 21, 21), dilations):
                conv = nn.Conv1d(64, width, 5, stride=2, padding=2*dilation, dilation=dilation)
                with torch.no_grad():
                    conv.weight.copy_(original.weight[start:start+width])
                    conv.bias.copy_(original.bias[start:start+width])
                self.branches.append(conv)
                start += width

    def forward(self, signal):
        return torch.cat([branch(signal) for branch in self.branches], dim=1)


class TemporalScaleModel(ApproachAModel):
    def __init__(self, name):
        if name not in MODEL_NAMES:
            raise ValueError(f"Unknown temporal-scale model: {name}")
        super().__init__("beat-class-attention-jitter")
        self.name = name
        if name == MODEL_NAMES[1]:
            self.local.encoder.features[6] = MultiScaleConv(self.local.encoder.features[6])
