"""Identical JS classifiers and auxiliary MLP; real features versus a zero vector."""
import torch
from torch import nn
from ecg.beat.consistency import ConsistencyModel

MODEL_NAMES = ('beat-quant-zero', 'beat-quant-real')
WEIGHTS = dict.fromkeys(MODEL_NAMES, 1.)
PARAMETERS = 215722


class QuantModel(ConsistencyModel):
    def __init__(self, name):
        if name not in MODEL_NAMES:
            raise ValueError(name)
        super().__init__('beat-two-view-js')
        self.name = name
        self.quant_head = nn.Sequential(nn.Linear(10,16), nn.GELU(), nn.Linear(16,5))
        nn.init.zeros_(self.quant_head[-1].weight)
        nn.init.zeros_(self.quant_head[-1].bias)

    def forward(self, batch):
        values = batch['quantitative']
        if self.name == MODEL_NAMES[0]:
            values = torch.zeros_like(values)
        return super().forward(batch) + self.quant_head(values)
