"""Two affine scores per superclass: mean parameterization control versus maxout."""
import torch
from torch import nn
from ecg.beat.consistency import ConsistencyModel
from experiments.active.encoder_depth.model import configure_precision, PRECISION

MODEL_NAMES = ('beat-expert-control', 'beat-expert-mean', 'beat-expert-max')
KEYS = ('control', 'mean', 'max')
WEIGHTS = dict.fromkeys(MODEL_NAMES, 1.)
PARAMETERS = dict(zip(MODEL_NAMES, (215461, 216106, 216106)))
PROTOCOL = 'two_affine_experts_internal8_v1'
CONTRASTS = [('max', 'mean'), ('max', 'control'), ('mean', 'control')]


def expert_settings(name):
    mode = dict(zip(MODEL_NAMES, KEYS))[name]
    return dict(protocol=PROTOCOL, validation_fold=8, mode=mode,
                experts=1 if mode == 'control' else 2, perturbation_l2=.05,
                direction_seed=2026, temperature=None, precision=PRECISION.copy(),
                selection='minimum_unweighted_val_bce')


class ExpertModel(ConsistencyModel):
    def __init__(self, name):
        config = expert_settings(name)
        super().__init__('beat-two-view-js')
        self.name, self.mode = name, config['mode']
        if self.mode != 'control':
            # A private RNG preserves the shared encoder and subsequent crop stream.
            generator = torch.Generator().manual_seed(config['direction_seed'])
            direction = torch.randn(self.head.weight.shape, generator=generator)
            direction = .05 * direction / direction.norm(dim=-1, keepdim=True)
            weight, bias = self.head.weight.detach(), self.head.bias.detach()
            self.head = nn.Module()
            self.head.weight = nn.Parameter(torch.stack((weight + direction, weight - direction), 1))
            self.head.bias = nn.Parameter(bias[:, None].repeat(1, 2))

    def expert_scores(self, batch):
        mask = batch['beat_mask']
        encoded = self.local.encoder(batch['beats'], mask)
        pooled, _ = self.attention(encoded, mask)
        pooled = torch.where(mask.any(1)[:, None, None], pooled, self.missing[None, None, :])
        return (pooled[:, :, None, :] * self.head.weight[None]).sum(-1) + self.head.bias

    def forward(self, batch):
        if self.mode == 'control':
            return super().forward(batch)
        scores = self.expert_scores(batch)
        return scores.mean(-1) if self.mode == 'mean' else scores.max(-1).values
