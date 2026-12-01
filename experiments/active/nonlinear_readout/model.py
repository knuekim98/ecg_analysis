"""Same initialized logits; isolate post-pooling nonlinear readout from parameterization."""
import torch
from torch import nn

from ecg.beat.consistency import ConsistencyModel

MODEL_NAMES = ('beat-head-control', 'beat-head-affine', 'beat-head-gelu')
KEYS = ('control', 'affine', 'gelu')
WEIGHTS = dict.fromkeys(MODEL_NAMES, 1.)
PARAMETERS = dict(zip(MODEL_NAMES, (215461, 236266, 236266)))
PROTOCOL = 'nonlinear_readout_internal8_v1'


def readout_settings(name):
    activation = dict(zip(MODEL_NAMES, ('none', 'identity', 'gelu')))[name]
    return dict(protocol=PROTOCOL, validation_fold=8, train_folds=list(range(1, 8)),
                residual_activation=activation, hidden_width=0 if activation=='none' else 32,
                class_specific=True, final_init='zeros', dropout=0., selection='minimum_unweighted_val_bce')


class ReadoutModel(ConsistencyModel):
    def __init__(self, name=MODEL_NAMES[0]):
        config = readout_settings(name)
        super().__init__('beat-two-view-js')
        self.name = name
        self.residual = None
        if config['hidden_width']:
            # Additional initialization must not change the training RNG stream.
            with torch.random.fork_rng(devices=[]):
                activation = nn.Identity if config['residual_activation']=='identity' else nn.GELU
                self.residual = nn.ModuleList([
                    nn.Sequential(nn.Linear(128, 32), activation(), nn.Linear(32, 1)) for _ in range(5)])
                for branch in self.residual:
                    nn.init.zeros_(branch[-1].weight)
                    nn.init.zeros_(branch[-1].bias)

    def forward(self, batch):
        if self.residual is None:
            return super().forward(batch)
        mask = batch['beat_mask']
        encoded = self.local.encoder(batch['beats'], mask)
        pooled, _ = self.attention(encoded, mask)
        pooled = torch.where(mask.any(dim=1)[:, None, None], pooled, self.missing[None, None, :])
        logits = (pooled * self.head.weight[None, :, :]).sum(dim=-1) + self.head.bias
        return logits + torch.cat([branch(pooled[:, k]) for k, branch in enumerate(self.residual)], dim=1)
