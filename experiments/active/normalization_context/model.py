"""Separate record-balanced BN and deterministic baseline correction candidates."""
import numpy as np
import torch
from torch import nn
from scipy.signal import detrend
from ecg.beat.consistency import ConsistencyModel
from experiments.active.signal_noise.data import RecordNoise
from experiments.active.baseline_wander.data import BaselineWander

MODELS = ('native', 'uniform', 'record', 'detrend')
PROTOCOL = 'normalization_context_internal8_v1'


class WeightedBatchNorm(nn.BatchNorm1d):
    """Weighted population moments; train-only running stats with effective-N correction."""
    weights = None

    def forward(self, x):
        if not self.training:
            return super().forward(x)
        if self.weights is None or len(self.weights) != len(x):
            raise ValueError('Each valid beat requires a normalization weight')
        weights = self.weights / self.weights.sum()
        mean = (x.mean(-1) * weights[:, None]).sum(0)
        centered = x - mean[None, :, None]
        variance = (centered.square().mean(-1) * weights[:, None]).sum(0)
        # Equal beat weights reduce to the same N*T/(N*T-1) correction as native BN.
        correction = 1. - weights.square().sum() / x.shape[-1]
        with torch.no_grad():
            self.num_batches_tracked.add_(1)
            self.running_mean.lerp_(mean.detach(), self.momentum)
            self.running_var.lerp_(variance.detach() / correction, self.momentum)
        return centered * torch.rsqrt(variance[None, :, None]+self.eps) * self.weight[None, :, None] + self.bias[None, :, None]


class NormalizationModel(ConsistencyModel):
    def __init__(self, name):
        if name not in MODELS:
            raise ValueError(name)
        super().__init__('beat-two-view-js')
        self.name = name
        if name in ('uniform', 'record'):
            for index in (1, 4, 7):
                original = self.local.encoder.features[index]
                module = WeightedBatchNorm(original.num_features, eps=original.eps, momentum=original.momentum)
                module.load_state_dict(original.state_dict())
                self.local.encoder.features[index] = module

    def forward(self, batch):
        if self.name in ('uniform', 'record'):
            mask = batch['beat_mask']
            per_record = mask.sum(1).clamp_min(1).to(batch['beats'].dtype)
            weights = (1./per_record[:, None]).expand_as(mask)[mask]
            if self.name == 'uniform':
                weights = torch.ones_like(weights)
            for index in (1, 4, 7):
                self.local.encoder.features[index].weights = weights
        return super().forward(batch)


class InputTransform:
    def __init__(self, name, stress=None):
        self.correct = name == 'detrend'
        if stress not in (None, 'gaussian_0.02mv', 'wander_0.05mv'):
            raise ValueError(stress)
        self.stress = None if stress is None else (RecordNoise(.02, 2026) if stress.startswith('gaussian') else BaselineWander(.05, 2026))

    def __call__(self, raw, ecg_id):
        if self.stress is not None:
            raw = self.stress(raw, ecg_id)
        if self.correct:
            # A record-local linear operator; no learned cutoff or per-record amplitude scaling.
            raw = detrend(raw, axis=-1, type='linear', overwrite_data=False)
        return np.asarray(raw, dtype=np.float32)
