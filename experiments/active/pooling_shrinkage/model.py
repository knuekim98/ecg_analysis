"""A fixed uniform floor on learned beat weights, with the original parameter count."""
import torch
from ecg.beat.consistency import ConsistencyModel
from experiments.active.encoder_depth.model import configure_precision, PRECISION

MODEL_NAMES = ('beat-pool-control', 'beat-pool-half')
KEYS = ('control', 'half')
WEIGHTS = dict.fromkeys(MODEL_NAMES, 1.)
PROTOCOL = 'fixed_attention_shrinkage_internal8_v1'


def pooling_settings(name):
    return dict(protocol=PROTOCOL, validation_fold=8,
                attention_fraction=dict(zip(MODEL_NAMES, (1., .5)))[name],
                uniform='valid_beats_only', trainable_gate=False,
                precision=PRECISION.copy(), selection='minimum_unweighted_val_bce')


class PoolingModel(ConsistencyModel):
    def __init__(self, name):
        config = pooling_settings(name)
        super().__init__('beat-two-view-js')
        self.name, self.fraction = name, config['attention_fraction']

    def pooled_features(self, encoded, mask):
        attended, weights = self.attention(encoded, mask)
        if self.fraction == 1.:
            return attended, weights
        uniform = mask.to(encoded.dtype) / mask.sum(1, keepdim=True).clamp_min(1)
        mean = (encoded * uniform[..., None]).sum(1)
        return (.5 * attended + .5 * mean[:, None, :],
                .5 * weights + .5 * uniform[..., None])

    def forward(self, batch):
        mask = batch['beat_mask']
        encoded = self.local.encoder(batch['beats'], mask)
        pooled, _ = self.pooled_features(encoded, mask)
        pooled = torch.where(mask.any(1)[:, None, None], pooled, self.missing[None, None, :])
        return (pooled * self.head.weight[None]).sum(-1) + self.head.bias
