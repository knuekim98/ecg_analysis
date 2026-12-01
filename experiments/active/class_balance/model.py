"""Fixed JS architecture with train-only, bounded label-combination BCE weights."""
import hashlib
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ecg.beat.consistency import ConsistencyModel

MODEL_NAMES = ('beat-balance-control', 'beat-balance-bounded')
WEIGHTS = dict.fromkeys(MODEL_NAMES, 1.)
PROTOCOL = 'combination_balance_internal8_v1'


class BalanceModel(ConsistencyModel):
    def __init__(self, name):
        if name not in MODEL_NAMES:
            raise ValueError(name)
        super().__init__('beat-two-view-js')
        self.name = name


def settings_from_counts(counts, records_sha256, name):
    counts = np.asarray(counts)
    if (name not in MODEL_NAMES or counts.shape != (32,) or not np.isfinite(counts).all()
            or (counts < 0).any() or (counts != counts.astype(int)).any() or counts.sum() == 0):
        raise ValueError('Expected 32 nonnegative integer training combination counts')
    if len(records_sha256) != 64 or any(c not in '0123456789abcdef' for c in records_sha256):
        raise ValueError('Invalid training-record hash')
    counts = counts.astype(int)
    eligible = counts >= 30
    weights = np.ones(32, dtype=np.float64)
    c = None
    if name == MODEL_NAMES[1] and eligible.any():
        low, high = 0., 2 * np.sqrt(counts.max())
        # Solve AFTER clipping: both the bounds and the global record mean remain valid.
        for _ in range(80):
            c = (low + high) / 2
            weights[eligible] = np.clip(c / np.sqrt(counts[eligible]), .5, 2.)
            if math.fsum(float(n)*float(w) for n,w in zip(counts,weights)) < counts.sum():
                low = c
            else:
                high = c
        c = float(c)
    return dict(protocol=PROTOCOL, validation_fold=8, train_folds=list(range(1,8)),
        mode='uniform' if name == MODEL_NAMES[0] else 'bounded_combination',
        minimum_count=30, lower=.5, upper=2., normalizer=c,
        counts=counts.tolist(), weights=weights.tolist(), train_records_sha256=records_sha256,
        reduction='mean_records_of_weight_times_mean_labels_BCE', js_weighting='uniform',
        selection='minimum_unweighted_original_window_validation_BCE')


def fit_settings(labels, ecg_ids, name):
    y = np.asarray(labels)
    ids = np.asarray(ecg_ids, dtype='<i8')
    if (y.ndim != 2 or y.shape != (len(ids),5) or len(np.unique(ids)) != len(ids)
            or not np.isin(y, (0,1)).all()):
        raise ValueError('Expected unique train IDs and binary five-class labels')
    codes = y.astype(np.int64) @ (1 << np.arange(5))
    sha = hashlib.sha256(ids.tobytes() + y.astype(np.uint8).tobytes()).hexdigest()
    return settings_from_counts(np.bincount(codes, minlength=32), sha, name)


class CombinationBCE(nn.Module):
    def __init__(self, settings):
        super().__init__()
        self.register_buffer('weights', torch.tensor(settings['weights'], dtype=torch.float32))
        self.register_buffer('bits', torch.tensor([1,2,4,8,16], dtype=torch.long))

    def forward(self, logits, labels):
        codes = (labels.long() * self.bits).sum(dim=1)
        per_record = F.binary_cross_entropy_with_logits(logits, labels, reduction='none').mean(dim=1)
        # Divide by record count, not batch weight sum; JS retains its original scale.
        return (self.weights[codes] * per_record).mean()
