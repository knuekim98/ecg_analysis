"""Batch-local, class-balanced logistic ranking surrogate; no pair sampling."""
from torch.nn import functional as F


def pairwise_logistic(logits, labels):
    if logits.ndim != 2 or logits.shape != labels.shape:
        raise ValueError('Expected matching [records, classes] logits and binary labels')
    scores, targets = logits.T, labels.T
    pairs = (targets[:, :, None] == 1) & (targets[:, None, :] == 0)
    penalties = F.softplus(scores[:, None, :] - scores[:, :, None])
    # A class without both labels contributes zero; the class divisor stays fixed.
    return ((penalties * pairs).sum(dim=(1, 2)) / pairs.sum(dim=(1, 2)).clamp_min(1)).mean()
