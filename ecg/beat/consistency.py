"""Same class-attention architecture, two supervised crops, optional Bernoulli JS."""
import math

import torch
from torch.nn import functional as F

from ecg.beat.models import ApproachAModel

WEIGHTS = {"beat-two-view-control": 0.0, "beat-two-view-js": 1.0}
MODEL_NAMES = tuple(WEIGHTS)


class ConsistencyModel(ApproachAModel):
    def __init__(self, name):
        if name not in MODEL_NAMES:
            raise ValueError(f"Unknown consistency model: {name}")
        super().__init__("beat-class-attention-jitter")
        self.name = name


def bernoulli_js(first, second):
    """Mean JS over records and independent binary labels; both views get gradients."""
    log_p = torch.stack((F.logsigmoid(first), F.logsigmoid(-first)), dim=-1)
    log_q = torch.stack((F.logsigmoid(second), F.logsigmoid(-second)), dim=-1)
    log_mean = torch.logaddexp(log_p, log_q) - math.log(2)
    terms = log_p.exp() * (log_p - log_mean) + log_q.exp() * (log_q - log_mean)
    return (0.5 * terms.sum(dim=-1)).clamp_min(0).mean()


def paired_loss(model, batch, criterion, weight, ranking_weight=None, components=None):
    # Identical sequential forwards / two BatchNorm updates in BOTH arms, even when weight=0.
    first = model(batch)
    second_batch = {**batch, "beats": batch["beats2"]}
    if 'sample_mask2' in batch:
        second_batch['sample_mask'] = batch['sample_mask2']
    second = model(second_batch)
    extra_weights=(batch['supervised_weights'],) if 'supervised_weights' in batch else ()
    if hasattr(criterion, 'paired_supervised'):
        bce = criterion.paired_supervised(first, second, batch['labels'])
    else:
        bce = (criterion(first, batch["labels"],*extra_weights) + criterion(second, batch["labels"],*extra_weights)) / 2
    if components is not None and getattr(criterion,'loss_kind',None) in ('asl','confidence','mixup'):
        components['plain_bce']=(F.binary_cross_entropy_with_logits(first.detach(),batch['labels'])
                                +F.binary_cross_entropy_with_logits(second.detach(),batch['labels']))/2
    js = bernoulli_js(first, second)
    loss = bce + weight * js
    if ranking_weight is not None:
        from experiments.active.ranking_loss.loss import pairwise_logistic
        rank = (pairwise_logistic(first, batch['labels']) + pairwise_logistic(second, batch['labels'])) / 2
        loss = loss + ranking_weight * rank
        if components is not None:
            components['rank'] = rank.detach()
    return loss, bce, js
