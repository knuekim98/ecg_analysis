"""Fixed post-pooling interpolation; linear heads permit exact logit-space computation."""
import numpy as np
import torch
from torch.nn import functional as F
from ecg.beat.consistency import ConsistencyModel
from experiments.active.encoder_depth.model import configure_precision, PRECISION

MODEL_NAMES=('beat-mix-control','beat-mix-interpolate')
KEYS=('control','mixup')
WEIGHTS=dict.fromkeys(MODEL_NAMES,1.)
PROTOCOL='post_pooling_mixup_internal8_v1'


def mixup_settings(name, seed=42):
    if name not in MODEL_NAMES:raise ValueError(name)
    return dict(protocol=PROTOCOL,validation_fold=8,alpha=.4,
                mixed_fraction=0. if name==MODEL_NAMES[0] else .5,
                draw_seed=seed+8101,lambda_policy='max_lambda_one_minus_lambda',
                permutation='within_batch_shared_across_views',location='post_pooling_before_affine_head',
                selection='minimum_unweighted_val_bce',precision=PRECISION.copy())


class MixupModel(ConsistencyModel):
    def __init__(self,name):
        mixup_settings(name);super().__init__('beat-two-view-js');self.name=name


class InterpolationBCE(torch.nn.Module):
    loss_kind='mixup'

    def __init__(self,name,seed=42):
        super().__init__();self.settings=mixup_settings(name,seed)
        self.rng=np.random.default_rng(self.settings['draw_seed'])

    def paired_supervised(self,first,second,labels):
        lam=float(self.rng.beta(self.settings['alpha'],self.settings['alpha']))
        lam=max(lam,1.-lam)
        order=torch.as_tensor(self.rng.permutation(len(labels)),device=labels.device,dtype=torch.long)
        target=lam*labels+(1.-lam)*labels[order]
        original=(F.binary_cross_entropy_with_logits(first,labels)+F.binary_cross_entropy_with_logits(second,labels))/2
        if self.settings['mixed_fraction']==0.:return original
        # Each class has an affine head: W(lam*h_i+(1-lam)*h_j)+b equals this expression.
        mixed=(F.binary_cross_entropy_with_logits(lam*first+(1.-lam)*first[order],target)
               +F.binary_cross_entropy_with_logits(lam*second+(1.-lam)*second[order],target))/2
        fraction=self.settings['mixed_fraction']
        return (1.-fraction)*original+fraction*mixed
