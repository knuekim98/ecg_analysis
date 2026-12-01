"""Fixed JS architecture; asymmetric focusing changes only the supervised loss."""
import torch
from torch import nn
from torch.nn import functional as F
from ecg.beat.consistency import ConsistencyModel

MODEL_NAMES=('beat-asl-control','beat-asl-asymmetric')
KEYS=('control','asymmetric')
WEIGHTS=dict.fromkeys(MODEL_NAMES,1.)
PROTOCOL='asymmetric_loss_internal8_ieee_v1'
PRECISION=dict(dtype='float32',amp=False,cudnn_allow_tf32=False,matmul_allow_tf32=False)


def configure_precision():
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False


def loss_settings(name):
    if name not in MODEL_NAMES:raise ValueError('Unknown asymmetric-loss model')
    return dict(protocol=PROTOCOL,validation_fold=8,train_folds=list(range(1,8)),
        loss='bce' if name==MODEL_NAMES[0] else 'asymmetric',gamma_negative=4.,gamma_positive=1.,
        negative_probability_clip=.05,focal_weight_gradient=True,reduction='mean_records_and_labels',
        selection='minimum_unweighted_val_bce',precision=PRECISION.copy())


class AsymmetricModel(ConsistencyModel):
    def __init__(self,name=MODEL_NAMES[0]):
        loss_settings(name);super().__init__('beat-two-view-js');self.name=name


class AsymmetricLoss(nn.Module):
    loss_kind='asl'

    def __init__(self,gamma_negative=4.,gamma_positive=1.,clip=.05):
        super().__init__()
        if gamma_negative<0 or gamma_positive<0 or not 0<=clip<1:
            raise ValueError('Invalid asymmetric-loss settings')
        self.gamma_negative,self.gamma_positive,self.clip=gamma_negative,gamma_positive,clip

    def forward(self,logits,labels):
        if logits.shape!=labels.shape or logits.ndim!=2:
            raise ValueError('Expected matching record/label matrices')
        positive=logits.sigmoid()
        negative=(torch.sigmoid(-logits)+self.clip).clamp(max=1.)
        log_negative=negative.log() if self.clip else F.logsigmoid(-logits)
        log_likelihood=labels*F.logsigmoid(logits)+(1-labels)*log_negative
        confidence=labels*positive+(1-labels)*negative
        gamma=labels*self.gamma_positive+(1-labels)*self.gamma_negative
        return -((1-confidence).pow(gamma)*log_likelihood).mean()
