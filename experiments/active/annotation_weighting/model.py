import torch
from torch.nn import functional as F
from ecg.beat.consistency import ConsistencyModel
from experiments.active.encoder_depth.model import configure_precision,PRECISION

MODEL_NAMES=('beat-confidence-control','beat-confidence-classmean','beat-confidence-individual')
KEYS=('control','classmean','confidence')
MODES=dict(zip(MODEL_NAMES,KEYS))
WEIGHTS=dict.fromkeys(MODEL_NAMES,1.)
PROTOCOL='bounded_annotation_weights_internal8_v1'


class ConfidenceModel(ConsistencyModel):
    def __init__(self,name):
        if name not in MODEL_NAMES:raise ValueError(name)
        super().__init__('beat-two-view-js');self.name=name


class ConfidenceBCE(torch.nn.Module):
    loss_kind='confidence'
    def forward(self,logits,labels,weights):
        return F.binary_cross_entropy_with_logits(logits,labels,weight=weights)
