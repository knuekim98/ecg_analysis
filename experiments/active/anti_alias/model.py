"""Matched stride-one convolutions plus fixed identity/binomial decimation."""
import torch
from torch import nn
from torch.nn import functional as F
from ecg.beat.consistency import ConsistencyModel

MODEL_NAMES = ('beat-alias-identity','beat-alias-binomial')
KEYS = ('control','blur')
WEIGHTS = dict.fromkeys(MODEL_NAMES,1.)
PROTOCOL = 'anti_alias_internal8_v1'
PARAMETERS = 215461
FILTER_PREFIXES = ('local.encoder.features.3.filter','local.encoder.features.6.filter')


def alias_settings(name):
    kernel = dict(zip(MODEL_NAMES,([0.,0.,1.,0.,0.],[1/16,4/16,6/16,4/16,1/16])))[name]
    return dict(protocol=PROTOCOL,validation_fold=8,train_folds=list(range(1,8)),
        layers=[3,6],kernel=kernel,padding='reflect',convolution_stride=1,filter_stride=2,
        placement='conv_then_filter_then_original_BN_GELU',selection='minimum_unweighted_val_bce')


class FixedDecimation(nn.Module):
    def __init__(self,conv,kernel):
        super().__init__()
        self.conv=conv
        self.conv.stride=(1,)
        self.register_buffer('filter',torch.tensor(kernel,dtype=conv.weight.dtype)[None,None,:].repeat(conv.out_channels,1,1))

    def forward(self,x):
        y=self.conv(x)
        return F.conv1d(F.pad(y,(2,2),mode='reflect'),self.filter,stride=2,groups=y.shape[1])


class AntiAliasModel(ConsistencyModel):
    def __init__(self,name=MODEL_NAMES[0]):
        config=alias_settings(name)
        super().__init__('beat-two-view-js')
        self.name=name
        for i in config['layers']:
            self.local.encoder.features[i]=FixedDecimation(self.local.encoder.features[i],config['kernel'])

    def load_state_dict(self,state_dict,strict=True):
        for key in FILTER_PREFIXES:
            if not torch.equal(state_dict[key].cpu(),self.state_dict()[key].cpu()):
                raise ValueError('Checkpoint fixed filter differs from declared anti-alias arm')
        return super().load_state_dict(state_dict,strict=strict)
