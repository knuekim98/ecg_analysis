"""Fixed probe scaler/head with an optionally trainable final encoder block."""
import hashlib
import numpy as np
import torch
from torch import nn


class AdaptedProbe(nn.Module):
    def __init__(self,encoder,head,last_block=False):
        super().__init__();self.encoder=encoder;encoder.requires_grad_(False).eval()
        self.last_block=last_block
        if last_block:
            getattr(encoder,f'block{encoder.depth-1}').requires_grad_(True)
            encoder.norm.requires_grad_(True)
        self.register_buffer('mean',torch.tensor(head['mean'],dtype=torch.float32))
        self.register_buffer('scale',torch.tensor(head['scale'],dtype=torch.float32))
        self.head=nn.Linear(len(head['mean']),len(head['intercept']))
        with torch.no_grad():
            self.head.weight.copy_(torch.as_tensor(head['coef']));self.head.bias.copy_(torch.as_tensor(head['intercept']))

    def logits(self,features):return self.head((features-self.mean)/self.scale)
    def forward(self,signal):return self.logits(self.encoder(signal))

    def train(self,mode=True):
        super().train(mode);self.encoder.eval();return self

    def adapted_state(self):
        # The pinned base encoder is shared; never duplicate 85M frozen parameters.
        state=dict(head={k:v.detach().cpu().clone() for k,v in self.head.state_dict().items()},
                   mean=self.mean.detach().cpu().clone(),scale=self.scale.detach().cpu().clone(),
                   last_block=self.last_block)
        if self.last_block:
            state['block']={k:v.detach().cpu().clone() for k,v in getattr(self.encoder,f'block{self.encoder.depth-1}').state_dict().items()}
            state['norm']={k:v.detach().cpu().clone() for k,v in self.encoder.norm.state_dict().items()}
        return state

    def restore(self,state):
        if state['last_block']!=self.last_block:raise ValueError('Wrong adaptation arm')
        self.head.load_state_dict(state['head'],strict=True)
        with torch.no_grad():self.mean.copy_(state['mean']);self.scale.copy_(state['scale'])
        if self.last_block:
            getattr(self.encoder,f'block{self.encoder.depth-1}').load_state_dict(state['block'],strict=True)
            self.encoder.norm.load_state_dict(state['norm'],strict=True)


def frozen_hash(encoder):
    digest=hashlib.sha256()
    for key,value in encoder.named_parameters():
        if not value.requires_grad:
            digest.update(key.encode());digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def head_probabilities(features,state):
    from scipy.special import expit
    x=(np.asarray(features,dtype=np.float64)-state['mean'].numpy())/state['scale'].numpy()
    return expit(x@state['head']['weight'].numpy().T+state['head']['bias'].numpy())
