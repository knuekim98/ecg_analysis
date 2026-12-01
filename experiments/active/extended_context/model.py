"""Original 0.8 s anchor and matched 1.2 s padded/real context inputs."""
import torch
from torch import nn

from ecg.beat.consistency import ConsistencyModel

MODEL_NAMES = ('beat-context-padded', 'beat-context-anchor', 'beat-context-real')
KEYS = ('control', 'anchor', 'real')
WEIGHTS = dict.fromkeys(MODEL_NAMES, 1.)
PARAMETERS = dict(zip(MODEL_NAMES, (297381, 215461, 297381)))
PROTOCOL = 'extended_context_internal8_v1'
PROJECTION_PREFIX = 'local.encoder.features.10.'


def context_settings(name):
    mode = dict(zip(MODEL_NAMES, ('padded', 'anchor', 'real')))[name]
    return dict(protocol=PROTOCOL, mode=mode, validation_fold=8, train_folds=list(range(1,8)),
        input_samples=80 if mode=='anchor' else 120, before=50, after=70,
        central_slice=[20,100], token_selection='original_complete_80',
        crop_policy='clip_centres_to_original_80_bounds', edge_policy='zero_with_observed_mask',
        projection_init='copy_central_20_bins_zero_outer_10_bins',
        primary='real minus control', selection='minimum_unweighted_val_bce')


class ContextModel(ConsistencyModel):
    def __init__(self, name=MODEL_NAMES[0]):
        self.config = context_settings(name)
        super().__init__('beat-two-view-js')
        self.name = name
        if self.config['mode']!='anchor':
            original = self.local.encoder.features[10]
            with torch.random.fork_rng(devices=[]):
                projection = nn.Linear(64*30, 128)
                with torch.no_grad():
                    projection.weight.zero_()
                    projection.weight.view(128,64,30)[:,:,5:25].copy_(original.weight.view(128,64,20))
                    projection.bias.copy_(original.bias)
                self.local.encoder.features[10] = projection

    def forward(self, batch):
        beats = batch['beats'].masked_fill(~batch['sample_mask'][:,:,None,:], 0)
        if self.config['mode']=='anchor':
            beats = beats[...,20:100]
        elif self.config['mode']=='padded':
            beats = beats.clone()
            beats[...,:20] = 0
            beats[...,100:] = 0
        return super().forward({**batch, 'beats':beats})
