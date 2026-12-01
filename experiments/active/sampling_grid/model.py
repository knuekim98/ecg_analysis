"""Same source information; physical-grid/kernel changes are reported together."""
import torch
from torch import nn
from ecg.beat.consistency import ConsistencyModel
from experiments.active.encoder_depth.model import configure_precision,PRECISION

MODEL_NAMES=('beat-grid-control','beat-grid-interpolated')
KEYS=('control','interpolated')
WEIGHTS=dict.fromkeys(MODEL_NAMES,1.)
PARAMETERS=dict(zip(MODEL_NAMES,(215461,235685)))
PREFIXES=('local.encoder.features.0.','local.encoder.features.3.')
PROTOCOL='same_source_sampling_grid_internal8_v1'


def grid_settings(name):
    arm=KEYS[MODEL_NAMES.index(name)]
    return dict(protocol=PROTOCOL,validation_fold=8,arm=arm,source_fs=100,
                input_fs=100 if arm=='control' else 250,window_seconds=.8,
                kernels=[7,5,5] if arm=='control' else [17,13,5],
                strides=[1,2,2] if arm=='control' else [1,5,2],
                interpolation='none' if arm=='control' else 'polyphase_5_2_kaiser5_line',
                precision=PRECISION.copy())


class GridModel(ConsistencyModel):
    def __init__(self,name=MODEL_NAMES[0]):
        config=grid_settings(name);super().__init__('beat-two-view-js');self.name=name
        if config['input_fs']==250:
            with torch.random.fork_rng(devices=[]):
                self.local.encoder.features[0]=nn.Conv1d(12,32,17,padding=8)
                self.local.encoder.features[3]=nn.Conv1d(32,64,13,stride=5,padding=6)
