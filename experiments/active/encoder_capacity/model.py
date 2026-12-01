"""Parameter-budget control on the original 100 Hz temporal grid."""
import torch
from torch import nn
from ecg.beat.consistency import ConsistencyModel
from experiments.active.encoder_depth.model import configure_precision, PRECISION

MODEL_NAMES = ('beat-width-control', 'beat-width-matched')
KEYS = ('control', 'matched')
WEIGHTS = dict.fromkeys(MODEL_NAMES, 1.)
PARAMETERS = dict(zip(MODEL_NAMES, (215461, 235485)))
PREFIXES = tuple('local.encoder.features.'+str(i)+'.' for i in (0, 1, 3, 4, 6))
PROTOCOL = 'same_grid_capacity_internal8_v1'


def capacity_settings(name):
    arm = KEYS[MODEL_NAMES.index(name)]
    return dict(protocol=PROTOCOL, validation_fold=8, arm=arm, input_fs=100,
        channels=[32,64,64] if arm=='control' else [48,88,64],
        kernels=[7,5,5], strides=[1,2,2], window_seconds=.8,
        precision=PRECISION.copy())


class CapacityModel(ConsistencyModel):
    def __init__(self, name=MODEL_NAMES[0]):
        config = capacity_settings(name)
        super().__init__('beat-two-view-js')
        self.name = name
        if config['arm']=='matched':
            with torch.random.fork_rng(devices=[]):
                features = self.local.encoder.features
                features[0] = nn.Conv1d(12,48,7,padding=3)
                features[1] = nn.BatchNorm1d(48)
                features[3] = nn.Conv1d(48,88,5,stride=2,padding=2)
                features[4] = nn.BatchNorm1d(88)
                features[6] = nn.Conv1d(88,64,5,stride=2,padding=2)
