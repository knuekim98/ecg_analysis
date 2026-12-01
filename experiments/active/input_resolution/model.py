"""Same 250-Hz encoder in both arms; only waveform bandwidth differs."""
import torch
from torch import nn
from ecg.beat.consistency import ConsistencyModel

MODEL_NAMES=('beat-resolution-low','beat-resolution-high')
KEYS=('control','high')
WEIGHTS=dict.fromkeys(MODEL_NAMES,1.)
PARAMETERS=dict.fromkeys(MODEL_NAMES,235685)
PROTOCOL='bandwidth250_internal8_ieee_v1'
PRECISION=dict(dtype='float32',amp=False,cudnn_allow_tf32=False,matmul_allow_tf32=False)


def configure_precision():
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False


def resolution_settings(name):
    if name not in MODEL_NAMES:raise ValueError('Unknown resolution model')
    return dict(protocol=PROTOCOL,arm='low' if name==MODEL_NAMES[0] else 'high',input_fs=250,
        window_samples=200,window_seconds=.8,kernels=[17,13,5],strides=[1,5,2],
        validation_fold=8,train_folds=list(range(1,8)),normalization='shared_original100_train_rms',
        centre='round(original_100hz_centre*2.5)',crop_offset_unit_hz=100,
        selection='minimum_unweighted_val_bce',precision=PRECISION.copy())


class ResolutionModel(ConsistencyModel):
    def __init__(self,name=MODEL_NAMES[0]):
        resolution_settings(name)
        super().__init__('beat-two-view-js')
        self.name=name
        self.local.encoder.features[0]=nn.Conv1d(12,32,17,padding=8)
        self.local.encoder.features[3]=nn.Conv1d(32,64,13,stride=5,padding=6)
        self.local.encoder.features[6]=nn.Conv1d(64,64,5,stride=2,padding=2)
