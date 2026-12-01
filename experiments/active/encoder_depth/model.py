"""Equal-parameter channel-only versus temporal residual refinement before flattening."""
import torch
from torch import nn
from ecg.beat.consistency import ConsistencyModel

MODEL_NAMES = ('beat-depth-control', 'beat-depth-pointwise', 'beat-depth-temporal')
KEYS = ('control', 'pointwise', 'temporal')
WEIGHTS = dict.fromkeys(MODEL_NAMES, 1.)
PARAMETERS = dict(zip(MODEL_NAMES, (215461, 240037, 240037)))
PROTOCOL = 'encoder_depth_ieee_internal8_v1'
RESIDUAL_PREFIX = 'local.encoder.features.8.1.'
PRECISION = dict(dtype='float32', amp=False, cudnn_allow_tf32=False, matmul_allow_tf32=False)


def configure_precision():
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def depth_settings(name):
    arm = KEYS[MODEL_NAMES.index(name)]
    return dict(protocol=PROTOCOL, validation_fold=8, train_folds=list(range(1, 8)),
                arm=arm, placement='after_final_GELU_before_flatten',
                hidden_width=dict(control=0, pointwise=192, temporal=64)[arm],
                kernel_size=dict(control=0, pointwise=1, temporal=3)[arm],
                final_init='zeros', bias=False, new_batchnorm=False,
                selection='minimum_unweighted_val_bce', precision=PRECISION.copy())


class ResidualRefinement(nn.Module):
    def __init__(self, width, kernel):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv1d(64, width, kernel, padding=kernel//2, bias=False),
                                    nn.GELU(), nn.Conv1d(width, 64, kernel, padding=kernel//2, bias=False))
        nn.init.zeros_(self.layers[-1].weight)

    def forward(self, x):
        return x + self.layers(x)


class DepthModel(ConsistencyModel):
    def __init__(self, name=MODEL_NAMES[0]):
        config = depth_settings(name)
        super().__init__('beat-two-view-js')
        self.name = name
        if config['hidden_width']:
            with torch.random.fork_rng(devices=[]):
                residual = ResidualRefinement(config['hidden_width'], config['kernel_size'])
            self.local.encoder.features[8] = nn.Sequential(self.local.encoder.features[8], residual)
