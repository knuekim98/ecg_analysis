"""One small additive input augmentation; unchanged class-attention classifier."""
from ecg.beat.consistency import ConsistencyModel
from experiments.active.encoder_depth.model import configure_precision,PRECISION

MODEL_NAMES=('beat-noise-control','beat-noise-gaussian')
KEYS=('control','gaussian')
WEIGHTS=dict.fromkeys(MODEL_NAMES,1.)
PROTOCOL='record_shared_gaussian_internal8_v1'


def noise_settings(name):
    if name not in MODEL_NAMES:raise ValueError(name)
    return dict(protocol=PROTOCOL,validation_fold=8,train_folds=list(range(1,8)),
        std_mv=0. if name==MODEL_NAMES[0] else .02,distribution='iid_gaussian_lead_sample',
        placement='raw_10s_before_cropping_and_RMS',views='same_noisy_record',
        matched_rng=True,validation_noise=0.,selection='minimum_unweighted_val_bce',precision=PRECISION.copy())


class NoiseModel(ConsistencyModel):
    def __init__(self,name):
        noise_settings(name);super().__init__('beat-two-view-js');self.name=name
