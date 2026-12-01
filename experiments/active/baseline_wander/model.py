"""Unchanged beat class-attention model; only training inputs differ."""
from ecg.beat.consistency import ConsistencyModel
from experiments.active.encoder_depth.model import configure_precision, PRECISION

MODEL_NAMES = ('beat-wander-control', 'beat-wander-sine')
KEYS = ('control', 'sine')
WEIGHTS = dict.fromkeys(MODEL_NAMES, 1.)
PROTOCOL = 'record_slow_baseline_internal8_v1'


def wander_settings(name):
    if name not in MODEL_NAMES:
        raise ValueError(name)
    return dict(protocol=PROTOCOL, validation_fold=8, train_folds=list(range(1, 8)),
        peak_mv=0. if name == MODEL_NAMES[0] else .02,
        frequency_hz=[.1, .5], frequency_scope='one_uniform_draw_per_record',
        phases='independent_I_II_V1_to_V6_uniform_0_2pi', derived_limb_offsets=True,
        placement='raw_100hz_10s_before_cropping_and_RMS', views='same_perturbed_record',
        matched_rng=True, validation_noise=0., selection='minimum_unweighted_val_bce',
        precision=PRECISION.copy())


class WanderModel(ConsistencyModel):
    def __init__(self, name):
        wander_settings(name)
        super().__init__('beat-two-view-js')
        self.name = name
