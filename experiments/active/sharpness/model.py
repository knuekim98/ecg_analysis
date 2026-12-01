"""Unchanged classifier; only the optimization neighborhood differs."""
from ecg.beat.consistency import ConsistencyModel
from experiments.active.encoder_depth.model import configure_precision,PRECISION

MODEL_NAMES=('beat-sam-control','beat-sam-rho005')
KEYS=('control','sam')
WEIGHTS=dict.fromkeys(MODEL_NAMES,1.)
PROTOCOL='sam_adamw_internal8_v1'


def sharpness_settings(name):
    if name not in MODEL_NAMES:raise ValueError(name)
    return dict(protocol=PROTOCOL,validation_fold=8,train_folds=list(range(1,8)),
        rho=0. if name==MODEL_NAMES[0] else .05,base_optimizer='AdamW',
        gradient_passes=2,perturbation='global_l2_all_trainable_gradients',
        same_batch_and_views=True,bn_buffers='restore_after_second_pass',
        selection='minimum_unweighted_val_bce',precision=PRECISION.copy())


class SharpnessModel(ConsistencyModel):
    def __init__(self,name):
        self.rho=sharpness_settings(name)['rho']
        super().__init__('beat-two-view-js');self.name=name
