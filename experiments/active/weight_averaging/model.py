"""Same JS model: online and EMA checkpoints from one optimization trajectory."""
from torch.optim.swa_utils import AveragedModel
from ecg.beat.consistency import ConsistencyModel

MODEL_NAMES = ('beat-avg-online', 'beat-avg-ema')
WEIGHTS = dict.fromkeys(MODEL_NAMES, 1.)
DECAY = .99


class AverageModel(ConsistencyModel):
    def __init__(self, name):
        if name not in MODEL_NAMES:
            raise ValueError(name)
        super().__init__('beat-two-view-js')
        self.name = name


def average_value(average, current, count):
    # BN counters are discrete; only weights and floating activation statistics are averaged.
    return DECAY * average + (1 - DECAY) * current if current.is_floating_point() else current


def make_average(model):
    return AveragedModel(model, avg_fn=average_value, use_buffers=True).requires_grad_(False)


def averaging_settings(name, fold):
    if name not in MODEL_NAMES or fold != 8:
        raise ValueError('This study is restricted to the paired internal fold-8 comparison')
    return dict(protocol='same_trajectory_ema_internal8_v1', role='online' if name==MODEL_NAMES[0] else 'ema',
                decay=DECAY, first_update='copy_after_first_optimizer_step', update_every_steps=1,
                floating_buffers='ema', integer_buffers='copy_latest', bn_recalibration=False,
                validation_fold=fold, train_folds=list(range(1,fold)),
                selection='own_minimum_original_window_validation_BCE',
                stopping='online_BCE_patience_5_shared_budget', training_trajectories=1)
