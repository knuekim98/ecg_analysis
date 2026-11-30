"""Same JS model: online and EMA checkpoints from one optimization trajectory."""
from functools import partial
from torch.optim.swa_utils import AveragedModel
from ecg.beat.consistency import ConsistencyModel

MODEL_NAMES = ('beat-avg-online', 'beat-avg-ema')
WEIGHTS = dict.fromkeys(MODEL_NAMES, 1.)
DECAY = .99
DECAYS = {'beat-avg-ema': .99, 'beat-avg-ema-09': .9, 'beat-avg-ema-0999': .999}
DECAY_MODEL_NAMES = (MODEL_NAMES[0], *DECAYS)


class AverageModel(ConsistencyModel):
    def __init__(self, name):
        if name not in DECAY_MODEL_NAMES:
            raise ValueError(name)
        super().__init__('beat-two-view-js')
        self.name = name


def average_value(average, current, count, decay=DECAY):
    # BN counters are discrete; only weights and floating activation statistics are averaged.
    return decay * average + (1 - decay) * current if current.is_floating_point() else current


def make_average(model, decay=DECAY):
    if decay not in DECAYS.values():
        raise ValueError('Use a pre-specified decay: 0.9, 0.99 or 0.999')
    return AveragedModel(model, avg_fn=partial(average_value, decay=decay), use_buffers=True).requires_grad_(False)


def averaging_settings(name, fold, decay_study=False):
    if (name not in (DECAY_MODEL_NAMES if decay_study else MODEL_NAMES)
            or fold not in (8,9) or (decay_study and fold!=8)):
        raise ValueError('Decay comparison uses fold 8; fixed 0.99 confirmation uses fold 9')
    protocol='same_trajectory_ema_internal8_v1' if fold==8 else 'same_trajectory_ema_confirmation9_v1'
    result=dict(protocol='same_trajectory_ema_decay_internal8_v1' if decay_study else protocol,
                role='online' if name==MODEL_NAMES[0] else 'ema',
                decay=DECAYS.get(name,DECAY), first_update='copy_after_first_optimizer_step', update_every_steps=1,
                floating_buffers='ema', integer_buffers='copy_latest', bn_recalibration=False,
                validation_fold=fold, train_folds=list(range(1,fold)),
                selection='own_minimum_original_window_validation_BCE',
                stopping='online_BCE_patience_5_shared_budget', training_trajectories=1)
    if decay_study:
        result['comparison_decays']=sorted(DECAYS.values())
    return result
