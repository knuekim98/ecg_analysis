"""Three readouts crossed with online/EMA selection from three shared trajectories."""
from experiments.active.nonlinear_readout.model import ReadoutModel, MODEL_NAMES as HEAD_NAMES, PARAMETERS as HEAD_PARAMETERS, readout_settings
from experiments.active.weight_averaging.model import make_average

MODEL_NAMES = tuple(f'beat-combo-{head}-{role}' for head in ('linear','affine','gelu') for role in ('online','ema'))
KEYS = ('control','ema','affine','affine_ema','gelu','gelu_ema')
HEAD_BY_NAME = {name:HEAD_NAMES[i//2] for i,name in enumerate(MODEL_NAMES)}
PARAMETERS = {name:HEAD_PARAMETERS[HEAD_BY_NAME[name]] for name in MODEL_NAMES}
WEIGHTS = dict.fromkeys(MODEL_NAMES,1.)
DECAYS = {name:.99 for name in MODEL_NAMES[1::2]}
PROTOCOL = 'residual_ema_factorial_internal8_v1'
CONTRASTS = [('ema','control'),('affine','control'),('gelu','control'),
             ('affine_ema','ema'),('gelu_ema','ema'),('affine_ema','affine'),
             ('gelu_ema','gelu'),('gelu_ema','affine_ema')]
ROBUST_CONTRASTS = [('ema','control'),('affine_ema','ema'),('gelu_ema','ema'),('gelu_ema','affine_ema')]
INTERACTIONS = {f'{head} EMA interaction':{head+'_ema':1.,head:-1.,'ema':-1.,'control':1.}
                for head in ('affine','gelu')}


def group(name):
    i=MODEL_NAMES.index(name)
    return MODEL_NAMES[i//2*2:i//2*2+2]


def head_settings(name):return readout_settings(HEAD_BY_NAME[name])


def averaging_settings(name,fold,decay_study=False):
    if name not in MODEL_NAMES or fold!=8 or decay_study:
        raise ValueError('Factorial uses fixed .99 on internal fold 8')
    return dict(protocol=PROTOCOL,role='ema' if name in DECAYS else 'online',decay=.99,
        readout=HEAD_BY_NAME[name],validation_fold=8,train_folds=list(range(1,8)),
        first_update='copy_after_first_optimizer_step',update_every_steps=1,
        floating_buffers='ema',integer_buffers='copy_latest',bn_recalibration=False,
        selection='own_minimum_original_window_validation_BCE',
        stopping='online_BCE_patience_5_shared_budget',training_trajectories=1)


class CombinedModel(ReadoutModel):
    def __init__(self,name=MODEL_NAMES[0]):
        super().__init__(HEAD_BY_NAME[name])
        self.name=name
