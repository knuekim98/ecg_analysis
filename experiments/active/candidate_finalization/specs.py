"""Fixed standalone candidates for the pre-combination decision, not a search space."""
from pathlib import Path
from experiments.active.encoder_depth.model import PRECISION

PROTOCOL = 'candidate_finalization_internal8_v1'
SEEDS = (42, 43, 44)
ARMS = ('base', 'ema', 'gelu', 'detrend', 'wander_control', 'wander',
        'noise_control', 'noise', 'grid', 'bigru', 'bigru_dropout')
CONTRASTS = (('ema','base'), ('gelu','base'), ('detrend','base'),
             ('wander','wander_control'), ('noise','noise_control'), ('grid','base'),
             ('bigru_dropout','bigru'), ('bigru','base'))
FAMILIES = {'ema':'weight_averaging', 'gelu':'nonlinear_readout',
            'wander_control':'baseline_wander', 'wander':'baseline_wander',
            'noise_control':'signal_noise', 'noise':'signal_noise', 'grid':'sampling_grid'}
NAMES = {'base':'beat-avg-online', 'ema':'beat-avg-ema', 'gelu':'beat-head-gelu',
         'wander_control':'beat-wander-control', 'wander':'beat-wander-sine',
         'noise_control':'beat-noise-control', 'noise':'beat-noise-gaussian', 'grid':'beat-grid-interpolated'}
REFERENCES = {
    'detrend': 'normalization_context/20261201T090607Z/detrend.pt',
    'wander_control': 'baseline_wander/20261201T073902Z/wander_beat-wander-control_qrs-v1_seed42.pt',
    'wander': 'baseline_wander/20261201T073902Z/wander_beat-wander-sine_qrs-v1_seed42.pt',
    'noise_control': 'signal_noise/20261201T044201Z/noise_beat-noise-control_qrs-v1_seed42.pt',
    'noise': 'signal_noise/20261201T044201Z/noise_beat-noise-gaussian_qrs-v1_seed42.pt',
    'grid': 'sampling_grid/20261201T072524Z/grid_beat-grid-interpolated_qrs-v1_seed42.pt',
}
BASE_REFERENCE = 'pooling_shrinkage/20261201T064900Z/seed{seed}/pool_beat-pool-control_qrs-v1_seed{seed}.pt'
GRU_REFERENCE = 'recurrent_replication/20261201T092331Z/seed{seed}/global_bigru_lr0.001_seed{seed}.pt'


def make_model(arm):
    if arm in ('base','ema'):
        from experiments.active.weight_averaging.model import AverageModel
        return AverageModel(NAMES[arm])
    if arm == 'gelu':
        from experiments.active.nonlinear_readout.model import ReadoutModel
        return ReadoutModel(NAMES[arm])
    if arm == 'detrend':
        from experiments.active.normalization_context.model import NormalizationModel
        return NormalizationModel(arm)
    if arm in ('wander_control','wander'):
        from experiments.active.baseline_wander.model import WanderModel
        return WanderModel(NAMES[arm])
    if arm in ('noise_control','noise'):
        from experiments.active.signal_noise.model import NoiseModel
        return NoiseModel(NAMES[arm])
    if arm == 'grid':
        from experiments.active.sampling_grid.model import GridModel
        return GridModel(NAMES[arm])
    if arm in ('bigru','bigru_dropout'):
        from experiments.active.global_architectures.model import make_model as global_model
        return global_model('bigru', .4 if arm == 'bigru_dropout' else .2)
    raise ValueError(arm)


def planned_fits():
    # EMA exports two checkpoints from one trajectory; zero-augmentation controls are essential.
    return [(arm, seed) for seed in SEEDS for arm in ('ema','gelu','bigru_dropout')] + [
        (arm, seed) for seed in SEEDS[1:] for arm in
        ('detrend','wander_control','wander','noise_control','noise','grid')]


def reference_path(root, arm, seed):
    if arm == 'bigru':
        return Path(root) / GRU_REFERENCE.format(seed=seed)
    if seed != 42 or arm not in REFERENCES:
        raise ValueError('Only the explicitly registered reference can be reused')
    return Path(root) / REFERENCES[arm]
