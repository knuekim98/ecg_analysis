"""Shared locations for source, checkpoint bundles and generated analysis."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {'a':'reference/beat_models', 'b':'archive/lead_geometry',
          'consistency':'reference/crop_consistency', 'pretrain':'active/masked_pretraining',
          'readout':'archive/coarse_readout', 'scale':'archive/temporal_scale',
          'lr':'archive/lr_schedule', 'template':'active/template_morphology',
          'quant':'active/quantitative_features', 'rank':'active/ranking_loss',
          'ema':'active/weight_averaging', 'balance':'active/class_balance',
          'head':'active/nonlinear_readout', 'context':'active/extended_context',
          'combo':'active/residual_ema', 'alias':'active/anti_alias', 'depth':'active/encoder_depth',
          'hz':'active/input_resolution','asl':'active/asymmetric_loss','ssl':'active/latent_pretraining','noise':'active/signal_noise','wander':'active/baseline_wander','sam':'active/sharpness','curve':'active/data_scaling','confidence':'active/annotation_weighting','experts':'active/morphology_experts','mix':'active/representation_mixup','pool':'active/pooling_shrinkage','grid':'active/sampling_grid','width':'active/encoder_capacity'}


def experiment_dir(family):
    return ROOT/'experiments'/GROUPS[family]


def checkpoint_dir(family):
    path = ROOT/'checkpoints'/GROUPS[family]
    return path/'stage1_2' if family=='b' else path


def output_dir(family):
    return ROOT/'outputs'/GROUPS[family]
