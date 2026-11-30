"""Train-only masked waveform reconstruction, then transfer the original beat encoder."""
import hashlib

import numpy as np
import torch
from torch import nn

from approach_a.models import ApproachAModel, BeatEncoder

MODEL_NAMES = ('beat-pretrain-control', 'beat-pretrain-masked')
WEIGHTS = dict.fromkeys(MODEL_NAMES, 1.0)
ENCODER_PREFIX = 'local.encoder.'
PRETRAIN_FILE = 'masked_beat_encoder_qrs-v1_seed42.pt'
CONFIG = dict(protocol='masked_beat_v1', epochs=20, seed=42, batch_size=128, lr=1e-3,
              weight_decay=.01, patch_samples=10, masked_patches=4, total_patches=8,
              mask_leads='all_shared', loss='masked_mse_mean_beats_then_records',
              selection='last_fixed_epoch', train_crop_jitter=0)


class PretrainModel(ApproachAModel):
    def __init__(self, name):
        if name not in MODEL_NAMES:
            raise ValueError(f'Unknown pretrain model: {name}')
        super().__init__('beat-class-attention-jitter')
        self.name = name


class MaskedBeatAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = BeatEncoder()
        self.decoder = nn.Sequential(nn.Linear(128, 64*20), nn.GELU(), nn.Unflatten(1, (64, 20)),
            nn.ConvTranspose1d(64, 32, 4, stride=2, padding=1), nn.GELU(),
            nn.ConvTranspose1d(32, 12, 4, stride=2, padding=1))

    def forward(self, beats):
        return self.decoder(self.encoder.features(beats))


def mask_beats(beats):
    """Hide exactly 4/8 temporal patches jointly across all leads of each valid beat."""
    chosen = torch.rand(len(beats), CONFIG['total_patches'], device=beats.device).argsort(dim=1)
    patch_mask = torch.zeros_like(chosen, dtype=torch.bool)
    patch_mask.scatter_(1, chosen[:, :CONFIG['masked_patches']], True)
    mask = patch_mask.repeat_interleave(CONFIG['patch_samples'], dim=1)
    return beats.masked_fill(mask[:, None, :], 0), mask


def masked_loss(model, beats, beat_mask):
    """Every ECG with at least one beat has equal loss weight; labels are not inputs."""
    present = beat_mask.any(dim=1)
    count = int(present.sum().item())
    if count == 0:
        return None, 0
    target = beats[beat_mask]
    corrupted, mask = mask_beats(target)
    reconstructed = model(corrupted)
    per_beat = ((reconstructed-target).square()*mask[:, None, :]).sum(dim=(1, 2))
    per_beat = per_beat / (target.shape[1]*mask.sum(dim=1))
    losses = beats.new_zeros(beat_mask.shape)
    losses[beat_mask] = per_beat
    return (losses.sum(1)/beat_mask.sum(1).clamp_min(1))[present].mean(), count


def train_id_hash(frame):
    if not len(frame) or not frame.index.is_unique or not frame.strat_fold.between(1, 8).all():
        raise ValueError('Pretraining requires unique records from train folds 1-8 only')
    return hashlib.sha256(np.asarray(frame.index, dtype='<i8').tobytes()).hexdigest()


def validate_pretraining(state):
    if state.get('config') != CONFIG or state.get('epochs_completed') != CONFIG['epochs']:
        raise ValueError('Unexpected masked-pretraining protocol or incomplete training')
    history = state['history']
    if [h['epoch'] for h in history] != list(range(1, CONFIG['epochs']+1)):
        raise ValueError('Incomplete pretraining history')
    if not all(np.isfinite(h['masked_mse']) and h['masked_mse'] >= 0 for h in history):
        raise ValueError('Invalid reconstruction loss')


def initialize_encoder(model, name, path, dataset, manifest, qrs_sha):
    if name == MODEL_NAMES[0]:
        if path is not None:
            raise ValueError('The random control must not load a pretrained encoder')
        return dict(method='random', checkpoint_sha256=None, training_seconds=0.)
    if path is None:
        raise ValueError('The masked arm requires --encoder-checkpoint')
    state = torch.load(path, map_location='cpu')
    validate_pretraining(state)
    expected = dict(normalization=dataset.normalization, qrs_manifest=manifest,
                    qrs_cache_sha256=qrs_sha, train_id_sha256=train_id_hash(dataset.frame),
                    train_records=len(dataset.frame))
    for key, value in expected.items():
        if state.get(key) != value:
            raise ValueError(f'Pretraining input mismatch: {key}')
    model.local.encoder.load_state_dict(state['encoder'], strict=True)
    # Masked input has different BN statistics; both downstream arms start fresh buffers.
    for module in model.local.encoder.modules():
        if isinstance(module, nn.BatchNorm1d):
            module.reset_running_stats()
    return dict(method='masked_reconstruction', checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                config=state['config'], training_seconds=state['training_seconds'], bn_reset=True,
                train_records=state['train_records'], train_id_sha256=state['train_id_sha256'])
