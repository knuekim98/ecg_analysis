"""Individual beats plus a shared-encoder mean/median waveform residual."""
import torch
from torch import nn

from ecg.beat.models import ApproachAModel

MODEL_NAMES = ('beat-template-control', 'beat-template-mean', 'beat-template-median')
WEIGHTS = dict.fromkeys(MODEL_NAMES, 1.)
CONFIGS = {name: dict(method=method, gate='class_tanh_zero_init',
    encoder='shared', template_bn='running_statistics_no_update',
    median_even='average_middle_two', preserve_individual_beats=True)
    for name, method in zip(MODEL_NAMES, ('none', 'mean', 'median'))}


def waveform_template(beats, mask, method):
    count = mask.sum(1).clamp_min(1)
    if method == 'mean':
        result = beats.masked_fill(~mask[:, :, None, None], 0).sum(1) / count[:, None, None]
    elif method == 'median':
        ordered = beats.masked_fill(~mask[:, :, None, None], torch.inf).sort(dim=1).values
        rows = torch.arange(len(beats), device=beats.device)
        result = (ordered[rows, (count-1)//2] + ordered[rows, count//2]) * .5
    else:
        raise ValueError(method)
    return torch.where(mask.any(1)[:, None, None], result, torch.zeros_like(result))


class TemplateModel(ApproachAModel):
    def __init__(self, name):
        if name not in MODEL_NAMES:
            raise ValueError(name)
        super().__init__('beat-class-attention-jitter')
        self.name = name
        self.template_method = CONFIGS[name]['method']
        # Also present (inactive) in control, keeping state/init/parameter counts matched.
        self.template_gate = nn.Parameter(torch.zeros(5))

    def forward(self, batch):
        if self.template_method == 'none':
            return super().forward(batch)
        mask = batch['beat_mask']
        present = mask.any(1)
        encoded = self.local.encoder(batch['beats'], mask)
        pooled, _ = self.attention(encoded, mask)
        template_features = encoded.new_zeros((len(mask), 128))
        if present.any():
            templates = waveform_template(batch['beats'], mask, self.template_method)
            # Preserve the original beat path's two BN updates per optimizer step.
            # Eval-mode BN still trains its affine parameters and the shared convolutions.
            bn = [m for m in self.local.encoder.modules() if isinstance(m, nn.BatchNorm1d)]
            states = [(m.training, m.running_mean, m.running_var) for m in bn]
            try:
                for m in bn:
                    m.eval()
                    # The next crop updates the real buffers before backward; save snapshots.
                    m.running_mean = m.running_mean.clone()
                    m.running_var = m.running_var.clone()
                template_features[present] = self.local.encoder.features(templates[present])
            finally:
                for m, (training, mean, var) in zip(bn, states):
                    m.running_mean, m.running_var = mean, var
                    m.train(training)
        pooled = pooled + self.template_gate.tanh()[None, :, None] * template_features[:, None, :]
        pooled = torch.where(present[:, None, None], pooled, self.missing[None, None, :])
        return (pooled * self.head.weight[None, :, :]).sum(-1) + self.head.bias
