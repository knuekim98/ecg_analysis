"""QRS-free full-record models; no ensemble or Approach-A feature branch."""
import torch
from torch import nn

MODELS = ('cnn', 'bigru', 'stft-power', 'stft-complex')
LEARNING_RATES = (3e-4, 1e-3)
PROTOCOL = 'global_architectures_internal8_v1'
STFT = dict(n_fft=128, win_length=64, hop_length=16, center=True,
            pad_mode='reflect', normalized=True, onesided=True)


def block(conv, inputs, outputs, kernel, stride):
    normalization = nn.BatchNorm1d if conv is nn.Conv1d else nn.BatchNorm2d
    return nn.Sequential(conv(inputs, outputs, kernel, stride=stride,
                              padding=kernel//2, bias=False), normalization(outputs), nn.GELU())


class GlobalCNN(nn.Module):
    def __init__(self, recurrent=False, dropout=.2):
        super().__init__()
        self.stem = nn.Sequential(block(nn.Conv1d, 12, 32, 7, 2),
                                  block(nn.Conv1d, 32, 64, 5, 2),
                                  block(nn.Conv1d, 64, 128, 5, 2))
        self.head = nn.Sequential(nn.Linear(256, 128), nn.GELU(), nn.Dropout(dropout), nn.Linear(128, 5))
        self.recurrent = recurrent
        # Identical stem/head initial tensors and following RNG across the two arms.
        with torch.random.fork_rng(devices=[]):
            self.context = (nn.GRU(128, 64, batch_first=True, bidirectional=True) if recurrent else
                            nn.Sequential(nn.Conv1d(128, 288, 1), nn.GELU(), nn.Conv1d(288, 128, 1)))

    def forward(self, signal):
        features = self.stem(signal)
        if self.recurrent:
            features = self.context(features.transpose(1, 2))[0].transpose(1, 2)
        else:
            features = self.context(features)
        return self.head(torch.cat((features.mean(-1), features.amax(-1)), dim=1))


class STFTCNN(nn.Module):
    def __init__(self, representation='power'):
        super().__init__()
        if representation not in ('power', 'complex'):
            raise ValueError(representation)
        self.representation = representation
        self.register_buffer('window', torch.hann_window(STFT['win_length']))
        channels = 12 if representation == 'power' else 24
        self.features = nn.Sequential(block(nn.Conv2d, channels, 32, 3, (2, 2)),
                                      block(nn.Conv2d, 32, 64, 3, (2, 2)),
                                      block(nn.Conv2d, 64, 96, 3, (2, 2)),
                                      block(nn.Conv2d, 96, 128, 3, (2, 1)))
        # Keep five absolute-frequency positions; aggregate only the time dimension.
        self.head = nn.Sequential(nn.Linear(128*5*2, 128), nn.GELU(), nn.Dropout(.2), nn.Linear(128, 5))

    def transform(self, signal):
        if signal.ndim != 3 or signal.shape[1:] != (12, 1000):
            raise ValueError('Expected complete 10 s / 100 Hz / 12-lead records')
        spectrum = torch.stft(signal.flatten(0, 1), window=self.window,
                              return_complex=True, **STFT).reshape(len(signal), 12, 65, 63)
        if self.representation == 'power':
            return torch.log1p(spectrum.abs().square())
        # Signed, invertible compression retains phase/polarity in real and imaginary channels.
        return torch.asinh(torch.cat((spectrum.real, spectrum.imag), dim=1))

    def forward(self, signal):
        features = self.features(self.transform(signal))
        pooled = torch.cat((features.mean(-1), features.amax(-1)), dim=1)
        return self.head(pooled.flatten(1))


def make_model(name, dropout=.2):
    if dropout not in (.2, .4) or (dropout != .2 and name != 'bigru'):
        raise ValueError('Only the fixed BiGRU head-dropout comparison is registered')
    if name in ('cnn', 'bigru'):
        return GlobalCNN(name == 'bigru', dropout)
    if name in ('stft-power', 'stft-complex'):
        return STFTCNN(name.removeprefix('stft-'))
    raise ValueError(name)


def arm_name(name, lr, seed=42, dropout=.2):
    if name not in MODELS or lr not in LEARNING_RATES or seed not in (42, 43, 44):
        raise ValueError('Unregistered architecture or learning rate')
    if dropout not in (.2, .4) or (dropout != .2 and name != 'bigru'):
        raise ValueError('Unregistered dropout comparison')
    return f'global_{name}_lr{lr:g}_seed{seed}' + ('_dropout0.4' if dropout == .4 else '')
