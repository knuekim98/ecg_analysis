"""Small, record-coherent slow offsets; original cache and RMS stay unchanged."""
import numpy as np
from ecg.beat.preprocessing import build_dataloaders


class BaselineWander:
    def __init__(self, peak_mv, seed=None):
        if peak_mv < 0 or not np.isfinite(peak_mv):
            raise ValueError('Invalid baseline amplitude')
        self.peak_mv, self.seed = float(peak_mv), seed

    def __call__(self, raw, ecg_id):
        if raw.ndim != 2 or raw.shape[0] != 12:
            raise ValueError('Expected twelve leads at 100 Hz')
        rng = np.random if self.seed is None else np.random.default_rng(np.random.SeedSequence([self.seed, int(ecg_id)]))
        # Draw even for zero amplitude so the paired crop RNG is matched.
        frequency = rng.uniform(.1, .5)
        phase = rng.uniform(0., 2*np.pi, size=(8, 1))
        t = np.arange(raw.shape[1], dtype=np.float64)[None, :] / 100.
        independent = np.sin(2*np.pi*frequency*t + phase).astype(np.float32)
        noise = np.empty_like(raw, dtype=np.float32)
        noise[[0, 1, 6, 7, 8, 9, 10, 11]] = independent
        first, second = independent[:2]
        noise[2] = second - first
        noise[3] = -(first + second)/2
        noise[4] = first - second/2
        noise[5] = second - first/2
        return raw + np.float32(self.peak_mv)*noise


def build_wander_loaders(*args, peak_mv=0., **kwargs):
    loaders, classes, manifest = build_dataloaders(*args, **kwargs)
    loaders['train'].dataset.raw_transform = BaselineWander(peak_mv)
    return loaders, classes, manifest
