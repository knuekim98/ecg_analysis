"""Record-coherent noise: never corrupt the disk cache or refit RMS on augmented data."""
import numpy as np
from ecg.beat.preprocessing import build_dataloaders


class RecordNoise:
    def __init__(self,std_mv,seed=None):
        if std_mv<0 or not np.isfinite(std_mv):raise ValueError('Invalid noise scale')
        self.std_mv,self.seed=float(std_mv),seed

    def __call__(self,raw,ecg_id):
        rng=np.random if self.seed is None else np.random.default_rng(np.random.SeedSequence([self.seed,int(ecg_id)]))
        # The zero-noise arm consumes the same draws, preserving the paired crop RNG sequence.
        noise=rng.standard_normal(raw.shape).astype(np.float32)
        return raw+np.float32(self.std_mv)*noise


def build_noise_loaders(*args,std_mv=0.,**kwargs):
    loaders,classes,manifest=build_dataloaders(*args,**kwargs)
    loaders['train'].dataset.raw_transform=RecordNoise(std_mv)
    return loaders,classes,manifest
