"""One centered nine-second crop; official filter order and global standardization."""
import numpy as np
import torch
from scipy.signal import butter,sosfiltfilt
from torch.utils.data import Dataset

HIGH=butter(5,.67,btype='highpass',fs=250,output='sos')
LOW=butter(5,40,btype='lowpass',fs=250,output='sos')
TRANSFORM=dict(fs=250,crop_start=125,crop_length=2250,highpass_hz=.67,
               lowpass_hz=40,filter_order=5,filter='sequential_sosfiltfilt',
               standardize='record_all_leads',minimum_std=1e-8,
               resampling='existing_500_to_250_polyphase_kaiser5_line')


def preprocess(raw):
    if raw.shape!=(12,2500) or not np.isfinite(raw).all():
        raise ValueError('Expected finite 12-lead 10-second 250-Hz signal')
    x=np.asarray(raw[:,125:2375],dtype=np.float64)
    x=sosfiltfilt(LOW,sosfiltfilt(HIGH,x,axis=-1),axis=-1)
    mean,std=x.mean(),x.std()
    return np.asarray((x-mean)/std if std>=1e-8 else np.zeros_like(x),dtype=np.float32)


class SignalDataset(Dataset):
    def __init__(self,path):self.path=str(path);self.array=None
    def __len__(self):return len(np.load(self.path,mmap_mode='r'))
    def __getitem__(self,index):
        if self.array is None:self.array=np.load(self.path,mmap_mode='r')
        return torch.from_numpy(preprocess(self.array[index]))
    def __getstate__(self):return dict(path=self.path,array=None)
