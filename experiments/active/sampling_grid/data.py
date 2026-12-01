"""Upsample the full original record before cutting paired or shifted tokens."""
import numpy as np
import torch
from scipy.signal import resample_poly
from torch.utils.data import DataLoader,Dataset
from ecg.beat.preprocessing import BeatDataset,build_dataloaders,collate_records
from ecg.beat.tokenization import extract_windows,BEFORE,AFTER
from ecg.beat.cache import ROOT
from experiments.active.input_resolution.data import windows250


def interpolate(raw):
    if raw.shape!=(12,1000) or not np.isfinite(raw).all():raise ValueError('Expected finite original100 Hz record')
    return np.asarray(resample_poly(np.asarray(raw,dtype=np.float64),5,2,axis=-1,window=('kaiser',5.),padtype='line'),dtype=np.float32)


class GridDataset(BeatDataset):
    def row(self,index,offset=None,matched=False):
        if self.signals is None:self.signals=np.load(self.signal_path,mmap_mode='r')
        ecg_id=int(self.frame.index[index]);record=self.records[str(ecg_id)]
        raw=self.signals[self.signal_indices[index]];scale=self.normalization['scale_mv']
        if self.raw_transform is not None:
            raw=self.raw_transform(raw,ecg_id)
        token=extract_windows(raw,record['qrs500'],scale);centres,timing=token['centres100'],token['timing']
        if matched:
            keep=(centres>=BEFORE+4)&(centres+AFTER+4<=1000);centres,timing=centres[keep],timing[keep]
        shifts=([offset] if offset is not None else np.random.randint(-4,5,size=2) if self.paired else [0])
        row=dict(signal=torch.from_numpy(raw/scale),timing=torch.from_numpy(timing),labels=torch.from_numpy(self.labels[index]),ecg_id=ecg_id,source=record['source'])
        high=interpolate(raw) if self.arm=='interpolated' else None
        for k,shift in enumerate(shifts):
            shifted=np.clip(centres+shift,BEFORE,1000-AFTER)
            if high is not None:beats=windows250(high,shifted,scale)
            else:
                indices=shifted[:,None]+np.arange(-BEFORE,AFTER)[None,:]
                beats=np.asarray(raw[:,indices].transpose(1,0,2)/scale,dtype=np.float32)
            row['beats' if k==0 else 'beats2']=torch.from_numpy(beats)
        return row
    def __getitem__(self,index):return self.row(index)


class ShiftedGrid(Dataset):
    def __init__(self,base,offset):
        if offset not in (-4,-2,0,2,4):raise ValueError('Invalid offset')
        self.base,self.offset=base,offset
    def __len__(self):return len(self.base)
    def __getitem__(self,index):return self.base.row(index,self.offset,matched=True)


def build_grid_loaders(data_dir=ROOT/'data/ptb-xl/1.0.3',cache_dir=ROOT/'data/cache',local_cache_dir=None,
                       batch_size=128,seed=42,num_workers=0,uniform=False,normalization=None,
                       train_jitter=0,paired_train=False,validation_fold=8,arm='control'):
    if validation_fold!=8 or uniform or train_jitter or arm not in ('control','interpolated'):raise ValueError('Fixed internal8 grid protocol')
    if normalization is not None and normalization.get('fit_split')!='labeled_train_folds_1_to_7':raise ValueError('Wrong training normalization')
    loaders,classes,manifest=build_dataloaders(data_dir,cache_dir,local_cache_dir,batch_size,seed,num_workers,
                                             normalization=normalization,paired_train=paired_train,validation_fold=8)
    for key,old in list(loaders.items()):
        base=old.dataset;dataset=GridDataset(base.frame,base.labels,base.signal_indices,base.signal_path,base.records,base.normalization,paired=base.paired);dataset.arm=arm
        loaders[key]=DataLoader(dataset,batch_size=batch_size,shuffle=key=='train',generator=old.generator,
                               num_workers=num_workers,persistent_workers=num_workers>0,pin_memory=torch.cuda.is_available(),collate_fn=collate_records)
    return loaders,classes,manifest
