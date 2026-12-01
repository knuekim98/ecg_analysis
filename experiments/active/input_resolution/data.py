"""Use original token identities/RNG with identical 250-Hz arrays in both arms."""
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader,Dataset
from ecg.beat.cache import ROOT
from ecg.beat.preprocessing import BeatDataset,build_dataloaders,collate_records
from ecg.beat.tokenization import extract_windows,BEFORE,AFTER
from experiments.active.input_resolution.prepare import validate_cache,FILES


def windows250(raw,centres100,scale):
    centres=np.rint(np.asarray(centres100)*2.5).astype(np.int64)
    indices=centres[:,None]+np.arange(-75,125)[None,:]
    if indices.size and (indices.min()<0 or indices.max()>=2500):
        raise ValueError('Incomplete 250-Hz window')
    return np.asarray(raw[:,indices].transpose(1,0,2)/scale,dtype=np.float32)


class ResolutionDataset(BeatDataset):
    def row(self,index,offset=None,matched=False):
        if self.signals is None:self.signals=np.load(self.signal_path,mmap_mode='r')
        if self.resolution_signals is None:self.resolution_signals=np.load(self.resolution_path,mmap_mode='r')
        ecg_id=int(self.frame.index[index]);record=self.records[str(ecg_id)]
        original=self.signals[self.signal_indices[index]];scale=self.normalization['scale_mv']
        token=extract_windows(original,record['qrs500'],scale)
        centres,timing=token['centres100'],token['timing']
        if matched:
            keep=(centres>=BEFORE+4)&(centres+AFTER+4<=1000)
            centres,timing=centres[keep],timing[keep]
        shifts=([offset] if offset is not None else np.random.randint(-4,5,size=2) if self.paired else [0])
        raw=self.resolution_signals[self.resolution_indices[index]]
        row=dict(signal=torch.from_numpy(original/scale),timing=torch.from_numpy(timing),
            labels=torch.from_numpy(self.labels[index]),ecg_id=ecg_id,source=record['source'])
        for k,shift in enumerate(shifts):
            shifted=np.clip(centres+shift,BEFORE,1000-AFTER)
            row['beats' if k==0 else 'beats2']=torch.from_numpy(windows250(raw,shifted,scale))
        return row

    def __getitem__(self,index):return self.row(index)

    def __getstate__(self):
        state=super().__getstate__();state['resolution_signals']=None;return state


class ShiftedResolution(Dataset):
    def __init__(self,base,offset):
        if offset not in (-4,-2,0,2,4):raise ValueError('Invalid offset')
        self.base,self.offset=base,offset
    def __len__(self):return len(self.base)
    def __getitem__(self,index):return self.base.row(index,self.offset,matched=True)


def build_resolution_loaders(data_dir=ROOT/'data/ptb-xl/1.0.3',cache_dir=ROOT/'data/cache',
        local_cache_dir=None,batch_size=128,seed=42,num_workers=0,uniform=False,normalization=None,
        train_jitter=0,paired_train=False,validation_fold=8,arm='low'):
    if validation_fold!=8 or uniform or train_jitter or arm not in FILES:
        raise ValueError('Resolution study uses fold8 and paired record crops')
    if normalization is not None and normalization.get('fit_split')!='labeled_train_folds_1_to_7':
        raise ValueError('Use train1-7 normalization')
    info=validate_cache(Path(cache_dir),data_dir)
    lookup={ecg_id:i for i,ecg_id in enumerate(info['ecg_ids'])}
    loaders,classes,manifest=build_dataloaders(data_dir,cache_dir,local_cache_dir,batch_size,seed,
        num_workers,normalization=normalization,paired_train=paired_train,validation_fold=8)
    for key,previous in list(loaders.items()):
        base=previous.dataset
        dataset=ResolutionDataset(base.frame,base.labels,base.signal_indices,base.signal_path,
            base.records,base.normalization,paired=base.paired)
        dataset.resolution_path=str(Path(cache_dir)/FILES[arm]);dataset.resolution_signals=None
        dataset.resolution_indices=[lookup[int(ecg_id)] for ecg_id in base.frame.index]
        dataset.resolution_cache=info
        loaders[key]=DataLoader(dataset,batch_size=batch_size,shuffle=key=='train',generator=previous.generator,
            num_workers=num_workers,persistent_workers=num_workers>0,pin_memory=torch.cuda.is_available(),collate_fn=collate_records)
    return loaders,classes,manifest
