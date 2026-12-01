"""Extract context from the existing raw cache; preserve original token IDs and crop RNG."""
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from ecg.beat.cache import ROOT
from ecg.beat.preprocessing import BeatDataset, build_dataloaders, collate_records
from ecg.beat.tokenization import extract_windows, BEFORE, AFTER
from ecg.baseline.normalization import normalize_signal


def context_windows(raw, centres, scale):
    indices = np.asarray(centres)[:,None] + np.arange(-50,70)[None,:]
    observed = (indices>=0)&(indices<raw.shape[1])
    beats = np.asarray(raw[:,indices.clip(0,raw.shape[1]-1)].transpose(1,0,2)/scale,dtype=np.float32)
    beats *= observed[:,None,:]
    return beats, observed


class ContextDataset(BeatDataset):
    def row(self, index, offset=None, matched=False):
        if self.signals is None:
            self.signals = np.load(self.signal_path, mmap_mode='r')
        ecg_id = int(self.frame.index[index])
        record = self.records[str(ecg_id)]
        raw = self.signals[self.signal_indices[index]]
        scale = self.normalization['scale_mv']
        token = extract_windows(raw, record['qrs500'], scale)
        centres, timing = token['centres100'], token['timing']
        if matched:
            keep = (centres>=BEFORE+4)&(centres+AFTER+4<=raw.shape[1])
            centres, timing = centres[keep], timing[keep]
        offsets = ([offset] if offset is not None else np.random.randint(-4,5,size=2) if self.paired else [0])
        row = dict(signal=torch.from_numpy(normalize_signal(raw,self.normalization)),
            timing=torch.from_numpy(timing), labels=torch.from_numpy(self.labels[index]),
            ecg_id=ecg_id, source=record['source'])
        for k, shift in enumerate(offsets):
            shifted = np.clip(centres+shift,BEFORE,raw.shape[1]-AFTER)
            beats, observed = context_windows(raw,shifted,scale)
            suffix = '' if k==0 else '2'
            row['beats'+suffix] = torch.from_numpy(beats)
            row['sample_mask'+suffix] = torch.from_numpy(observed)
        return row

    def __getitem__(self, index):
        return self.row(index)


def collate_context(records):
    batch = collate_records(records)
    for key in ('sample_mask','sample_mask2'):
        if key not in records[0]:continue
        batch[key] = torch.zeros((*batch['beat_mask'].shape,120),dtype=torch.bool)
        for i,row in enumerate(records):batch[key][i,:len(row[key])] = row[key]
    return batch


class ShiftedContext(Dataset):
    def __init__(self, base, offset):
        if offset not in (-4,-2,0,2,4):raise ValueError('Invalid evaluation offset')
        self.base,self.offset=base,offset

    def __len__(self):return len(self.base)

    def __getitem__(self,index):return self.base.row(index,self.offset,matched=True)


def build_context_loaders(data_dir=ROOT/'data/ptb-xl/1.0.3', cache_dir=ROOT/'data/cache',
        local_cache_dir=None,batch_size=128,seed=42,num_workers=0,uniform=False,
        normalization=None,train_jitter=0,paired_train=False,validation_fold=8):
    if validation_fold!=8 or uniform or train_jitter:
        raise ValueError('Context comparison uses fold 8 and paired record crops only')
    if normalization is not None and normalization.get('fit_split')!='labeled_train_folds_1_to_7':
        raise ValueError('Context normalization must be fitted on train folds 1-7')
    loaders,classes,manifest=build_dataloaders(data_dir,cache_dir,local_cache_dir,batch_size,seed,
        num_workers,normalization=normalization,paired_train=paired_train,validation_fold=8)
    for key,previous in list(loaders.items()):
        base=previous.dataset
        dataset=ContextDataset(base.frame,base.labels,base.signal_indices,base.signal_path,
            base.records,base.normalization,paired=base.paired)
        loaders[key]=DataLoader(dataset,batch_size=batch_size,shuffle=key=='train',
            generator=previous.generator,num_workers=num_workers,persistent_workers=num_workers>0,
            pin_memory=torch.cuda.is_available(),collate_fn=collate_context)
    return loaders,classes,manifest
