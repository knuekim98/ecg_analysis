"""Explicit patient-disjoint development folds; the historical loaders keep their original guards."""
import hashlib
import numpy as np
import torch
from torch.utils.data import DataLoader
from ecg.beat.cache import read_metadata,load_peak_cache,PEAK_FILE
from ecg.beat.preprocessing import BeatDataset,collate_records
from ecg.baseline.cache_utils import load_signal_cache
from ecg.baseline.normalization import fit_train_rms
from experiments.active.global_architectures.data import Waveforms
from experiments.active.sampling_grid.data import GridDataset
from experiments.active.normalization_context.model import InputTransform


def split_masks(frame,train_folds,evaluation_folds):
    train_folds=list(train_folds);evaluation_folds=list(evaluation_folds)
    if not train_folds or len(set(train_folds))!=len(train_folds) or len(set(evaluation_folds))!=len(evaluation_folds):
        raise ValueError('Nonempty unique training folds required')
    if not set(train_folds+evaluation_folds)<=set(range(1,10)) or set(train_folds)&set(evaluation_folds):
        raise ValueError('Disjoint development folds1-9 only; never fold10')
    train=frame.strat_fold.isin(train_folds).to_numpy();evaluation=frame.strat_fold.isin(evaluation_folds).to_numpy()
    if set(frame.loc[train].patient_id)&set(frame.loc[evaluation].patient_id):raise ValueError('Patient leakage')
    if not train.any() or (evaluation_folds and not evaluation.any()):raise ValueError('Empty requested cohort')
    return train,evaluation


class Cohort:
    def __init__(self,data_dir,cache_dir):
        self.metadata,self.frame,self.y=read_metadata(data_dir)
        self.peaks=load_peak_cache(cache_dir/PEAK_FILE,self.metadata,self.frame)
        self.signals=load_signal_cache(self.metadata,100,cache_dir)
        # Validate the original cache first, then make test records inaccessible to
        # every study consumer, including the final serialization fixture.
        development=self.frame.strat_fold.between(1,9).to_numpy()
        self.frame=self.frame.loc[development];self.y=self.y[development]
        self.indices=self.metadata.index.get_indexer(self.frame.index)
        if (self.indices<0).any():raise ValueError('Cache records missing')
        self.qrs_sha256=hashlib.sha256((cache_dir/PEAK_FILE).read_bytes()).hexdigest()
        self.train_scales={}

    def prepare(self,arm,train_folds,evaluation_folds,seed,workers,normalization=None):
        train,evaluation=split_masks(self.frame,train_folds,evaluation_folds)
        fit_split='ensemble_train_folds_'+','.join(map(str,sorted(train_folds)))
        if normalization is None:
            if fit_split not in self.train_scales:
                self.train_scales[fit_split]=fit_train_rms(self.signals,self.indices[train],fit_split)
            normalization=self.train_scales[fit_split]
        elif normalization['fit_split']!=fit_split or normalization['method']!='train_rms_v1':
            raise ValueError('Wrong training normalization population')
        loaders={}
        for key,mask in (('train',train),('evaluation',evaluation)):
            if not mask.any():continue
            if arm=='bigru':
                ds=Waveforms(self.signals,self.indices[mask],self.y[mask],self.frame.index[mask].to_numpy(),normalization)
                collate=None
            else:
                cls=GridDataset if arm=='grid' else BeatDataset
                ds=cls(self.frame.loc[mask],self.y[mask],self.indices[mask],self.signals.filename,
                       self.peaks['records'],normalization,paired=key=='train')
                if arm=='grid':ds.arm='interpolated'
                if arm=='detrend':ds.raw_transform=InputTransform('detrend')
                collate=collate_records
            loaders[key]=DataLoader(ds,batch_size=128,shuffle=key=='train',generator=torch.Generator().manual_seed(seed),
                num_workers=workers,persistent_workers=workers>0 and key=='train',pin_memory=torch.cuda.is_available(),collate_fn=collate)
        info=dict(train_folds=sorted(train_folds),evaluation_folds=sorted(evaluation_folds),
                  train_ids_sha256=hashlib.sha256(self.frame.index[train].to_numpy(dtype='<i8').tobytes()).hexdigest(),
                  evaluation_ids_sha256=hashlib.sha256(self.frame.index[evaluation].to_numpy(dtype='<i8').tobytes()).hexdigest(),
                  n_train=int(train.sum()),n_evaluation=int(evaluation.sum()),normalization=normalization,
                  qrs_manifest=self.peaks['manifest'],qrs_cache_sha256=self.qrs_sha256)
        return loaders,self.frame.loc[evaluation],self.y[evaluation],info
