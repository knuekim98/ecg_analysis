"""Nested patient cohorts and equal-update replacement sampling; subset-only RMS."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader,RandomSampler

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from ecg.beat.cache import ROOT,CLASSES,read_metadata
from ecg.beat.preprocessing import build_dataloaders,collate_records
from ecg.baseline.normalization import fit_train_rms
from experiments.active.data_scaling.model import PROTOCOL,FRACTIONS,PRECISION


def digest(values):
    return hashlib.sha256(json.dumps([int(x) for x in sorted(values)],separators=(',',':')).encode()).hexdigest()


def cohort(frame,labels,fraction):
    if fraction not in (1.,.5,.25) or not frame.strat_fold.between(1,7).all():
        raise ValueError('Only nested training fractions on folds1-7 are allowed')
    patients=np.sort(frame.patient_id.unique())
    order=np.random.default_rng(2026).permutation(patients)
    selected=order[:int(len(order)*fraction)]
    keep=frame.patient_id.isin(selected).to_numpy()
    positive=labels[keep].sum(0).astype(int)
    if len(selected)==0 or np.any(positive==0) or np.any(positive==keep.sum()):
        raise ValueError('Every superclass needs positive and negative training records')
    settings=dict(protocol=PROTOCOL,validation_fold=8,train_folds=list(range(1,8)),
        fraction=fraction,subset_seed=2026,train_patients=len(selected),train_records=int(keep.sum()),
        full_train_patients=len(patients),full_train_records=len(frame),
        train_patient_sha256=digest(selected),train_record_sha256=digest(frame.index[keep]),
        positive_counts=positive.tolist(),sampling='uniform_replacement',sampled_records_per_round=len(frame),
        steps_per_round=(len(frame)+127)//128,rounds=40,selection='minimum_unweighted_val_bce',
        normalization='subset_only_RMS',precision=PRECISION.copy())
    return keep,settings


def build_scaling_loaders(*args,fraction=1.,**kwargs):
    if kwargs.get('normalization') is not None:raise ValueError('Fit subset RMS for this experiment')
    kwargs['normalization']=dict(method='train_rms_v1',scale_mv=1.,fit_split='pending_subset_fit')
    loaders,classes,manifest=build_dataloaders(*args,**kwargs)
    train=loaders['train'].dataset
    keep,settings=cohort(train.frame,train.labels,fraction)
    train.frame=train.frame.loc[keep].copy();train.labels=train.labels[keep];train.signal_indices=train.signal_indices[keep]
    normalization=fit_train_rms(np.load(train.signal_path,mmap_mode='r'),train.signal_indices,
                                fit_split='labeled_train_folds_1_to_7_subset_'+str(int(100*fraction)))
    train.normalization=normalization;loaders['val'].dataset.normalization=normalization
    train.scaling=settings
    original=loaders['train']
    generator=torch.Generator().manual_seed(42)
    sampler=RandomSampler(train,replacement=True,num_samples=settings['sampled_records_per_round'],generator=generator)
    loaders['train']=DataLoader(train,batch_size=128,sampler=sampler,generator=generator,
        num_workers=original.num_workers,pin_memory=original.pin_memory,
        persistent_workers=original.num_workers>0,collate_fn=collate_records)
    return loaders,classes,manifest


def validate_cohort(run,frame,labels):
    train=frame.strat_fold.lt(8).to_numpy()
    _,expected=cohort(frame.loc[train],labels[train],FRACTIONS[run['model_name']])
    if run['data_scaling']!=expected:raise ValueError('Training cohort or update budget differs')


def verify_refitted_scale(actual, saved):
    """Permit floating reduction roundoff across NumPy versions, not a different fit."""
    if ({k:v for k,v in actual.items() if k!='scale_mv'} !=
            {k:v for k,v in saved.items() if k!='scale_mv'} or
            not np.isclose(actual['scale_mv'],saved['scale_mv'],atol=0,rtol=1e-12)):
        raise ValueError('Recomputed training subset RMS differs from checkpoint')
    return abs(actual['scale_mv']-saved['scale_mv'])


if __name__=='__main__':
    _,frame,labels=read_metadata(ROOT/'data/ptb-xl/1.0.3')
    train=frame.strat_fold.lt(8).to_numpy();rows=[];settings=[]
    for fraction in (.25,.5,1.):
        _,info=cohort(frame.loc[train],labels[train],fraction);settings.append(info)
        rows.append(dict(fraction=fraction,patients=info['train_patients'],records=info['train_records'],
                         **dict(zip(CLASSES,info['positive_counts']))))
    out=ROOT/'outputs/active/data_scaling/cohort';out.mkdir(parents=True,exist_ok=True)
    (out/'cohorts.json').write_text(json.dumps(settings,indent=2))
    pd.DataFrame(rows).to_csv(out/'cohorts.csv',index=False);print(pd.DataFrame(rows).to_string(index=False))
