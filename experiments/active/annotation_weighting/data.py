import ast
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from ecg.beat.cache import ROOT
from ecg.beat.preprocessing import build_dataloaders
from experiments.reference.annotation_audit.features import confidence_values
from experiments.active.annotation_weighting.model import MODES,PROTOCOL,PRECISION


def make_weights(frame,labels,statements,name):
    if not frame.strat_fold.between(1,7).all():raise ValueError('Fit annotation weights on train1-7 only')
    mapping=statements.loc[statements.diagnostic.eq(1),'diagnostic_class'].dropna().to_dict()
    confidence=np.asarray([confidence_values(ast.literal_eval(s),mapping) for s in frame.scp_codes])
    if not np.array_equal(~np.isnan(confidence),labels.astype(bool)):raise ValueError('Annotation/target mismatch')
    low=(confidence>0)&(confidence<80)
    raw=np.where(low,.5,1.)
    counts=labels.sum(0)
    means=np.divide((raw*labels).sum(0),counts,out=np.ones(5),where=counts>0)
    normalizer=float(raw.mean())
    mode=MODES[name]
    weights=(np.ones_like(raw) if mode=='control' else
             np.where(labels==1,means,1.)/normalizer if mode=='classmean' else raw/normalizer).astype(np.float32)
    settings=dict(protocol=PROTOCOL,validation_fold=8,train_folds=list(range(1,8)),mode=mode,
        low_positive_weight=.5,known_high_boundary=80,unknown_weight=1.,
        positive_counts=counts.astype(int).tolist(),low_positive_counts=low.sum(0).tolist(),
        class_positive_mean=means.tolist(),normalizer=normalizer,train_records=len(frame),
        train_record_sha256=hashlib.sha256(json.dumps([int(i) for i in frame.index],separators=(',',':')).encode()).hexdigest(),
        weights_sha256=hashlib.sha256(weights.tobytes()).hexdigest(),
        selection='minimum_unweighted_val_bce',precision=PRECISION.copy())
    return weights,settings


def build_confidence_loaders(*args,name,**kwargs):
    loaders,classes,manifest=build_dataloaders(*args,**kwargs)
    data_dir=Path(args[0]) if args else Path(kwargs.get('data_dir',ROOT/'data/ptb-xl/1.0.3'))
    statements=pd.read_csv(data_dir/'scp_statements.csv',index_col=0)
    dataset=loaders['train'].dataset
    dataset.supervised_weights,dataset.confidence_weights=make_weights(dataset.frame,dataset.labels,statements,name)
    return loaders,classes,manifest
