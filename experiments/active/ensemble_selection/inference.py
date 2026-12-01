"""Inference for a frozen bundle: 100-Hz mV ECGs and cached 500-Hz QRS indices."""
import hashlib
import json
import os
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import torch
from ecg.baseline.cache_utils import LEADS
from ecg.beat.cache import CLASSES
from ecg.beat.preprocessing import collate_records
from ecg.beat.evaluate import move_batch
from ecg.beat.tokenization import extract_windows
from experiments.active.candidate_finalization.specs import make_model
from experiments.active.global_architectures.analyze import load_checkpoint
from experiments.active.encoder_depth.model import configure_precision
from experiments.active.normalization_context.model import InputTransform
from experiments.active.sampling_grid.data import interpolate
from experiments.active.input_resolution.data import windows250
from experiments.active.ensemble_selection.combine import predict as combine


def input_batch(signals,qrs500,arm,normalization):
    raw=np.asarray(signals,dtype=np.float32)
    if raw.ndim!=3 or raw.shape[1:]!=(12,1000) or not len(raw) or not np.isfinite(raw).all() or len(qrs500)!=len(raw):
        raise ValueError('Expected nonempty finite [records,12,1000] mV and one QRS list per record')
    scale=normalization['scale_mv']
    if normalization['method']!='train_rms_v1' or not np.isfinite(scale) or scale<=0:raise ValueError('Invalid train RMS')
    for q in qrs500:
        q=np.asarray(q)
        if q.ndim!=1 or (len(q) and not np.issubdtype(q.dtype,np.integer)) or np.any(np.diff(q)<=0) or np.any(q<0) or np.any(q>=5000):
            raise ValueError('QRS must be sorted unique integer 500-Hz indices')
    if arm=='bigru':return torch.from_numpy(raw/np.float32(scale))
    rows=[]
    for i,(signal,qrs) in enumerate(zip(raw,qrs500)):
        if arm=='detrend':signal=InputTransform('detrend')(signal,i)
        token=extract_windows(signal,qrs,scale)
        beats=windows250(interpolate(signal),token['centres100'],scale) if arm=='grid' else token['beats']
        rows.append(dict(signal=torch.from_numpy(signal/scale),beats=torch.from_numpy(beats),
                         timing=torch.from_numpy(token['timing']),labels=torch.zeros(5),ecg_id=i,source='supplied_qrs'))
    return collate_records(rows)


class EnsemblePredictor:
    def __init__(self,bundle,device='cpu',recipe='default'):
        self.bundle=Path(bundle).resolve();manifest=json.loads((self.bundle/'ensemble.json').read_text())
        if manifest['classes']!=CLASSES or manifest['leads']!=LEADS or manifest['test_used']:
            raise ValueError('Unexpected final manifest')
        if recipe not in manifest['recipes']:raise ValueError('Unknown recipe')
        self.recipe=manifest['recipes'][recipe];self.seeds=manifest['seeds'];self.device=torch.device(device)
        self.models={};self.normalization={}
        configure_precision();torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        for arm in self.recipe['families']:
            for seed in self.seeds:
                entry=next(e for e in manifest['entries'] if e['arm']==arm and e['seed']==seed)
                path=(self.bundle/entry['checkpoint']).resolve()
                if self.bundle not in path.parents or hashlib.sha256(path.read_bytes()).hexdigest()!=entry['checkpoint_sha256']:
                    raise ValueError('Unsafe path or changed checkpoint')
                state=load_checkpoint(path)
                if state['arm']!=arm or state['seed']!=seed or state['classes']!=CLASSES or state['train_folds']!=manifest['train_folds']:
                    raise ValueError('Wrong checkpoint metadata')
                if arm in self.normalization and self.normalization[arm]!=state['normalization']:
                    raise ValueError('Seed models must share training normalization')
                self.normalization[arm]=state['normalization']
                model=make_model(arm).to(self.device).eval();model.load_state_dict(state['model'])
                self.models[arm,seed]=model

    @torch.inference_mode()
    def predict(self,signals,qrs500,*,leads,units='mV',sampling_rate=100):
        if list(leads)!=LEADS or units!='mV' or sampling_rate!=100:
            raise ValueError('Use the frozen lead order, physical mV, and100 Hz')
        features={}
        for arm in self.recipe['families']:
            batch=input_batch(signals,qrs500,arm,self.normalization[arm])
            batch=batch.to(self.device) if torch.is_tensor(batch) else move_batch(batch,self.device)
            for seed in self.seeds:features[arm,seed]=self.models[arm,seed](batch).sigmoid().cpu().numpy()
        predictions=[]
        for seed in self.seeds:
            p=np.stack([features[a,seed] for a in self.recipe['families']],axis=1)
            predictions.append(combine(p,self.recipe['combiner']))
        p=np.mean(predictions,axis=0)
        return dict(classes=CLASSES,probabilities=p,predicted_labels=p>=np.asarray(self.recipe['combiner']['thresholds']))
