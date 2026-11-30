"""Audit uploaded consistency results and the archived one-view reference; no fitting."""
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from ecg.beat.analysis import load_exports, paired_deltas
from ecg.beat.analysis import robustness_bootstrap, OFFSETS
from ecg.beat.cache import ROOT, CLASSES, PEAK_FILE
from ecg.beat.check_alignment import predict
from ecg.beat.consistency import ConsistencyModel, MODEL_NAMES
from ecg.beat.preprocessing import build_dataloaders
from ecg.beat.summarize_study import validate_run, checkpoint_stem


def main():
    folder=ROOT/'checkpoints/reference/crop_consistency'
    output=ROOT/'outputs/reference/crop_consistency';output.mkdir(parents=True,exist_ok=True)
    data,cache=ROOT/'data/ptb-xl/1.0.3',ROOT/'data/cache'
    stems={k:checkpoint_stem(n) for k,n in zip(('control','js'),MODEL_NAMES)}
    metadata,_,_,frames,runs=load_exports(folder,data,stems)
    legacy_stem='a_beat-class-attention-jitter_qrs-v1_seed42'
    legacy_folder=ROOT/'checkpoints/reference/beat_models'
    _,_,_,old_frames,old_runs=load_exports(legacy_folder,data,{'one_view':legacy_stem})
    ids=frames['control'].index
    y=frames['control'][['true_'+c for c in CLASSES]].to_numpy()
    for field in ('classes','seed','normalization','qrs_manifest','qrs_cache_sha256','batch_size','lr','weight_decay'):
        if runs['control'][field]!=old_runs['one_view'][field]:
            raise ValueError(f'Historical reference differs: {field}')
    frames={**old_frames,**frames};all_runs={**old_runs,**runs}
    predictions={key:f[['p_'+c for c in CLASSES]].to_numpy() for key,f in frames.items()}
    delta=paired_deltas(y,predictions,metadata.loc[ids].patient_id.to_numpy(),
        contrasts=[('control','one_view'),('js','one_view'),('js','control')])
    delta.to_csv(output/'paired_deltas.csv',index=False)
    torch.set_num_threads(4)
    loaders=None;replay=[];histories=[]
    for key,name in zip(('control','js'),MODEL_NAMES):
        run=runs[key];validate_run(run,name)
        for field in ('initial_state_sha256','num_workers','device','torch_version'):
            if run[field]!=runs['control'][field]:
                raise ValueError(f'Unmatched {field}')
        path=folder/(stems[key]+'.pt')
        state=torch.load(path,map_location='cpu')
        if {k:v for k,v in state.items() if k!='model'}!={k:v for k,v in run.items() if k!='validation'}:
            raise ValueError('Checkpoint and run metadata differ')
        sha=hashlib.sha256(path.read_bytes()).hexdigest()
        info=json.loads((folder/(stems[key]+'_alignment')/'summary.json').read_text())
        if info['checkpoint_sha256']!=sha or info['split']!='fold9' or info['records']!=len(ids):
            raise ValueError('Alignment provenance mismatch')
        if hashlib.sha256((cache/PEAK_FILE).read_bytes()).hexdigest()!=run['qrs_cache_sha256']:
            raise ValueError('QRS cache mismatch')
        if loaders is None:
            loaders,classes,manifest=build_dataloaders(data,cache,batch_size=128,normalization=state['normalization'])
        if state['classes']!=classes or state['qrs_manifest']!=manifest:
            raise ValueError('Input configuration mismatch')
        model=ConsistencyModel(name).eval();model.load_state_dict(state['model'],strict=True)
        p,actual_y,actual_ids,counts=predict(model,loaders['val'],torch.device('cpu'),f'Replay {key}')
        if list(ids)!=actual_ids or not np.array_equal(y,actual_y) or not np.array_equal(frames[key].n_beats,counts):
            raise ValueError('Replay data mismatch')
        error=float(np.max(np.abs(predictions[key]-p)))
        if error>2e-5: raise ValueError(f'Replay error {error}')
        replay.append(dict(model=key,max_probability_error=error,checkpoint_sha256=sha))
        histories.extend(dict(model=key,**h) for h in run['history'])
    alignment=[];shifted={};matched_counts=None
    locations={'one_view':(legacy_folder,legacy_stem),**{k:(folder,s) for k,s in stems.items()}}
    for key,(directory,stem) in locations.items():
        shifted[key]={}
        for offset in OFFSETS:
            f=pd.read_csv(directory/(stem+'_alignment')/f'offset_{offset:+d}ms.csv').set_index('ecg_id')
            if not f.index.is_unique or set(f.index)!=set(ids): raise ValueError('Shift IDs differ')
            f=f.loc[ids]
            if not np.array_equal(f[['true_'+c for c in CLASSES]],y): raise ValueError('Shift labels differ')
            if matched_counts is None: matched_counts=f.n_beats.to_numpy()
            if not np.array_equal(matched_counts,f.n_beats): raise ValueError('Shift tokens differ')
            p=f[['p_'+c for c in CLASSES]].to_numpy()
            if not np.isfinite(p).all() or ((p<0)|(p>1)).any(): raise ValueError('Invalid probabilities')
            shifted[key][offset]=p
            alignment.append(dict(model=key,offset_ms=offset,macro_auroc=roc_auc_score(y,p,average='macro'),
                                  macro_ap=average_precision_score(y,p,average='macro')))
    alignment=pd.DataFrame(alignment)
    robust=robustness_bootstrap(y,{'control':shifted['control'],'multi':shifted['js']},
                                metadata.loc[ids].patient_id.to_numpy())
    robust.insert(0,'contrast','js minus control')
    robust.to_csv(output/'robustness_paired_deltas.csv',index=False)
    rows=[]
    for key,run in all_runs.items():
        part=alignment.query('model == @key').set_index('offset_ms')
        rows.append(dict(model=key,**run['validation'],worst_auroc=part.macro_auroc.min(),
            mean_shift_auroc=part.drop(0).macro_auroc.mean(),zero_to_worst_drop=part.loc[0,'macro_auroc']-part.macro_auroc.min()))
    pd.DataFrame(rows).to_csv(output/'comparison.csv',index=False)
    alignment.to_csv(output/'alignment.csv',index=False)
    pd.DataFrame(histories).to_csv(output/'history.csv',index=False)
    (output/'replay.json').write_text(json.dumps(dict(records=len(ids),patients=int(metadata.loc[ids].patient_id.nunique()),
        matched_tokens=int(matched_counts.sum()),checks=replay,
        note='500 paired patient replicates; no seed/model-selection uncertainty. Historical comparison changes view count, offset sharing and BN updates together.'),indent=2))
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for key in locations:
        part=alignment.query('model == @key')
        axes[0].plot(part.offset_ms,part.macro_auroc,'o-',label=key)
    for key,run in runs.items():
        h=pd.DataFrame(run['history'])
        axes[1].plot(h.epoch,h.val_loss,label=f'{key} val')
        axes[1].plot(h.epoch,h.train_bce,'--',label=f'{key} train BCE')
    axes[0].set(title='Matched-token shift AUROC',xlabel='Crop offset (ms)',ylabel='Macro-AUROC')
    axes[1].set(title='Consistency study BCE',xlabel='Epoch',ylabel='BCE')
    for ax in axes: ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(output/'consistency.png',dpi=180);plt.close(fig)
    print(pd.DataFrame(rows).to_string(index=False))
    print(delta.query("metric in ['macro_auroc','macro_ap']").to_string(index=False))
    print(robust.to_string(index=False));print(json.dumps(replay,indent=2))


if __name__=='__main__':
    main()
