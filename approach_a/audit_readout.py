"""Verify uploaded readout weights/predictions and bootstrap fold-9 robustness."""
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

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from approach_a.analyze_complementarity import load_exports, paired_deltas
from approach_a.audit_temporal_scale import robustness_bootstrap, OFFSETS
from approach_a.cache import ROOT, CLASSES, PEAK_FILE
from approach_a.check_alignment import predict
from approach_a.preprocessing import build_dataloaders
from approach_a.readout import ReadoutModel, MODEL_NAMES
from approach_a.summarize_consistency import validate_run, checkpoint_stem


def main():
    folder=ROOT/'checkpoints/approach_a/readout_colab'
    output=ROOT/'research/approach_a_readout';output.mkdir(parents=True,exist_ok=True)
    data,cache=ROOT/'data/ptb-xl/1.0.3',ROOT/'data/cache'
    stems={k:checkpoint_stem(n,'readout') for k,n in zip(('control','coarse'),MODEL_NAMES)}
    metadata,_,_,frames,runs=load_exports(folder,data,stems)
    ids=frames['control'].index
    y=frames['control'][['true_'+c for c in CLASSES]].to_numpy()
    predictions={k:f[['p_'+c for c in CLASSES]].to_numpy() for k,f in frames.items()}
    patients=metadata.loc[ids].patient_id.to_numpy()
    delta=paired_deltas(y,predictions,patients,contrasts=[('coarse','control')])
    saved=pd.read_csv(folder/'paired_deltas.csv')
    for field in ('delta','ci95_low','ci95_high'):
        np.testing.assert_allclose(saved[field],delta[field],atol=1e-12)
    delta.to_csv(output/'paired_deltas.csv',index=False)
    torch.set_num_threads(4)
    loaders=None;replay=[];shifted={};counts=None
    previous=torch.load(ROOT/'checkpoints/approach_a/consistency_colab/consistency_beat-two-view-js_qrs-v1_seed42.pt',map_location='cpu')
    for key,name in zip(stems,MODEL_NAMES):
        run=runs[key];validate_run(run,name,'readout')
        for field in ('shared_initial_state_sha256','num_workers','device','torch_version'):
            if run[field]!=runs['control'][field]: raise ValueError(f'Unmatched {field}')
        path=folder/(stems[key]+'.pt');state=torch.load(path,map_location='cpu')
        if {k:v for k,v in state.items() if k!='model'}!={k:v for k,v in run.items() if k!='validation'}:
            raise ValueError('Checkpoint/run mismatch')
        sha=hashlib.sha256(path.read_bytes()).hexdigest()
        info=json.loads((folder/(stems[key]+'_alignment')/'summary.json').read_text())
        if info['checkpoint_sha256']!=sha or info['split']!='fold9' or info['records']!=len(ids):
            raise ValueError('Alignment provenance mismatch')
        if hashlib.sha256((cache/PEAK_FILE).read_bytes()).hexdigest()!=run['qrs_cache_sha256']:
            raise ValueError('QRS cache mismatch')
        if key=='control':
            for tensor,value in previous['model'].items():
                torch.testing.assert_close(state['model'][tensor],value,rtol=0,atol=0)
        if loaders is None:
            loaders,classes,manifest=build_dataloaders(data,cache,batch_size=128,normalization=state['normalization'])
        if state['classes']!=classes or state['qrs_manifest']!=manifest: raise ValueError('Input mismatch')
        model=ReadoutModel(name).eval();model.load_state_dict(state['model'],strict=True)
        p,actual_y,actual_ids,n=predict(model,loaders['val'],torch.device('cpu'),f'Replay {key}')
        if list(ids)!=actual_ids or not np.array_equal(y,actual_y) or not np.array_equal(frames[key].n_beats,n):
            raise ValueError('Replay data mismatch')
        error=float(np.max(np.abs(predictions[key]-p)))
        if error>2e-5: raise ValueError(f'Replay error {error}')
        replay.append(dict(model=key,max_probability_error=error,checkpoint_sha256=sha))
        shifted[key]={}
        for offset in OFFSETS:
            f=pd.read_csv(folder/(stems[key]+'_alignment')/f'offset_{offset:+d}ms.csv').set_index('ecg_id')
            if not f.index.is_unique or set(f.index)!=set(ids): raise ValueError('Shift IDs mismatch')
            f=f.loc[ids]
            if not np.array_equal(f[['true_'+c for c in CLASSES]],y): raise ValueError('Shift labels mismatch')
            if counts is None: counts=f.n_beats.to_numpy()
            if not np.array_equal(counts,f.n_beats): raise ValueError('Shift tokens mismatch')
            q=f[['p_'+c for c in CLASSES]].to_numpy()
            if not np.isfinite(q).all() or ((q<0)|(q>1)).any(): raise ValueError('Invalid shift probabilities')
            shifted[key][offset]=q
    robust=robustness_bootstrap(y,{'control':shifted['control'],'multi':shifted['coarse']},patients)
    robust.insert(0,'contrast','coarse minus control')
    robust.to_csv(output/'robustness_paired_deltas.csv',index=False)
    (output/'replay.json').write_text(json.dumps(dict(records=len(ids),patients=len(np.unique(patients)),
        matched_tokens=int(counts.sum()),control_exactly_reproduced_previous_js=True,checks=replay),indent=2))
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    from sklearn.metrics import roc_auc_score
    for key,run in runs.items():
        axes[0].plot(OFFSETS,[roc_auc_score(y,shifted[key][o],average='macro') for o in OFFSETS],'o-',label=key)
        h=pd.DataFrame(run['history'])
        axes[1].plot(h.epoch,h.val_loss,label=f'{key} val')
        axes[1].plot(h.epoch,h.train_bce,'--',label=f'{key} train BCE')
    axes[0].set(title='Readout: matched-token shift',xlabel='Offset (ms)',ylabel='Macro-AUROC')
    axes[1].set(title='Readout: BCE',xlabel='Epoch',ylabel='BCE')
    for ax in axes: ax.grid(alpha=.2);ax.legend()
    fig.tight_layout();fig.savefig(output/'readout.png',dpi=180);plt.close(fig)
    print(delta.to_string(index=False));print(robust.to_string(index=False));print(json.dumps(replay,indent=2))


if __name__=='__main__':
    main()
