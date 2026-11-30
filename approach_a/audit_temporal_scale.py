"""Read-only audit of uploaded fold-9 temporal-scale results; no model fitting."""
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
from tqdm.auto import tqdm

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from approach_a.analyze_complementarity import load_exports
from approach_a.cache import ROOT, CLASSES, PEAK_FILE
from approach_a.check_alignment import predict
from approach_a.preprocessing import build_dataloaders
from approach_a.summarize_temporal_scale import summarize
from approach_a.temporal_scale import MODEL_NAMES, TemporalScaleModel

OFFSETS=(-40,-20,0,20,40)


def robustness_bootstrap(y, predictions, patients, repetitions=500):
    """Paired patients across both models AND offsets, including within-model drops."""
    _,group=np.unique(patients,return_inverse=True)
    members=[np.flatnonzero(group==i) for i in range(group.max()+1)]
    def statistics(index):
        values=[]
        for name in ('control','multi'):
            auc=np.array([roc_auc_score(y[index],predictions[name][o][index],average='macro')
                          for o in OFFSETS])
            values.append([auc.min(),auc[[0,1,3,4]].mean(),auc[2]-auc.min()])
        return np.asarray(values)[1]-np.asarray(values)[0]
    estimate=statistics(np.arange(len(y)))
    rng=np.random.default_rng(42)
    samples=[]
    for _ in tqdm(range(repetitions),desc='Robustness paired patients',mininterval=1):
        index=np.concatenate([members[i] for i in rng.integers(0,len(members),len(members))])
        if all(len(np.unique(y[index,k]))==2 for k in range(5)):
            samples.append(statistics(index))
    low,high=np.quantile(samples,[.025,.975],axis=0)
    return pd.DataFrame([dict(metric=metric,delta=estimate[k],ci95_low=low[k],ci95_high=high[k],
                              replicates=len(samples)) for k,metric in enumerate(
        ('worst_offset_auroc','mean_nonzero_offset_auroc','matched_zero_to_worst_drop'))])


def main():
    folder=ROOT/'checkpoints/approach_a/temporal_scale_colab'
    output=ROOT/'research/approach_a_temporal_scale'
    data,cache=ROOT/'data/ptb-xl/1.0.3',ROOT/'data/cache'
    summarize(folder,data,output_dir=output)
    stems={key:f'scale_{name}_qrs-v1_seed42' for key,name in zip(('control','multi'),MODEL_NAMES)}
    metadata,_,_,frames,runs=load_exports(folder,data,stems)
    ids=frames['control'].index
    y=frames['control'][['true_'+c for c in CLASSES]].to_numpy()
    torch.set_num_threads(4)
    loaders=None
    replay,rows,classes,histories=[],[],[],[]
    predictions={key:{} for key in stems}
    counts=None
    for key,stem in stems.items():
        path=folder/(stem+'.pt')
        state=torch.load(path,map_location='cpu')
        run=runs[key]
        if {k:v for k,v in state.items() if k!='model'} != {k:v for k,v in run.items() if k!='validation'}:
            raise ValueError('Checkpoint metadata differs from run.json')
        sha=hashlib.sha256(path.read_bytes()).hexdigest()
        alignment_dir=folder/(stem+'_alignment')
        info=json.loads((alignment_dir/'summary.json').read_text())
        if info['checkpoint_sha256']!=sha or info['split']!='fold9' or info['records']!=len(ids):
            raise ValueError('Alignment checkpoint/split mismatch')
        if hashlib.sha256((cache/PEAK_FILE).read_bytes()).hexdigest()!=state['qrs_cache_sha256']:
            raise ValueError('QRS cache mismatch')
        if loaders is None:
            loaders,label_order,manifest=build_dataloaders(data,cache,batch_size=128,
                normalization=state['normalization'],num_workers=0)
        if state['classes']!=label_order or state['qrs_manifest']!=manifest:
            raise ValueError('Checkpoint input configuration mismatch')
        model=TemporalScaleModel(state['model_name']).eval()
        model.load_state_dict(state['model'],strict=True)
        p,actual_y,actual_ids,actual_counts=predict(model,loaders['val'],torch.device('cpu'),f'Replay {key}')
        if actual_ids!=list(ids) or not np.array_equal(y,actual_y) or not np.array_equal(frames[key].n_beats,actual_counts):
            raise ValueError('Replay records, labels or tokens differ')
        error=float(np.max(np.abs(p-frames[key][['p_'+c for c in CLASSES]].to_numpy())))
        if error>2e-5:
            raise ValueError(f'Checkpoint replay error: {error}')
        equal=None
        if key=='control':
            archived=torch.load(folder.parent/'a_beat-class-attention-jitter_qrs-v1_seed42.pt',map_location='cpu')
            equal=all(torch.equal(v,archived['model'][k]) for k,v in state['model'].items())
        replay.append(dict(model=key,max_probability_error=error,checkpoint_sha256=sha,
                           control_equals_archived_weights=equal))
        histories.extend(dict(model=key,**h) for h in run['history'])
        saved=pd.read_csv(alignment_dir/'comparison.csv').query("condition == 'matched_tokens'").set_index('offset_ms')
        for offset in OFFSETS:
            f=pd.read_csv(alignment_dir/f'offset_{offset:+d}ms.csv').set_index('ecg_id')
            if not f.index.is_unique or set(f.index)!=set(ids):
                raise ValueError('Alignment IDs differ')
            f=f.loc[ids]
            if not np.array_equal(f[['true_'+c for c in CLASSES]],y):
                raise ValueError('Alignment labels differ')
            if counts is None:
                counts=f.n_beats.to_numpy()
            if not np.array_equal(counts,f.n_beats):
                raise ValueError('Offsets/models must use identical token counts')
            q=f[['p_'+c for c in CLASSES]].to_numpy()
            if not np.isfinite(q).all() or ((q<0)|(q>1)).any():
                raise ValueError('Invalid probabilities')
            auc=roc_auc_score(y,q,average=None)
            ap=average_precision_score(y,q,average='macro')
            if not np.allclose([auc.mean(),ap],saved.loc[offset,['macro_auroc','macro_ap']].to_numpy(float),atol=1e-7,rtol=0):
                raise ValueError('Alignment metric mismatch')
            predictions[key][offset]=q
            rows.append(dict(model=key,offset_ms=offset,tokens=int(counts.sum()),macro_auroc=auc.mean(),macro_ap=ap))
            classes.extend(dict(model=key,offset_ms=offset,label=c,auroc=auc[k]) for k,c in enumerate(CLASSES))
    alignment=pd.DataFrame(rows)
    robust=[]
    for key in stems:
        part=alignment.query('model == @key').set_index('offset_ms')
        worst=part.macro_auroc.idxmin()
        robust.append(dict(model=key,matched_zero_auroc=part.loc[0,'macro_auroc'],worst_offset_ms=int(worst),
            worst_auroc=part.loc[worst,'macro_auroc'],mean_shift_auroc=part.drop(0).macro_auroc.mean(),
            zero_to_worst_drop=part.loc[0,'macro_auroc']-part.loc[worst,'macro_auroc']))
    bootstrap=robustness_bootstrap(y,predictions,metadata.loc[ids].patient_id.to_numpy())
    for name,frame in [('alignment',alignment),('alignment_classes',pd.DataFrame(classes)),
                       ('history',pd.DataFrame(histories)),('robustness',pd.DataFrame(robust)),
                       ('robustness_paired_deltas',bootstrap)]:
        frame.to_csv(output/(name+'.csv'),index=False)
    (output/'replay.json').write_text(json.dumps(dict(records=len(ids),patients=int(metadata.loc[ids].patient_id.nunique()),
        matched_tokens=int(counts.sum()),checks=replay,
        note='500 paired patient replicates; conditional on selected checkpoints; no seed/selection uncertainty'),indent=2))
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    colors={'control':'#1764ab','multi':'#d65a31'}
    per_class=pd.read_csv(output/'per_class.csv')
    for key in stems:
        h=pd.DataFrame(runs[key]['history'])
        axes[0].plot(h.epoch,h.val_loss,color=colors[key],label=f'{key} val')
        axes[0].plot(h.epoch,h.train_loss,color=colors[key],ls='--',alpha=.6,label=f'{key} train')
        a=alignment.query('model == @key')
        axes[1].plot(a.offset_ms,a.macro_auroc,'o-',color=colors[key],label=key)
        c=per_class.query('model == @key')
        axes[2].plot(c['class'],c.auroc,'o-',color=colors[key],label=key)
    for ax,title in zip(axes,['Training / validation BCE','Matched-token shift AUROC','Original-window class AUROC']):
        ax.set_title(title);ax.grid(alpha=.2);ax.legend(fontsize=8)
    axes[0].set_xlabel('Epoch');axes[1].set_xlabel('Crop offset (ms)')
    fig.tight_layout();fig.savefig(output/'temporal_scale.png',dpi=180);plt.close(fig)
    print(pd.DataFrame(robust).to_string(index=False))
    print(bootstrap.to_string(index=False))
    print(json.dumps(replay,indent=2))


if __name__=='__main__':
    main()
