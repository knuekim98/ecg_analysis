"""Fixed three-crop probability averaging, using verified fold-8 factorial exports."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from ecg.beat.analysis import load_exports, paired_deltas, robustness_bootstrap, OFFSETS
from ecg.beat.cache import ROOT, CLASSES
from ecg.beat.evaluate import score_predictions
from ecg.beat.summarize_study import checkpoint_stem, validate_run
from experiments.active.residual_ema.model import MODEL_NAMES, KEYS

CENTERS=(-20,0,20)


def draw(output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    table=pd.read_csv(output/'comparison.csv')
    delta=pd.read_csv(output/'paired_deltas.csv')
    fig,axes=plt.subplots(1,2,figsize=(12,4.2))
    for mode,label in [('zero_shift','Single crop'),('average_shift','3-crop average')]:
        rows=table[(table.model=='ema') & (table['mode']==mode)].sort_values('offset_ms')
        axes[0].plot(rows.offset_ms,rows.macro_auroc,'o-',label=label)
    axes[0].set(xlabel='Center offset (ms)',ylabel='Macro-AUROC',title='Primary model: linear EMA .99')
    axes[0].legend();axes[0].grid(alpha=.2)
    axes[0].set_xticks(CENTERS)
    rows=delta[delta.metric=='macro_auroc'].reset_index(drop=True)
    for i,row in rows.iterrows():
        axes[1].hlines(i,row.ci95_low,row.ci95_high,color='tab:blue')
        axes[1].plot(row.delta,i,'o',color='tab:blue')
    axes[1].axvline(0,color='black',linestyle='--',linewidth=.8)
    axes[1].set(yticks=range(len(KEYS)),yticklabels=KEYS,xlabel='Average minus matched zero, AUROC',
                title='Original center: patient 95% intervals')
    axes[1].invert_yaxis();axes[1].grid(axis='x',alpha=.2)
    axes[1].xaxis.set_major_locator(MaxNLocator(nbins=4))
    fig.tight_layout();fig.savefig(output/'comparison.png',dpi=180,bbox_inches='tight');plt.close(fig)


def crop_average(predictions):
    if set(predictions)!=set(OFFSETS):
        raise ValueError('Need all five fixed matched offsets')
    shapes={p.shape for p in predictions.values()}
    if len(shapes)!=1 or any(not np.isfinite(p).all() or ((p<0)|(p>1)).any() for p in predictions.values()):
        raise ValueError('Invalid aligned probabilities')
    return {center:np.mean([predictions[center+d] for d in CENTERS],axis=0) for center in CENTERS}


def analyze(folder,data,output):
    stems={key:checkpoint_stem(name,'combo') for key,name in zip(KEYS,MODEL_NAMES)}
    metadata,_,_,frames,runs=load_exports(folder,data,stems,validation_fold=8)
    ids=frames['control'].index
    y=frames['control'][['true_'+c for c in CLASSES]].to_numpy()
    patients=metadata.loc[ids].patient_id.to_numpy()
    scores,robust,predictions,provenance=[],[],{},{}
    counts=None
    for key,name in zip(KEYS,MODEL_NAMES):
        validate_run(runs[key],name,'combo')
        directory=folder/(stems[key]+'_alignment')
        info=json.loads((directory/'summary.json').read_text())
        checkpoint=folder/(stems[key]+'.pt')
        sha=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if info['checkpoint_sha256']!=sha or info['split']!='fold8' or info['records']!=len(ids):
            raise ValueError('Alignment checkpoint/split mismatch')
        shifted={};hashes={}
        for offset in OFFSETS:
            path=directory/f'offset_{offset:+d}ms.csv'
            table=pd.read_csv(path).set_index('ecg_id')
            if not table.index.is_unique or set(table.index)!=set(ids):raise ValueError('Record mismatch')
            table=table.loc[ids]
            if not np.array_equal(table[['true_'+c for c in CLASSES]],y):raise ValueError('Label mismatch')
            if counts is None:counts=table.n_beats.to_numpy()
            if not np.array_equal(counts,table.n_beats):raise ValueError('Token mismatch')
            shifted[offset]=table[['p_'+c for c in CLASSES]].to_numpy()
            hashes[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
        averaged=crop_average(shifted)
        predictions[key+'_zero']=shifted[0]
        predictions[key+'_average']=averaged[0]
        for mode,p in [('original',frames[key][['p_'+c for c in CLASSES]].to_numpy()),
                       ('matched_zero',shifted[0]),('average',averaged[0])]:
            scores.append(dict(model=key,mode=mode,**score_predictions(y,p)))
        for center in CENTERS:
            for mode,p in [('zero',shifted[center]),('average',averaged[center])]:
                scores.append(dict(model=key,mode=mode+'_shift',offset_ms=center,
                                   macro_auroc=roc_auc_score(y,p,average='macro')))
        delta=robustness_bootstrap(y,{'control':shifted,'multi':averaged},patients,offsets=CENTERS)
        delta.insert(0,'model',key);robust.append(delta)
        provenance[key]=dict(checkpoint_sha256=sha,alignment_files=hashes)
    output.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(scores).to_csv(output/'comparison.csv',index=False)
    pd.concat(robust).to_csv(output/'robustness_paired_deltas.csv',index=False)
    paired_deltas(y,predictions,patients,contrasts=[(k+'_average',k+'_zero') for k in KEYS]).to_csv(output/'paired_deltas.csv',index=False)
    (output/'provenance.json').write_text(json.dumps(dict(protocol='fixed_3crop_internal8_v1',fold=8,seed=42,
        primary='ema_average minus ema_zero macro_auroc',views=list(CENTERS),robustness_centers=list(CENTERS),
        records=len(ids),patients=len(np.unique(patients)),matched_tokens=int(counts.sum()),sources=provenance),indent=2))
    draw(output)
    print(pd.DataFrame(scores).query("mode in ['original','matched_zero','average']").to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint-dir',type=Path,required=True)
    parser.add_argument('--data-dir',type=Path,default=ROOT/'data/ptb-xl/1.0.3')
    parser.add_argument('--output-dir',type=Path,default=ROOT/'outputs/active/crop_average')
    args=parser.parse_args()
    analyze(args.checkpoint_dir,args.data_dir,args.output_dir/args.checkpoint_dir.name)
