"""Post-result amplitude-stratified error audit; no new model fit or ensemble."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import sosfiltfilt
from scipy.stats import spearmanr
from tqdm.auto import tqdm
from ecg.beat.cache import ROOT,CLASSES
from ecg.beat.analysis import binary_scores
from experiments.active.external_pretraining.run import cohort
from experiments.active.external_pretraining.data import HIGH,LOW,preprocess
from experiments.active.input_resolution.prepare import validate_cache,FILES,sha256


def analyze(folder,anchor):
    run=json.loads((folder/'run.json').read_text())
    info=validate_cache(ROOT/'data/cache',ROOT/'data/ptb-xl/1.0.3',verify_bytes=True)
    if info!=run['input_cache']:raise ValueError('Different waveform cache')
    frame,y,train,val=cohort(ROOT/'data/ptb-xl/1.0.3',info)
    raw=np.load(ROOT/'data/cache'/FILES['high'],mmap_mode='r');amplitude=[]
    for wave in tqdm(raw,desc='Filtered amplitude before external normalization',mininterval=1):
        cropped=np.asarray(wave[:,125:2375],dtype=np.float64)
        filtered=sosfiltfilt(LOW,sosfiltfilt(HIGH,cropped,axis=-1),axis=-1)
        amplitude.append(float(filtered.std()))
    amplitude=np.asarray(amplitude);limits=np.quantile(amplitude[train],[.25,.75])
    strata=np.searchsorted(limits,amplitude[val],side='right');names=('low','middle','high')
    ids=frame.index[val];labels=y[val];predictions={}
    sources=dict(external=folder/'pretrained_validation_predictions.csv',beat=anchor/'pool_beat-pool-control_qrs-v1_seed42_validation/validation_predictions.csv')
    for model,path in sources.items():
        pred=pd.read_csv(path).set_index('ecg_id')
        if not np.array_equal(pred.index,ids) or not np.array_equal(pred[['true_'+c for c in CLASSES]],labels):raise ValueError('Different cohort/labels')
        predictions[model]=pred[['p_'+c for c in CLASSES]].to_numpy()
    rows=[];correlation=[]
    for c,diagnostic in enumerate(CLASSES):
        a,b=predictions['beat'][:,c],predictions['external'][:,c]
        correlation.append(dict(diagnostic=diagnostic,score_spearman=float(spearmanr(a,b)[0])))
        for group,name in enumerate(names):
            selected=strata==group
            for model,p in predictions.items():
                scores=binary_scores(labels[selected,c],p[selected,c]);positive=selected&(labels[:,c]==1)
                rows.append(dict(model=model,stratum=name,diagnostic=diagnostic,
                                 median_positive_probability=float(np.median(p[positive,c])) if positive.any() else np.nan,
                                 **scores))
    out=ROOT/'outputs/active/external_pretraining'/folder.name/'errors';out.mkdir(parents=True,exist_ok=True)
    table=pd.DataFrame(rows);table.to_csv(out/'amplitude_strata.csv',index=False);pd.DataFrame(correlation).to_csv(out/'score_correlation.csv',index=False)
    scale_errors=[]
    for index in np.flatnonzero(val)[:16]:
        for factor in (.5,2.):scale_errors.append(float(np.max(np.abs(preprocess(raw[index]*factor)-preprocess(raw[index])))))
    evidence=dict(protocol='posthoc_external_amplitude_audit_v1',split='fold8',train_quartiles_mv=limits.tolist(),
                  training_records=int(train.sum()),validation_records=int(val.sum()),patient_count=int(frame.loc[val].patient_id.nunique()),
                  sources={k:dict(path=str(v.relative_to(ROOT)),sha256=sha256(v)) for k,v in sources.items()},
                  probe_run_sha256=sha256(folder/'run.json'),scaling_check_records=frame.index[np.flatnonzero(val)[:16]].tolist(),
                  scale_factors=[.5,2.],max_preprocessed_scaling_error=max(scale_errors),
                  new_model_fit=False,ensemble=False,interpretation='Posthoc descriptive strata, not a causal test or subgroup-matched populations.')
    (out/'verification.json').write_text(json.dumps(evidence,indent=2))
    fig,axes=plt.subplots(1,2,figsize=(10,3.5));hyp=table.query("diagnostic=='HYP'")
    for ax,metric,title in zip(axes,('auroc','median_positive_probability'),('HYP AUROC','HYP-positive median probability')):
        for model in ('beat','external'):
            part=hyp.query('model==@model').set_index('stratum').loc[list(names)]
            ax.plot(names,part[metric],marker='o',label=model)
        ax.set_title(title);ax.set_xlabel('Train-defined global amplitude stratum');ax.grid(alpha=.2);ax.legend()
    fig.tight_layout();fig.savefig(out/'hyp_amplitude.png',dpi=160);plt.close(fig)
    print(json.dumps(evidence,indent=2));print(hyp.to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--checkpoint-dir',type=Path,required=True)
    parser.add_argument('--anchor-dir',type=Path,default=ROOT/'checkpoints/active/pooling_shrinkage/20261201T062423Z')
    args=parser.parse_args();analyze(args.checkpoint_dir.resolve(),args.anchor_dir.resolve())
