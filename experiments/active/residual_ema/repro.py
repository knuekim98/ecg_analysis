"""Paired seed/patient uncertainty for the fixed residual × EMA factorial."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from ecg.beat.analysis import load_exports
from ecg.beat.cache import ROOT, CLASSES
from ecg.beat.repeat_study import SEEDS,file_hashes
from ecg.beat.reproduce_study import seed_patient_bootstrap, METRICS
from ecg.beat.summarize_study import checkpoint_stem, validate_run
from experiments.active.residual_ema.model import MODEL_NAMES, KEYS
from experiments.active.residual_ema.repeat import PROTOCOL

CONTRASTS=(('affine','control'),('gelu','control'),('affine_ema','ema'),('gelu_ema','ema'))


def summarize(folder,data):
    provenance=json.loads((folder/'reproduction.json').read_text())
    if provenance['protocol']!=PROTOCOL or provenance['seeds']!=list(SEEDS) or provenance['validation_fold']!=8:
        raise ValueError('Wrong factorial reproduction design')
    if file_hashes(folder/'seed42')!=provenance['reference_files']:raise ValueError('Reference changed')
    reference=None;predictions={k:[] for k in KEYS};tables=[];initial=[]
    for seed in SEEDS:
        part=folder/f'seed{seed}'
        stems={k:checkpoint_stem(n,'combo',seed) for k,n in zip(KEYS,MODEL_NAMES)}
        metadata,_,_,frames,runs=load_exports(part,data,stems,validation_fold=8)
        ids=frames['control'].index;y=frames['control'][['true_'+c for c in CLASSES]].to_numpy()
        patients=metadata.loc[ids].patient_id.to_numpy()
        if reference is None:reference=(ids,y,patients,runs['control'])
        if not ids.equals(reference[0]) or not np.array_equal(y,reference[1]) or not np.array_equal(patients,reference[2]):
            raise ValueError('Different validation cohort')
        for key,name in zip(KEYS,MODEL_NAMES):
            validate_run(runs[key],name,'combo',seed)
            for field in ('normalization','qrs_cache_sha256','qrs_manifest','num_workers','cpu_threads','device','torch_version'):
                if runs[key][field]!=reference[3][field]:raise ValueError('Unmatched environment: '+field)
            if runs[key]['shared_initial_state_sha256']!=runs['control']['shared_initial_state_sha256']:
                raise ValueError('Unmatched base initialization')
            predictions[key].append(frames[key][['p_'+c for c in CLASSES]].to_numpy())
        for online,ema in zip(KEYS[::2],KEYS[1::2]):
            for field in ('initial_state_sha256','online_final_state_sha256','ema_updates','steps_per_epoch','training_seconds'):
                if runs[online][field]!=runs[ema][field]:raise ValueError('Different online/EMA trajectory')
        initial.append(runs['control']['shared_initial_state_sha256'])
        comparison=pd.read_csv(part/'comparison.csv').set_index('model').loc[list(KEYS)].reset_index()
        for key in KEYS:
            for metric in ('macro_auroc','macro_ap','fmax'):
                actual=comparison.set_index('model').loc[key,metric]
                if not np.isclose(actual,runs[key]['validation'][metric],rtol=0,atol=1e-7):raise ValueError('Stale comparison')
        tables.append(comparison.assign(seed=seed,reused=seed==42))
    if len(set(initial))!=3:raise ValueError('Seeds did not change initialization')
    table=pd.concat(tables,ignore_index=True);table.to_csv(folder/'per_seed.csv',index=False)
    table.groupby('model')[list(METRICS)].agg(['mean','std']).to_csv(folder/'model_summary.csv')
    deltas,intervals=[],[]
    for candidate,control in CONTRASTS:
        for seed in SEEDS:
            rows=table.query('seed==@seed').set_index('model')
            deltas.append(dict(contrast=f'{candidate} minus {control}',seed=seed,
                **{m:rows.loc[candidate,m]-rows.loc[control,m] for m in METRICS}))
        p=np.stack([np.stack([predictions[control][i],predictions[candidate][i]]) for i in range(3)])
        result=seed_patient_bootstrap(y,p,patients)
        result.insert(0,'contrast',f'{candidate} minus {control}');intervals.append(result)
    pd.DataFrame(deltas).to_csv(folder/'delta_per_seed.csv',index=False)
    pd.concat(intervals).to_csv(folder/'bootstrap.csv',index=False)
    (folder/'cost.json').write_text(json.dumps(dict(new_training_paths=6,reused_paths=3,
        new_training_seconds=float(table.query('seed!=42 and model in ["control","affine","gelu"]').training_seconds.sum()),
        interpretation='Means of separate seeds, not an ensemble. Seed42 selected this follow-up; exploratory intervals.'),indent=2))
    print(table[['seed','model',*METRICS]].to_string(index=False));print(pd.concat(intervals).to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint-dir',type=Path,required=True)
    parser.add_argument('--data-dir',type=Path,default=ROOT/'data/ptb-xl/1.0.3')
    args=parser.parse_args();summarize(args.checkpoint_dir,args.data_dir)
