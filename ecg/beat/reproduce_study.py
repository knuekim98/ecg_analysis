"""Compare fixed study arms across three paired seeds, without ensembling."""
import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ecg.beat.analysis import load_exports
from ecg.beat.cache import ROOT, CLASSES
from ecg.beat.summarize_study import checkpoint_stem, validate_run
from ecg.paths import output_dir
from experiments.active.ranking_loss.model import MODEL_NAMES
from ecg.beat.repeat_study import SEEDS, file_hashes

METRICS = ('macro_auroc', 'macro_ap', 'validation_bce', 'worst_offset_auroc', 'fmax')


def seed_patient_bootstrap(y, predictions, patients, repetitions=1000):
    """Average per-seed paired metric deltas, using common patients across all arms/seeds."""
    predictions=np.asarray(predictions)
    if predictions.ndim!=4 or predictions.shape[1:]!=(2,*y.shape) or len(patients)!=len(y):
        raise ValueError('Expected [seeds, 2 arms, records, classes] predictions')
    _,groups=np.unique(patients,return_inverse=True)
    members=[np.flatnonzero(groups==k) for k in range(groups.max()+1)]
    metrics=(roc_auc_score,average_precision_score)
    def deltas(index):
        return np.array([[metric(y[index],arms[1][index],average='macro')
                         -metric(y[index],arms[0][index],average='macro') for metric in metrics]
                         for arms in predictions])
    estimate=deltas(np.arange(len(y))).mean(axis=0)
    rng=np.random.default_rng(42)
    conditional,joint=[],[]
    for _ in tqdm(range(repetitions),desc='Paired seeds and patients',mininterval=1):
        index=np.concatenate([members[k] for k in rng.integers(0,len(members),len(members))])
        if any(len(np.unique(y[index,k]))<2 for k in range(y.shape[1])):
            continue
        values=deltas(index)
        conditional.append(values.mean(axis=0))
        selected=rng.integers(0,len(predictions),len(predictions))
        joint.append(values[selected].mean(axis=0))
    if len(joint)<2:
        raise ValueError('Too few valid bootstrap replicates')
    rows=[]
    for kind,samples in (('patients_fixed_seeds',conditional),('patients_and_seeds',joint)):
        low,high=np.quantile(samples,[.025,.975],axis=0)
        rows.extend(dict(uncertainty=kind,metric=name,delta=estimate[k],ci95_low=low[k],ci95_high=high[k],
                         replicates=len(samples)) for k,name in enumerate(('macro_auroc','macro_ap')))
    return pd.DataFrame(rows)


def summarize(folder, data_dir, study='rank'):
    names,candidate=MODEL_NAMES,'ranking'
    if study=='ema':
        from experiments.active.weight_averaging.model import MODEL_NAMES as names
        candidate='ema'
    arms=('control',candidate)
    folder=Path(folder)
    provenance=json.loads((folder/'reproduction.json').read_text())
    protocol=('ranking' if study=='rank' else 'ema')+'_repro_42_43_44_v1'
    if provenance['seeds']!=list(SEEDS) or provenance['validation_fold']!=8 or provenance['protocol']!=protocol:
        raise ValueError('Wrong reproduction design')
    if file_hashes(folder/'seed42')!=provenance['reference_files']:
        raise ValueError('Reused seed42 files changed')
    rows,classes,predictions,intervals,hashes=[],[],[],[],[]
    reference=None
    for seed in SEEDS:
        part=folder/f'seed{seed}'
        stems={key:checkpoint_stem(name,study,seed) for key,name in zip(arms,names)}
        metadata,_,_,frames,runs=load_exports(part,data_dir,stems,validation_fold=8)
        ids=frames['control'].index
        y=frames['control'][['true_'+c for c in CLASSES]].to_numpy()
        patients=metadata.loc[ids].patient_id.to_numpy()
        if reference is None:
            reference=(ids,y,patients,runs['control'])
        if not ids.equals(reference[0]) or not np.array_equal(y,reference[1]) or not np.array_equal(patients,reference[2]):
            raise ValueError('Seeds must use the same validation records/patients/labels')
        for key,name in zip(stems,names):
            run=runs[key]
            validate_run(run,name,study,seed)
            for field in ('normalization','qrs_cache_sha256','qrs_manifest','num_workers','cpu_threads','device','torch_version'):
                if run[field]!=reference[3][field]:
                    raise ValueError(f'Unmatched seed environment: {field}')
        if runs['control']['initial_state_sha256']!=runs[candidate]['initial_state_sha256']:
            raise ValueError('Unmatched initialization within seed')
        if study=='ema':
            for field in ('online_final_state_sha256','ema_updates','steps_per_epoch','training_seconds'):
                if runs['control'][field]!=runs[candidate][field]:
                    raise ValueError(f'EMA does not share the online trajectory: {field}')
            for field in ('epoch','train_loss','train_bce','train_js','online_val_loss','ema_val_loss'):
                if [h[field] for h in runs['control']['history']]!=[h[field] for h in runs[candidate]['history']]:
                    raise ValueError('Online and EMA histories differ')
        hashes.append(runs['control']['initial_state_sha256'])
        comparison=pd.read_csv(part/'comparison.csv').set_index('model')
        row=dict(seed=seed,reused=seed==42)
        for metric in METRICS:
            for arm in stems:
                row[f'{arm}_{metric}']=comparison.loc[arm,metric]
            row[f'delta_{metric}']=row[f'{candidate}_{metric}']-row[f'control_{metric}']
        for arm in stems:
            for key in ('best_epoch','epochs_run','training_seconds'):
                row[f'{arm}_{key}']=comparison.loc[arm,key]
        if study=='ema':
            row['shared_training_seconds']=runs['control']['training_seconds']
            row['ema_best_at_budget_boundary']=runs[candidate]['best_epoch']==len(runs[candidate]['history'])
        rows.append(row)
        predictions.append(np.stack([frames[arm][['p_'+c for c in CLASSES]].to_numpy() for arm in stems]))
        classes.append(pd.read_csv(part/'per_class.csv').assign(seed=seed))
        intervals.append(pd.read_csv(part/'paired_deltas.csv').assign(seed=seed))
    if len(set(hashes))!=len(SEEDS):
        raise ValueError('Different seeds unexpectedly have identical initial states')
    table=pd.DataFrame(rows)
    table.to_csv(folder/'per_seed.csv',index=False)
    model_rows,delta_rows=[],[]
    for metric in METRICS:
        for arm in arms:
            values=table[f'{arm}_{metric}']
            model_rows.append(dict(model=arm,metric=metric,mean=values.mean(),seed_sd=values.std(ddof=1)))
        values=table[f'delta_{metric}']
        delta_rows.append(dict(metric=metric,mean_delta=values.mean(),seed_sd=values.std(ddof=1),
                               min_delta=values.min(),max_delta=values.max(),positive_seeds=int((values>0).sum()),
                               new_seeds_mean_delta=values.iloc[1:].mean()))
    pd.DataFrame(model_rows).to_csv(folder/'model_summary.csv',index=False)
    pd.DataFrame(delta_rows).to_csv(folder/'delta_summary.csv',index=False)
    pd.concat(classes).to_csv(folder/'per_class_seeds.csv',index=False)
    interval=pd.concat(intervals)
    interval.to_csv(folder/'paired_deltas_seeds.csv',index=False)
    bootstrap=seed_patient_bootstrap(y,np.stack(predictions),patients)
    bootstrap.to_csv(folder/'bootstrap.csv',index=False)
    joint=bootstrap.query("uncertainty=='patients_and_seeds'").set_index('metric')
    checks=dict(all_seeds_auroc_positive=bool((table.delta_macro_auroc>0).all()),
                mean_ap_nonnegative=bool(table.delta_macro_ap.mean()>=0),
                at_least_two_seeds_ap_nonnegative=bool((table.delta_macro_ap>=0).sum()>=2),
                joint_auroc_ci_above_zero=bool(joint.loc['macro_auroc','ci95_low']>0),
                mean_worst_offset_nonnegative=bool(table.delta_worst_offset_auroc.mean()>=0),
                at_least_two_seeds_worst_offset_nonnegative=bool((table.delta_worst_offset_auroc>=0).sum()>=2))
    decision=dict(continue_to_confirmation=all(checks.values()),checks=checks,
                  records=len(y),patients=len(np.unique(patients)),seeds=list(SEEDS),
                  interpretation='Exploratory three-seed check; seed42 motivated selection. No ensemble or independent test.')
    (folder/'decision.json').write_text(json.dumps(decision,indent=2),encoding='utf-8')
    fig,axes=plt.subplots(1,2,figsize=(11,3.8))
    for ax,metric in zip(axes,('macro_auroc','macro_ap')):
        selected=interval.query('metric==@metric').sort_values('seed')
        selected=pd.concat([selected,joint.loc[[metric]].reset_index()],ignore_index=True)
        for i,row in selected.iterrows():
            color='#1f77b4' if i==3 else '#666666'
            ax.hlines(i,row.ci95_low,row.ci95_high,color=color,linewidth=2)
            ax.plot(row.delta,i,'o',color=color)
        ax.axvline(0,color='black',linewidth=.8,linestyle='--')
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.set(yticks=range(4),yticklabels=['seed 42 (reused)','seed 43','seed 44','mean (seed + patient)'],
               title=metric,xlabel=f'{candidate.upper()} minus control, fold 8')
        ax.invert_yaxis();ax.grid(axis='x',alpha=.2)
    fig.tight_layout();fig.savefig(folder/'seed_comparison.png',dpi=180);plt.close(fig)
    print(table.to_string(index=False));print(pd.DataFrame(delta_rows).to_string(index=False))
    print(bootstrap.to_string(index=False));print(json.dumps(decision,indent=2))


def main(study='rank'):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint-dir',type=Path,required=True)
    parser.add_argument('--data-dir',type=Path,default=ROOT/'data/ptb-xl/1.0.3')
    parser.add_argument('--replay',action='store_true',help='CPU replay/robustness only; preserve aggregated remote results')
    args=parser.parse_args()
    if args.replay:
        from ecg.beat.audit_study import audit
        for seed in SEEDS:
            audit(args.checkpoint_dir/f'seed{seed}',study,seed,
                  output_dir(study)/args.checkpoint_dir.name/f'seed{seed}')
    else:
        summarize(args.checkpoint_dir,args.data_dir,study)


if __name__=='__main__':
    main()
