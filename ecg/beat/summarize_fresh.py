"""Summarize fresh paired seeds without averaging model probabilities."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
from ecg.beat.cache import ROOT,CLASSES
from ecg.beat.analysis import load_exports
from ecg.beat.reproduce_study import seed_patient_bootstrap,METRICS
from ecg.beat.summarize_study import checkpoint_stem,validate_run
from ecg.beat.audit_study import audit
from ecg.beat.repeat_fresh import study_spec,SEEDS
from ecg.paths import output_dir


def summarize(folder,data,study='noise'):
    names,keys,_,protocol=study_spec(study);candidate=keys[1]
    record=json.loads((folder/'reproduction.json').read_text())
    if (record['protocol']!=protocol or record.get('study')!=study or record['seeds']!=list(SEEDS) or not record['all_fresh']
            or record['validation_fold']!=8 or len(record['bridge'])!=2
            or not all(all(row[k] for k in ('state_equal','history_equal','predictions_bytes_equal')) for row in record['bridge'])):
        raise ValueError('Wrong fresh-seed design or failed seed42 bridge')
    rows,initial,predictions,classes=[],[],[],[];reference=None
    for seed in SEEDS:
        part=folder/f'seed{seed}';environment=json.loads((part/'environment.json').read_text())
        if environment['git_commit']!=record['source_commit'] or environment['seed']!=seed:
            raise ValueError('Fresh pairs must use the same source commit and their declared seed')
        stems={k:checkpoint_stem(n,study,seed) for k,n in zip(keys,names)}
        metadata,_,_,frames,runs=load_exports(part,data,stems,validation_fold=8)
        ids=frames['control'].index;y=frames['control'][['true_'+c for c in CLASSES]].to_numpy();patients=metadata.loc[ids].patient_id.to_numpy()
        if reference is None:reference=(ids,y,patients,runs['control'])
        if not ids.equals(reference[0]) or not np.array_equal(y,reference[1]) or not np.array_equal(patients,reference[2]):
            raise ValueError('Seed cohorts differ')
        for name,key in zip(names,keys):
            validate_run(runs[key],name,study,seed)
            for field in ('normalization','qrs_cache_sha256','qrs_manifest','num_workers','cpu_threads','device','torch_version'):
                if runs[key][field]!=reference[3][field]:raise ValueError('Seed environment differs: '+field)
        if runs['control']['initial_state_sha256']!=runs[candidate]['initial_state_sha256']:
            raise ValueError('Arms have unmatched initial tensors')
        initial.append(runs['control']['initial_state_sha256'])
        table=pd.read_csv(part/'comparison.csv').set_index('model');row=dict(seed=seed,retrained=True,independent_new_seed=seed!=42)
        for metric in METRICS:
            for key in keys:row[key+'_'+metric]=float(table.loc[key,metric])
            row['delta_'+metric]=row[candidate+'_'+metric]-row['control_'+metric]
        for key in keys:
            for metric in ('best_epoch','epochs_run','training_seconds'):row[key+'_'+metric]=float(table.loc[key,metric])
            for metric in ('macro_auroc','macro_ap','fmax'):
                if abs(table.loc[key,metric]-runs[key]['validation'][metric])>1e-9:raise ValueError('Stale comparison table')
        rows.append(row);classes.append(pd.read_csv(part/'per_class.csv').assign(seed=seed))
        predictions.append(np.stack([frames[k][['p_'+c for c in CLASSES]].to_numpy() for k in keys]))
    if len(set(initial))!=3:raise ValueError('Seeds did not change initialization')
    table=pd.DataFrame(rows);table.to_csv(folder/'per_seed.csv',index=False)
    summary=[]
    for metric in METRICS:
        values=table['delta_'+metric]
        summary.append(dict(metric=metric,control_mean=table['control_'+metric].mean(),candidate_mean=table[candidate+'_'+metric].mean(),
                            mean_delta=values.mean(),seed_sd=values.std(ddof=1),positive_seeds=int((values>0).sum()),
                            new_seeds_mean_delta=values.iloc[1:].mean()))
    pd.DataFrame(summary).to_csv(folder/'delta_summary.csv',index=False)
    pd.concat(classes).to_csv(folder/'per_class_seeds.csv',index=False)
    intervals=seed_patient_bootstrap(y,np.stack(predictions),patients)
    intervals.to_csv(folder/'bootstrap.csv',index=False)
    checks={metric:bool(table['delta_'+metric].mean()>0 and (table['delta_'+metric]>0).sum()>=2) for metric in ('macro_auroc','macro_ap')}
    decision=dict(consistent_small_candidate=all(checks.values()),checks=checks,
                  new_confirmation_or_combination_started=False,
                  caveat='Seed42 motivated selection; its exact rerun is counted once. Three-seed bootstrap is exploratory.')
    (folder/'decision.json').write_text(json.dumps(decision,indent=2))
    print(table.to_string(index=False));print(pd.DataFrame(summary).to_string(index=False));print(intervals.to_string(index=False))


def main(study='noise'):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--checkpoint-dir',type=Path,required=True)
    parser.add_argument('--data-dir',type=Path,default=ROOT/'data/ptb-xl/1.0.3')
    parser.add_argument('--replay',action='store_true');args=parser.parse_args()
    if args.replay:
        for seed in SEEDS:
            audit(args.checkpoint_dir/f'seed{seed}',study,seed,
                  output_dir(study)/args.checkpoint_dir.name/f'seed{seed}')
    else:summarize(args.checkpoint_dir,args.data_dir,study)


if __name__=='__main__':main()
