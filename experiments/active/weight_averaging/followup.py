"""Fixed fold-9 confirmation, then internal three-seed EMA decay sensitivity."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from ecg.beat.analysis import load_exports, robustness_bootstrap, OFFSETS
from ecg.beat.cache import ROOT, CLASSES
from ecg.beat.repeat_study import SEEDS
from ecg.beat.reproduce_study import seed_patient_bootstrap, METRICS
from ecg.beat.summarize_study import checkpoint_stem, validate_run
from ecg.paths import experiment_dir, output_dir
from experiments.active.weight_averaging.model import MODEL_NAMES, DECAY_MODEL_NAMES, DECAYS

ARMS=dict(zip(('control','ema','ema09','ema0999'),DECAY_MODEL_NAMES))


def read_shifted(part, stems, ids, y):
    shifted={};counts=None
    for key,stem in stems.items():
        shifted[key]={}
        for offset in OFFSETS:
            frame=pd.read_csv(part/(stem+'_alignment')/f'offset_{offset:+d}ms.csv').set_index('ecg_id')
            if not frame.index.is_unique or set(frame.index)!=set(ids):raise ValueError('Alignment record mismatch')
            frame=frame.loc[ids]
            if not np.array_equal(frame[['true_'+c for c in CLASSES]],y):raise ValueError('Alignment label mismatch')
            if counts is None:counts=frame.n_beats.to_numpy()
            if not np.array_equal(counts,frame.n_beats):raise ValueError('Alignment token mismatch')
            p=frame[['p_'+c for c in CLASSES]].to_numpy()
            if not np.isfinite(p).all() or ((p<0)|(p>1)).any():raise ValueError('Invalid alignment probabilities')
            shifted[key][offset]=p
    return shifted


def analyze(folder, data_dir):
    rows,robust,predictions,classes=[],[],{},[]
    reference=None
    initial=[]
    for seed in SEEDS:
        part=folder/'decay'/f'seed{seed}'
        stems={key:checkpoint_stem(name,'ema',seed) for key,name in ARMS.items()}
        metadata,_,_,frames,runs=load_exports(part,data_dir,stems,validation_fold=8)
        ids=frames['control'].index
        y=frames['control'][['true_'+c for c in CLASSES]].to_numpy()
        patients=metadata.loc[ids].patient_id.to_numpy()
        if reference is None:
            reference=(ids,y,patients,runs['control'])
        if not ids.equals(reference[0]) or not np.array_equal(y,reference[1]) or not np.array_equal(patients,reference[2]):
            raise ValueError('Different validation records across decay seeds')
        initial.append(runs['control']['initial_state_sha256'])
        for key,name in ARMS.items():
            run=runs[key]
            validate_run(run,name,'ema',seed)
            for field in ('normalization','qrs_cache_sha256','qrs_manifest','num_workers','cpu_threads','device','torch_version'):
                if run[field]!=reference[3][field]:raise ValueError(f'Unmatched {field}')
            for field in ('initial_state_sha256','online_final_state_sha256','training_seconds','ema_updates','steps_per_epoch'):
                if run[field]!=runs['control'][field]:raise ValueError(f'Different decay trajectory: {field}')
            shared_fields=('epoch','train_loss','train_bce','train_js','online_val_loss','ema_val_loss','decay_val_losses')
            if any([h[f] for h in run['history']]!=[h[f] for h in runs['control']['history']] for f in shared_fields):
                raise ValueError('Different histories within decay seed')
            predictions.setdefault(key,[]).append(frames[key][['p_'+c for c in CLASSES]].to_numpy())
        shifted=read_shifted(part,stems,ids,y)
        table=pd.read_csv(part/'comparison.csv')
        for row in table.to_dict('records'):
            run=runs[row['model']]
            decay=DECAYS.get(ARMS[row['model']])
            row.update(seed=seed,decay=decay,best_at_budget_boundary=run['best_epoch']==len(run['history']),
                       half_life_steps=np.log(.5)/np.log(decay) if decay else np.nan,
                       first_update_weight_at_best=decay**(run['best_epoch']*run['steps_per_epoch']-1) if decay else np.nan)
            rows.append(row)
        classes.append(pd.read_csv(part/'per_class.csv').assign(seed=seed))
        for candidate,control in (('ema','control'),('ema09','ema'),('ema0999','ema')):
            result=robustness_bootstrap(y,{'control':shifted[control],'multi':shifted[candidate]},patients)
            robust.append(result.assign(seed=seed,contrast=f'{candidate} minus {control}'))
    if len(set(initial))!=3:raise ValueError('Seed initializations must differ')
    table=pd.DataFrame(rows)
    table.to_csv(folder/'decay_per_seed.csv',index=False)
    pd.concat(classes).to_csv(folder/'decay_per_class.csv',index=False)
    pd.concat(robust).to_csv(folder/'decay_robustness.csv',index=False)
    summaries=[]
    for key in ARMS:
        for metric in METRICS:
            v=table.query('model==@key')[metric]
            summaries.append(dict(model=key,metric=metric,mean=v.mean(),seed_sd=v.std(ddof=1)))
    pd.DataFrame(summaries).to_csv(folder/'decay_model_summary.csv',index=False)
    deltas,intervals=[],[]
    for candidate in ('ema09','ema0999'):
        pairs=np.stack([np.stack((a,b)) for a,b in zip(predictions['ema'],predictions[candidate])])
        intervals.append(seed_patient_bootstrap(y,pairs,patients).assign(contrast=f'{candidate} minus ema'))
        for metric in METRICS:
            values=table.query('model==@candidate').set_index('seed')[metric]-table.query("model=='ema'").set_index('seed')[metric]
            deltas.append(dict(contrast=f'{candidate} minus ema',metric=metric,mean_delta=values.mean(),
                               seed_sd=values.std(ddof=1),positive_seeds=int((values>0).sum())))
    pd.concat(intervals).to_csv(folder/'decay_bootstrap.csv',index=False)
    pd.DataFrame(deltas).to_csv(folder/'decay_deltas.csv',index=False)
    # Confirmation uses only the pre-selected 0.99, never the best decay on fold 9.
    part=folder/'confirmation'
    stems={key:checkpoint_stem(name,'ema') for key,name in zip(('control','ema'),MODEL_NAMES)}
    metadata,_,_,frames,runs=load_exports(part,data_dir,stems,validation_fold=9)
    for key,name in zip(stems,MODEL_NAMES):
        validate_run(runs[key],name,'ema')
        if runs[key]['averaging']['validation_fold']!=9 or 'comparison_decays' in runs[key]['averaging']:
            raise ValueError('Confirmation must use fixed 0.99 on fold 9')
        for field in ('initial_state_sha256','online_final_state_sha256','training_seconds','ema_updates','steps_per_epoch'):
            if runs[key][field]!=runs['control'][field]:raise ValueError(f'Different confirmation trajectory: {field}')
    ids=frames['control'].index;y=frames['control'][['true_'+c for c in CLASSES]].to_numpy()
    shifted=read_shifted(part,stems,ids,y)
    confirmation=robustness_bootstrap(y,{'control':shifted['control'],'multi':shifted['ema']},metadata.loc[ids].patient_id.to_numpy())
    confirmation.to_csv(folder/'confirmation_robustness.csv',index=False)
    paired=pd.read_csv(part/'paired_deltas.csv').set_index('metric')
    checks=dict(auroc_ci_above_zero=bool(paired.loc['macro_auroc','ci95_low']>0),
                ap_nonnegative=bool(paired.loc['macro_ap','delta']>=0),
                no_class_entire_ci_below_zero=bool((paired.loc[[f'{c}_auroc' for c in CLASSES],'ci95_high']>=0).all()),
                worst_offset_not_entirely_below_zero=bool(confirmation.set_index('metric').loc['worst_offset_auroc','ci95_high']>=0))
    decision=dict(confirmation_supported=all(checks.values()),checks=checks,
                  selected_decay=.99,decay_selection_on_fold9=False,
                  new_training_trajectories=4,shared_training_seconds=float(table.query("model=='control'").training_seconds.sum()+runs['control']['training_seconds']))
    (folder/'followup_decision.json').write_text(json.dumps(decision,indent=2))
    plot(folder,table)
    print(pd.DataFrame(summaries).to_string(index=False));print(pd.DataFrame(deltas).to_string(index=False));print(json.dumps(decision,indent=2))


def plot(folder,table):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(12,3.8))
    order=['control','ema09','ema','ema0999']
    for ax,metric in zip(axes,('macro_auroc','macro_ap','worst_offset_auroc')):
        for seed in SEEDS:
            part=table.query('seed==@seed').set_index('model').loc[order]
            ax.plot(range(4),part[metric],marker='o',alpha=.5,label=f'seed {seed}')
        means=table.groupby('model')[metric].mean().loc[order]
        ax.plot(range(4),means,'k--',linewidth=2,label='mean')
        ax.set(xticks=range(4),xticklabels=['online','0.9','0.99','0.999'],title=metric,xlabel='EMA decay, fold 8')
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=8);fig.tight_layout();fig.savefig(folder/'decay_comparison.png',dpi=180);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=ROOT/'data/ptb-xl/1.0.3')
    parser.add_argument('--cache-dir',type=Path,default=ROOT/'data/cache')
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--num-workers',type=int,default=2)
    parser.add_argument('--analyze-only',action='store_true')
    parser.add_argument('--replay',action='store_true',help='Local checkpoint replay only; preserve remote statistics')
    args=parser.parse_args();folder=args.output_dir.resolve()
    if args.replay:
        from ecg.beat.audit_study import audit
        out=output_dir('ema')/folder.name
        audit(folder/'confirmation','ema',42,out/'confirmation',replay_only=True)
        for seed in SEEDS:
            audit(folder/'decay'/f'seed{seed}','ema',seed,out/'decay'/f'seed{seed}',decay_study=True,replay_only=True)
        return
    if not args.analyze_only:
        record=dict(protocol='ema_confirmation9_decay8_v1',confirmation=dict(validation_fold=9,seed=42,decay=.99),
                    decay_study=dict(validation_fold=8,seeds=list(SEEDS),decays=sorted(DECAYS.values())),fold10_used=False)
        folder.mkdir(parents=True,exist_ok=True)
        if (folder/'followup.json').exists() and json.loads((folder/'followup.json').read_text())!=record:
            raise ValueError('Follow-up protocol changed; use a new output folder')
        (folder/'followup.json').write_text(json.dumps(record,indent=2))
        for fold,seed,part,decay_study in [(9,42,folder/'confirmation',False)]+[(8,s,folder/'decay'/f'seed{s}',True) for s in SEEDS]:
            print(f'Follow-up: fold {fold}, seed {seed}, decay study {decay_study}',flush=True)
            command=[sys.executable,'-u',str(experiment_dir('ema')/'run.py'),'--data-dir',str(args.data_dir),
                     '--cache-dir',str(args.cache_dir),'--output-dir',str(part),'--num-workers',str(args.num_workers),
                     '--validation-fold',str(fold),'--seed',str(seed)]
            subprocess.run(command+(['--decay-study'] if decay_study else []),check=True,cwd=ROOT)
    analyze(folder,args.data_dir)


if __name__=='__main__':main()
