"""Paired fold9 uncertainty, class/subgroup checks, cost and figures for frozen decisions."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from ecg.beat.cache import ROOT,CLASSES,PEAK_FILE,read_metadata
from experiments.active.candidate_finalization.analyze import vector,METRICS
from experiments.active.ensemble_selection.screen import metrics
from experiments.active.ensemble_selection.metrics import sample_fmax

HERE=Path(__file__).resolve().parent


def paired_interval(y,control,candidate,patients,repetitions=1000):
    _,group=np.unique(patients,return_inverse=True)
    members=[np.flatnonzero(group==i) for i in range(group.max()+1)]
    def score(labels,p):
        # Optional middle axis holds reused cyclic seed pairs, not independent fits.
        return vector(labels,p) if p.ndim==2 else np.mean([vector(labels,p[:,i]) for i in range(p.shape[1])],axis=0)
    observed=score(y,candidate)-score(y,control);rng=np.random.default_rng(42);samples=[]
    for _ in tqdm(range(repetitions),desc='Paired patients',mininterval=1):
        ix=np.concatenate([members[g] for g in rng.integers(0,len(members),len(members))])
        if any(len(np.unique(y[ix,c]))!=2 for c in range(5)):continue
        samples.append(score(y[ix],candidate[ix])-score(y[ix],control[ix]))
    if len(samples)<repetitions*.9:raise ValueError('Too many invalid bootstrap draws')
    low,high=np.quantile(samples,[.025,.975],axis=0)
    return pd.DataFrame([dict(metric=m,delta=float(observed[i]),ci95_low=float(low[i]),ci95_high=float(high[i]),replicates=len(samples)) for i,m in enumerate(METRICS)])


def main():
    decision=json.loads((HERE/'OOF_DECISION.json').read_text());final=json.loads((HERE/'FINAL_RECIPE.json').read_text())
    out=ROOT/'outputs/active/ensemble_selection'/Path(decision['evidence_bundle']).name
    saved=np.load(out/'confirmation_predictions.npz');y=saved['y'];patients=saved['patient_id'];ids=saved['ecg_id']
    names=[c['name'] for c in decision['candidates']];reference=saved['ema_reference__clean'];intervals=[]
    for name in names:
        if name!='ema_reference':intervals.append(paired_interval(y,reference,saved[name+'__clean'],patients).assign(candidate=name,control='ema_reference'))
    table=HERE/'tables'
    boot=pd.concat(intervals,ignore_index=True) if intervals else pd.DataFrame(columns=['candidate','control','metric','delta','ci95_low','ci95_high','replicates'])
    boot.to_csv(table/'confirmation_bootstrap.csv',index=False)
    base_reference=np.mean([saved[f'base_base_seed{s}'] for s in final['seeds']],axis=0)
    paired_interval(y,base_reference,saved[final['selected']+'__clean'],patients).assign(
        candidate=final['selected'],control='original_A_3seed').to_csv(table/'confirmation_vs_base.csv',index=False)
    per_seed=pd.read_csv(table/'confirmation_seeds.csv');seed_summary=[]
    ref=per_seed.loc[per_seed.name.eq('ema_reference')].set_index('seed')
    for name,group in per_seed.groupby('name',sort=False):
        group=group.set_index('seed').loc[ref.index]
        for metric in ('macro_auroc','macro_ap'):
            delta=group[metric]-ref[metric]
            seed_summary.append(dict(name=name,metric=metric,mean=group[metric].mean(),sd=group[metric].std(),
                mean_delta_vs_ema=delta.mean(),min_delta=delta.min(),max_delta=delta.max(),positive_seeds=int((delta>0).sum()),seeds=len(delta)))
    pd.DataFrame(seed_summary).to_csv(table/'confirmation_seed_summary.csv',index=False)
    seeds=final['seeds'];same=np.stack([(saved[f'base_ema_seed{s}']+saved[f'base_ema_seed{seeds[(i+1)%len(seeds)]}'])/2 for i,s in enumerate(seeds)],axis=1)
    matched=[];pair_rows=[]
    for arm in decision['families']:
        if arm=='ema':continue
        different=np.stack([(saved[f'base_ema_seed{s}']+saved[f'base_{arm}_seed{s}'])/2 for s in seeds],axis=1)
        matched.append(paired_interval(y,same,different,patients).assign(candidate='EMA+'+arm,control='EMA_two_seed_cyclic_pairs'))
        for i,seed in enumerate(seeds):
            ref_score=metrics(y,same[:,i]);candidate_score=metrics(y,different[:,i])
            pair_rows.append(dict(arm=arm,seed=seed,**candidate_score,delta_auroc=candidate_score['macro_auroc']-ref_score['macro_auroc'],delta_ap=candidate_score['macro_ap']-ref_score['macro_ap']))
    pd.concat(matched,ignore_index=True).to_csv(table/'confirmation_cost_matched_intervals.csv',index=False)
    pd.DataFrame(pair_rows).to_csv(table/'confirmation_cost_matched_pairs.csv',index=False)
    conditions=pd.read_csv(table/'confirmation_conditions.csv');robustness=conditions.pivot(index='name',columns='condition',values='macro_auroc')
    offsets=[c for c in robustness if c.startswith('offset')]
    robustness['worst_offset_auroc']=robustness[offsets].min(axis=1)
    robustness['matched_offset_drop']=robustness['offset+0ms']-robustness['worst_offset_auroc']
    for condition in ('gaussian_0.02mv','wander_0.05mv'):robustness[condition+'_drop']=robustness['cpu_clean']-robustness[condition]
    robustness.to_csv(table/'confirmation_robustness.csv')
    audits=pd.DataFrame(json.loads((table/'confirmation_audit.json').read_text()));cost=[]
    for item in decision['candidates']:
        keep=audits.arm.isin(item['recipe']['families'])
        cost.append(dict(name=item['name'],forwards=int(keep.sum()),estimated_gpu_ms_per_ecg=float(audits.loc[keep,'gpu_seconds'].sum()*1000/len(y)),
                         estimated_cpu_ms_per_ecg=float(audits.loc[keep,'cpu_seconds'].sum()*1000/len(y))))
    pd.DataFrame(cost).to_csv(table/'confirmation_cost.csv',index=False)
    baselines=[];correlations=[]
    for arm in decision['families']+['base']:
        p=np.mean([saved[f'base_{arm}_seed{s}'] for s in final['seeds']],axis=0)
        baselines.append(dict(arm=arm,**metrics(y,p),**sample_fmax(y,p)))
        if arm!='ema':
            for i,c in enumerate(CLASSES):correlations.append(dict(arm=arm,diagnostic=c,residual_correlation=float(np.corrcoef(p[:,i]-y[:,i],reference[:,i]-y[:,i])[0,1])))
    pd.DataFrame(baselines).to_csv(table/'confirmation_family_means.csv',index=False)
    pd.DataFrame(correlations).to_csv(table/'confirmation_correlations.csv',index=False)
    _,frame,truth=read_metadata(ROOT/'data/ptb-xl/1.0.3');positions=frame.index.get_indexer(ids)
    np.testing.assert_array_equal(truth[positions],y);frame=frame.loc[ids]
    if not frame.strat_fold.eq(9).all():raise ValueError('Summary must use fold9')
    peaks=json.loads((ROOT/'data/cache'/PEAK_FILE).read_text())['records']
    groups={'sex_code0':frame.sex.eq(0).to_numpy(),'sex_code1':frame.sex.eq(1).to_numpy(),
            'age_under65':frame.age.lt(65).to_numpy(),'age_65plus':frame.age.ge(65).to_numpy(),
            'qrs_consensus':np.array([peaks[str(i)]['source']=='consensus' for i in ids]),
            'qrs_other':np.array([peaks[str(i)]['source']!='consensus' for i in ids])}
    subgroups=[]
    for label,keep in groups.items():
        valid=keep.sum()>=50 and all(y[keep,i].sum()>=5 and (1-y[keep,i]).sum()>=5 for i in range(5))
        for name in dict.fromkeys([final['selected'],'ema_reference']):
            subgroups.append(dict(group=label,name=name,records=int(keep.sum()),patients=int(len(np.unique(patients[keep]))),
                                 sufficient_for_descriptive_auc=bool(valid),**(metrics(y[keep],saved[name+'__clean'][keep]) if valid else {})))
    pd.DataFrame(subgroups).to_csv(table/'confirmation_subgroups.csv',index=False)
    states=json.loads((table/'oof_meta_states.json').read_text());weights=[]
    for name,item in states.items():
        for fold,state in enumerate(item['meta_folds']):
            feature_names=item['recipe']['families']
            if 'weights' in state:w=np.asarray(state['weights']);kind='convex_probability'
            elif 'coef' in state:
                if state['method']=='stacking_crossclass':
                    w=np.asarray(state['coef'])/np.asarray(state['scale']).reshape(-1,1)
                    feature_names=[a+':logit_'+c for a in feature_names for c in CLASSES]
                else:w=np.asarray(state['coef'])/np.asarray(state['scale'])
                kind='logit_coefficient'
            else:continue
            for j,arm in enumerate(feature_names):
                for c,label in enumerate(CLASSES):weights.append(dict(recipe=name,meta_fold=fold,arm=arm,diagnostic=label,kind=kind,weight=w[j,c]))
    pd.DataFrame(weights).to_csv(table/'oof_weight_stability.csv',index=False)
    plot()


def plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    table=HERE/'tables';figures=HERE/'figures';figures.mkdir(exist_ok=True)
    oof=pd.read_csv(table/'oof_metrics.csv');confirm=pd.read_csv(table/'confirmation_metrics.csv')
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for _,row in oof.loc[~oof.name.str.contains('_sensitivity_')].iterrows():
        axes[0].scatter(row.n_families,row.mean_fold_auroc,color='#245c86' if row.eligible else '#aaaaaa',s=30)
        if row['name'] in confirm.name.tolist():axes[0].annotate(row['name'],(row.n_families,row.mean_fold_auroc),fontsize=8,xytext=(4,4),textcoords='offset points')
    axes[0].set(title='OOF1-8 development',xlabel='Model families',ylabel='Mean of eight fold macro-AUROCs',xticks=[1,2,3,4])
    for i,row in enumerate(confirm.itertuples()):
        axes[1].scatter(row.macro_auroc,i,color='#245c86');axes[1].annotate(f'{row.macro_auroc:.5f}',(row.macro_auroc,i),xytext=(5,5),textcoords='offset points',fontsize=9)
    axes[1].set_yticks(range(len(confirm)),confirm.name.tolist());axes[1].set(title='Fold9: frozen candidates',xlabel='Macro-AUROC (3-seed probability average)')
    for ax in axes:ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(figures/'selection_and_confirmation.png',dpi=180);plt.close(fig)
    if (table/'confirmation_bootstrap.csv').exists():
        boot=pd.read_csv(table/'confirmation_bootstrap.csv')
        if 'metric' in boot and len(boot):
            fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True)
            for ax,metric in zip(axes,('macro_auroc','macro_ap')):
                part=boot.loc[boot.metric.eq(metric)]
                for i,row in enumerate(part.itertuples()):
                    ax.plot([row.ci95_low,row.ci95_high],[i,i],color='#668399');ax.plot(row.delta,i,'o',color='#245c86')
                ax.set_yticks(range(len(part)),part.candidate.tolist());ax.axvline(0,color='gray',ls='--');ax.set_title(metric);ax.set_xlabel('Difference vs EMA3-seed')
            fig.suptitle('Fold9 paired-patient intervals; validation selection, not test')
            fig.tight_layout();fig.savefig(figures/'confirmation_intervals.png',dpi=180);plt.close(fig)


if __name__=='__main__':main()
