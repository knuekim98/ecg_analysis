"""Analyze fixed JS errors; descriptive regressions never update an ECG model."""
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from threadpoolctl import threadpool_limits
from tqdm.auto import tqdm

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from ecg.beat.analysis import load_exports, binary_scores
from ecg.beat.cache import CLASSES, PEAK_FILE, load_peak_cache
from ecg.baseline.cache_utils import load_signal_cache
from experiments.reference.quality_morphology.features import waveform_features, assign_bins, WAVE_FEATURES, PRIMARY, ARTIFACTS

OUTPUT=ROOT/'outputs/reference/quality_morphology'
STEM='consistency_beat-two-view-js_qrs-v1_seed42'


def sha(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as source:
        for chunk in iter(lambda:source.read(8*1024*1024),b''):value.update(chunk)
    return value.hexdigest()


def clustered_association(values,loss,nuisance,patients,binary=False):
    """CRV1 interval for one covariate, with patient clusters and fixed nuisances."""
    values=np.asarray(values,dtype=float); loss=np.asarray(loss,dtype=float)
    keep=np.isfinite(values)&np.isfinite(loss)
    x=values[keep]
    if not binary:x=pd.Series(x).rank(method='average',pct=True).to_numpy()*2
    controls=np.asarray(nuisance,dtype=float)[keep]
    residual=x-controls@np.linalg.lstsq(controls,x,rcond=None)[0]
    if np.std(residual)<1e-8:
        return dict(n=int(keep.sum()),patients=len(np.unique(np.asarray(patients)[keep])),effect=np.nan,ci95_low=np.nan,ci95_high=np.nan,p_value=np.nan)
    design=np.column_stack([controls,x])
    groups=np.asarray(patients)[keep]
    fit=sm.OLS(loss[keep],design).fit(cov_type='cluster',cov_kwds=dict(groups=groups,use_correction=True,df_correction=True),use_t=True)
    interval=fit.conf_int()[-1]
    return dict(n=int(keep.sum()),patients=len(np.unique(groups)),effect=float(fit.params[-1]),
                ci95_low=float(interval[0]),ci95_high=float(interval[1]),p_value=float(fit.pvalues[-1]))


def nuisance_design(record,device=False):
    categories=['label_pattern','age_band','sex_group']+(['device_group'] if device else [])
    dummy=pd.get_dummies(record[categories].astype(str),drop_first=True,dtype=float)
    return np.column_stack([np.ones(len(record)),dummy.to_numpy()])


def summarize_groups(record,groups):
    rows=[]
    for attribute,values in groups.items():
        for group in sorted(set(values)):
            part=record.loc[np.asarray(values)==group]
            for c in CLASSES:
                y=part['true_'+c].to_numpy();p=part['p_'+c].to_numpy()
                scores=binary_scores(y,p)
                positive=part.loc[y==1,'bce_'+c];negative=part.loc[y==0,'bce_'+c]
                rows.append(dict(attribute=attribute,group=str(group),**{'class':c},patients=part.patient_id.nunique(),
                    prevalence=float(y.mean()),small_support=min(scores['positive'],scores['n']-scores['positive'])<20,
                    positive_bce=positive.mean(),negative_bce=negative.mean(),
                    balanced_bce=(positive.mean()+negative.mean())/2,
                    positive_score=part.loc[y==1,'p_'+c].median(),negative_score=part.loc[y==0,'p_'+c].median(),**scores))
    return pd.DataFrame(rows)


def main():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    folder=ROOT/'checkpoints/reference/crop_consistency'
    data=ROOT/'data/ptb-xl/1.0.3'; cache=ROOT/'data/cache'
    metadata,frame,labels,exports,runs=load_exports(folder,data,dict(js=STEM))
    pred=exports['js']; run=runs['js']; train=frame.loc[frame.strat_fold.le(8)]
    if set(train.patient_id)&set(metadata.loc[pred.index].patient_id):raise ValueError('Overlapping patients')
    peaks=load_peak_cache(cache/PEAK_FILE,metadata,frame)
    if sha(cache/PEAK_FILE)!=run['qrs_cache_sha256']:raise ValueError('Different QRS cache')
    context=ROOT/'outputs/reference/context_windows'
    context_info=json.loads((context/'provenance.json').read_text())
    if context_info['qrs_cache_sha256']!=run['qrs_cache_sha256']:raise ValueError('Interval/QRS mismatch')
    intervals=pd.read_csv(context/'record_intervals.csv').set_index('ecg_id')
    if not intervals.index.is_unique or set(intervals.index)!=set(pred.index):raise ValueError('Incomplete fold-9 intervals')
    source=dict(signal_manifest=sha(cache/'ptbxl_100hz_raw_mv_v1.json'),qrs=sha(cache/PEAK_FILE),
        feature_code=sha(Path(__file__).with_name('features.py')),metadata=sha(data/'ptbxl_database.csv'))
    feature_path=OUTPUT/'waveform_features.csv'; provenance_path=OUTPUT/'feature_source.json'
    if feature_path.exists() and provenance_path.exists() and json.loads(provenance_path.read_text())==source:
        features=pd.read_csv(feature_path).set_index('ecg_id')
    else:
        signals=load_signal_cache(metadata,100,cache)
        positions=metadata.index.get_indexer(frame.index)
        rows=[]
        for ecg_id,position in tqdm(zip(frame.index,positions),total=len(frame),desc='Waveform features: train + val',mininterval=1):
            r=peaks['records'][str(ecg_id)]
            values=waveform_features(signals[position],r['qrs500'])
            if values['n_complete']!=r['n_complete']:raise ValueError('Token count differs')
            rows.append(dict(ecg_id=ecg_id,strat_fold=int(frame.loc[ecg_id,'strat_fold']),**values))
        features=pd.DataFrame(rows).set_index('ecg_id');features.to_csv(feature_path)
        provenance_path.write_text(json.dumps(source,indent=2))
    if not features.index.is_unique or set(features.index)!=set(frame.index):raise ValueError('Feature cohort mismatch')
    if not np.array_equal(features.loc[frame.index].strat_fold,frame.strat_fold):raise ValueError('Feature split mismatch')
    if not np.array_equal(features.loc[pred.index].n_complete,pred.n_beats):raise ValueError('Prediction/feature tokens differ')
    record=pred.join(features.drop(columns='strat_fold')).join(intervals[['qrs_duration_ms','pr_ms']])
    meta=metadata.loc[record.index]
    record['patient_id']=meta.patient_id
    for name in ARTIFACTS:record[name]=meta[name].fillna('').astype(str).str.strip().ne('').astype(int)
    record['artifact_flag']=record[list(ARTIFACTS)].max(axis=1)
    age=meta.age.clip(upper=90)
    record['age_band']=pd.cut(age,[0,40,60,80,90,np.inf],right=False,labels=['0-39','40-59','60-79','80-89','90+']).astype(str).replace('nan','unknown')
    record['sex_group']=meta.sex.fillna('unknown').astype(str)
    frequent=train.device.value_counts();frequent=set(frequent[frequent>=100].index)
    record['device_group']=meta.device.where(meta.device.isin(frequent),'other_or_unknown')
    y=record[['true_'+c for c in CLASSES]].to_numpy(dtype=int)
    p=record[['p_'+c for c in CLASSES]].to_numpy().clip(1e-7,1-1e-7)
    loss=-(y*np.log(p)+(1-y)*np.log1p(-p))
    for k,c in enumerate(CLASSES):record['bce_'+c]=loss[:,k]
    record['mean_bce']=loss.mean(axis=1)
    record['label_pattern']=[''.join(map(str,row)) for row in y]
    record.to_csv(OUTPUT/'validation_records.csv')

    cutoffs={name:features.loc[train.index,name].quantile([.25,.75]).tolist() for name in (*WAVE_FEATURES,'raw_rms_mv')}
    groups={name:assign_bins(record[name],boundaries) for name,boundaries in cutoffs.items()}
    groups.update(qrs_duration_ms=assign_bins(record.qrs_duration_ms,[100,120]),pr_ms=assign_bins(record.pr_ms,[160,200]))
    groups.update({name:record[name].map({0:'unflagged',1:'flagged'}).to_numpy() for name in (*ARTIFACTS,'artifact_flag')})
    for c in CLASSES:groups[c+'_present']=record['true_'+c].astype(str).to_numpy()
    slices=summarize_groups(record,groups);slices.to_csv(OUTPUT/'slices.csv',index=False)
    associations=[]
    designs=dict(unadjusted=np.ones((len(record),1)),adjusted=nuisance_design(record),device_adjusted=nuisance_design(record,True))
    with threadpool_limits(limits=1):
        for name in tqdm(PRIMARY,desc='Clustered error associations'):
            for adjustment,design in designs.items():
                result=clustered_association(record[name],record.mean_bce,design,record.patient_id,binary=name=='artifact_flag')
                associations.append(dict(feature=name,adjustment=adjustment,**result))
    associations=pd.DataFrame(associations)
    associations['q_bh_primary']=np.nan
    selected=associations.adjustment.eq('adjusted')&associations.p_value.notna()
    associations.loc[selected,'q_bh_primary']=multipletests(associations.loc[selected,'p_value'],method='fdr_bh')[1]
    associations.to_csv(OUTPUT/'associations.csv',index=False)
    # Post-hoc mechanism sensitivity, separate from the eight primary tests.
    controls=['median_rr_ms','rr_cv','n_complete','chest_qrs_ptp_mv','baseline_power_ratio']
    keep=record[controls].notna().all(axis=1)
    extra=record.loc[keep,controls].rank(pct=True).to_numpy()*2
    with threadpool_limits(limits=1):
        sensitivity=clustered_association(record.loc[keep,'beat_residual_ratio'],record.loc[keep,'mean_bce'],
            np.column_stack([designs['device_adjusted'][keep],extra]),record.loc[keep,'patient_id'])
    pd.DataFrame([dict(feature='beat_residual_ratio',additional_controls=','.join(controls),**sensitivity)]).to_csv(OUTPUT/'residual_sensitivity.csv',index=False)
    distribution=[]
    for name in (*PRIMARY,'raw_rms_mv'):
        for split,values in [('train',features.loc[train.index,name] if name in features else None),('val',record[name])]:
            if values is not None:
                distribution.append(dict(feature=name,split=split,n=len(values),available=int(values.notna().sum()),
                    minimum=values.min(),q25=values.quantile(.25),median=values.median(),q75=values.quantile(.75),maximum=values.max()))
    pd.DataFrame(distribution).to_csv(OUTPUT/'distributions.csv',index=False)
    info=dict(split='fold9',records=len(record),patients=record.patient_id.nunique(),train_records=len(train),
        model=run['model_name'],scores=run['validation'],checkpoint_sha256=sha(folder/(STEM+'.pt')),
        predictions_sha256=sha(folder/(STEM+'_validation')/'validation_predictions.csv'),
        analysis_code_sha256=sha(__file__),validation_records_sha256=sha(OUTPUT/'validation_records.csv'),
        intervals_sha256=sha(context/'record_intervals.csv'),inputs=source,train_quartiles=cutoffs,
        primary_features=PRIMARY,primary_outcome='record mean 5-class BCE',
        inference='CRV1 clustered by patient, t(df=patients-1), BH across 8 primary adjusted associations',
        scope='descriptive validation association; no classifier fitting, no causal effect, no fold10',
        posthoc_residual_controls=controls,
        versions=dict(numpy=np.__version__,pandas=pd.__version__,statsmodels=sm.__version__))
    (OUTPUT/'provenance.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    plot(associations,slices)
    print(associations.query("adjustment == 'adjusted'").to_string(index=False))


def plot(associations,slices):
    fig,axes=plt.subplots(1,3,figsize=(15,4.8),gridspec_kw={'width_ratios':[1.6,1,1]})
    a=associations.query("adjustment=='adjusted'").set_index('feature').loc[list(PRIMARY)]
    axes[0].errorbar(a.effect,np.arange(len(a)),xerr=[a.effect-a.ci95_low,a.ci95_high-a.effect],fmt='o',capsize=3)
    names=['Artifact annotation','Low-frequency power','Beat morphology residual','Chest QRS voltage','Median RR','RR variability','Automatic QRS width','Automatic PR interval']
    axes[0].axvline(0,color='grey',lw=1);axes[0].set_yticks(np.arange(len(a)),names)
    axes[0].set(title='Adjusted association with mean BCE',xlabel='Flag 0→1 / 50 percentile increase')
    for ax,feature,c,title in [(axes[1],'chest_qrs_ptp_mv','HYP','HYP-positive voltage groups'),
                               (axes[2],'qrs_duration_ms','CD','CD-positive automatic QRS width')]:
        part=slices[(slices.attribute==feature)&(slices['class']==c)].set_index('group').reindex(['low','middle','high'])
        ax.bar(['low','middle','high'],part.positive_score,color='#487da4')
        for i,row in enumerate(part.itertuples()):
            if np.isfinite(row.positive_score):ax.text(i,row.positive_score+.015,f'n={row.positive}',ha='center',fontsize=8)
            else:ax.text(i,.025,'n=0',ha='center',fontsize=8)
        ax.set(ylim=(0,1.08),ylabel=f'Median p({c}) among true {c}+',title=title)
        if feature=='qrs_duration_ms':ax.set_xticks([0,1,2],['<100','100–<120','≥120']);ax.set_xlabel('Automatic global duration (ms)')
        else:ax.set_xlabel('Train-defined voltage groups')
    for ax in axes:ax.grid(alpha=.2,axis='x' if ax==axes[0] else 'y')
    fig.tight_layout();fig.savefig(OUTPUT/'quality_morphology.png',dpi=180);plt.close(fig)


if __name__=='__main__':main()
