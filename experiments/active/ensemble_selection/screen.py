"""Development8 exploration of frozen predictions; never calls this an independent assessment."""
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from sklearn.metrics import roc_auc_score,average_precision_score
from ecg.beat.cache import ROOT,CLASSES
from experiments.active.ensemble_selection.combine import METHODS,fit,predict,crossfit

HERE=Path(__file__).resolve().parent
ARMS=('base','ema','grid','bigru','noise','detrend','gelu','wander')
SEEDS=(42,43,44)


def metrics(y,p):
    a=roc_auc_score(y,p,average=None);b=average_precision_score(y,p,average=None)
    q=np.clip(p,1e-6,1-1e-6)
    return dict(macro_auroc=float(a.mean()),macro_ap=float(b.mean()),bce=float(-(y*np.log(q)+(1-y)*np.log1p(-q)).mean()),
                brier=float(np.square(p-y).mean()),**{cl+'_auroc':float(a[i]) for i,cl in enumerate(CLASSES)},
                **{cl+'_ap':float(b[i]) for i,cl in enumerate(CLASSES)})


def load():
    frozen=json.loads((HERE.parent/'candidate_finalization/FROZEN_CANDIDATES.json').read_text())
    folder=ROOT/frozen['evidence_bundle'];frame=None;arrays={}
    for arm in ARMS:
        for e in frozen['candidates'][arm]['evidence']:
            path=folder/e['checkpoint']
            if hashlib.sha256(path.read_bytes()).hexdigest()!=e['checkpoint_sha256']:raise ValueError('Frozen checkpoint changed')
            data=pd.read_csv(folder/e['audit']/'clean.csv').set_index('ecg_id')
            if frame is None:frame=data[['patient_id','strat_fold']+['true_'+c for c in CLASSES]]
            pd.testing.assert_frame_equal(data[frame.columns],frame)
            arrays[arm,e['seed']]=data[['p_'+c for c in CLASSES]].to_numpy()
    if not frame.strat_fold.eq(8).all():raise ValueError('Screen only development8')
    return frame,frame[['true_'+c for c in CLASSES]].to_numpy(),arrays


def main():
    frame,y,arrays=load();rows=[];pairrows=[];corr=[]
    means={a:np.mean([arrays[a,s] for s in SEEDS],axis=0) for a in ARMS}
    for a in ARMS:
        rows.append(dict(name=a+'_3seed',forwards=3,**metrics(y,means[a])))
        if a!='ema':
            for mode in ('probability','logit'):
                p=np.stack([means['ema'],means[a]],axis=1)
                rows.append(dict(name='ema+'+a+'_'+mode,forwards=6,**metrics(y,predict(p,fit(p,y,mode)))))
            for i,s in enumerate(SEEDS):
                single=metrics(y,arrays['ema',s]);same=metrics(y,(arrays['ema',s]+arrays['ema',SEEDS[(i+1)%3]])/2)
                other=metrics(y,(arrays['ema',s]+arrays[a,s])/2)
                pairrows.append(dict(arm=a,seed=s,**other,delta_same_auroc=other['macro_auroc']-same['macro_auroc'],
                                     delta_same_ap=other['macro_ap']-same['macro_ap'],delta_single_auroc=other['macro_auroc']-single['macro_auroc']))
            for j,c in enumerate(CLASSES):
                corr.append(dict(arm=a,diagnostic=c,residual_correlation=float(np.corrcoef(means[a][:,j]-y[:,j],means['ema'][:,j]-y[:,j])[0,1])))
    p=np.stack([means[a] for a in ARMS if a!='base'],axis=1)
    states={}
    for method in METHODS:
        pred,fold_states=crossfit(p,y,frame.patient_id.to_numpy(),method)
        rows.append(dict(name='all7_crossfit_'+method,forwards=21,**metrics(y,pred)))
        states[method]=dict(full=fit(p,y,method),folds=fold_states)
    table=pd.DataFrame(rows);base=metrics(y,means['ema']);candidates=[]
    for a in ARMS:
        if a in ('base','ema','bigru'):continue
        row=table.set_index('name').loc['ema+'+a+'_probability']
        if row.macro_auroc-base['macro_auroc']>=.0005 and row.macro_ap>=base['macro_ap']:
            candidates.append((float(row.macro_auroc),a))
    selected=['ema','bigru']+[a for _,a in sorted(candidates,reverse=True)[:2]]
    out=HERE/'tables';out.mkdir(exist_ok=True)
    table.to_csv(out/'screen_metrics.csv',index=False)
    pd.DataFrame(pairrows).to_csv(out/'screen_seed_pairs.csv',index=False)
    pd.DataFrame(corr).to_csv(out/'screen_correlations.csv',index=False)
    (out/'screen_meta_states.json').write_text(json.dumps(states,indent=2))
    selection=dict(stage='development8_screen_not_independent',families=selected,seeds=list(SEEDS),
                   rule='EMA/BiGRU plus at most two eligible probability-pair gains ranked by AUROC',
                   predeclared_minimum_pair_delta_auroc=.0005,test_used=False)
    previous=pd.read_csv(HERE.parent/'candidate_finalization/tables/per_seed.csv')
    selection['fixed_epochs']={a:int(previous.loc[previous.arm.eq(a),'best_epoch'].median()) for a in selected}
    selection['base_reference_epochs']=int(previous.loc[previous.arm.eq('base'),'best_epoch'].median())
    selection['epoch_policy']='previous_independent_3seed_median_best_epoch_fixed_before_OOF_and_fold9'
    (HERE/'selection.json').write_bytes(json.dumps(selection,indent=2).encode('utf-8'))
    print(table.sort_values('macro_auroc',ascending=False).to_string(index=False))
    print('SELECTED',selected)


if __name__=='__main__':main()
