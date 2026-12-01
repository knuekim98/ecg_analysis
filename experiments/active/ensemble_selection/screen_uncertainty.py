"""Exploratory patient intervals for cost-matched screen contrasts; no selection changes."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from experiments.active.candidate_finalization.analyze import vector,METRICS
from experiments.active.ensemble_selection.screen import load,SEEDS,HERE


def main():
    frame,y,arrays=load()
    families=('grid','bigru','detrend')
    same=[(arrays['ema',s]+arrays['ema',SEEDS[(i+1)%3]])/2 for i,s in enumerate(SEEDS)]
    different={a:[(arrays['ema',s]+arrays[a,s])/2 for s in SEEDS] for a in families}
    ema=np.mean([arrays['ema',s] for s in SEEDS],axis=0)
    six={a:(ema+np.mean([arrays[a,s] for s in SEEDS],axis=0))/2 for a in families}
    _,groups=np.unique(frame.patient_id,return_inverse=True)
    members=[np.flatnonzero(groups==i) for i in range(groups.max()+1)]

    def differences(ix):
        truth=y[ix];reference=np.mean([vector(truth,p[ix]) for p in same],axis=0)
        ema_score=vector(truth,ema[ix]);result={}
        for a in families:
            result[a+'_2_vs_ema2']=np.mean([vector(truth,p[ix]) for p in different[a]],axis=0)-reference
            result[a+'_6_vs_ema3']=vector(truth,six[a][ix])-ema_score
        return result

    observed=differences(np.arange(len(y)));samples={k:[] for k in observed};rng=np.random.default_rng(42)
    for _ in tqdm(range(1000),desc='Screen paired-patient intervals',mininterval=1):
        ix=np.concatenate([members[g] for g in rng.integers(0,len(members),len(members))])
        if any(len(np.unique(y[ix,c]))!=2 for c in range(5)):continue
        for name,delta in differences(ix).items():samples[name].append(delta)
    rows=[]
    for name,delta in observed.items():
        if len(samples[name])<900:raise ValueError('Too many invalid patient draws')
        lo,hi=np.quantile(samples[name],[.025,.975],axis=0)
        for i,metric in enumerate(METRICS):
            rows.append(dict(contrast=name,metric=metric,delta=delta[i],ci95_low=lo[i],ci95_high=hi[i],replicates=len(samples[name])))
    table=pd.DataFrame(rows);table.to_csv(HERE/'tables/screen_bootstrap.csv',index=False)
    print(table.loc[table.metric.isin(['macro_auroc','macro_ap'])].to_string(index=False))
    print('Exploratory fold8, conditional on fitted/selected checkpoints; no independent confirmation or selection change.')


if __name__=='__main__':main()
