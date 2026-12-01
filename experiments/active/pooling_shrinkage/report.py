"""Summarize completed seed tables; no refitting, selection, or extra bootstrap."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ecg.paths import output_dir


def report(folder):
    seeds=pd.read_csv(folder/'per_seed.csv').sort_values('seed')
    if seeds.seed.tolist()!=[42,43,44]:raise ValueError('Expected three fixed seeds')
    source=pd.read_csv(folder/'per_class_seeds.csv');rows=[]
    for diagnostic in ('CD','HYP','MI','NORM','STTC'):
        selected=source.query('`class`==@diagnostic')
        for metric in ('auroc','ap'):
            paired=selected.pivot(index='seed',columns='model',values=metric).sort_index()
            if paired.index.tolist()!=[42,43,44] or paired.isna().any().any():raise ValueError('Missing seed/class arm')
            differences=paired['half']-paired['control']
            rows.append(dict(diagnostic=diagnostic,metric=metric,control_mean=paired.control.mean(),half_mean=paired.half.mean(),
                             mean_delta=differences.mean(),seed_sd=differences.std(ddof=1),positive_seeds=int((differences>0).sum()),
                             new_seeds_mean_delta=differences.loc[[43,44]].mean()))
    out=output_dir('pool')/folder.name;out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(out/'class_delta_summary.csv',index=False)
    intervals=pd.read_csv(folder/'bootstrap.csv').query("uncertainty=='patients_and_seeds'").set_index('metric')
    fig,axes=plt.subplots(1,2,figsize=(10,3.5))
    for ax,metric,title in zip(axes,('macro_auroc','macro_ap'),('Macro-AUROC difference','Macro-AP difference')):
        ax.scatter(np.arange(3),seeds['delta_'+metric],label='Paired seed',color='#42678b')
        row=intervals.loc[metric]
        ax.vlines(3,row.ci95_low,row.ci95_high,color='#b66a34',linewidth=2)
        ax.scatter([3],[row.delta],color='#b66a34',marker='D',label='Mean / patient+seed CI')
        ax.axhline(0,color='gray',linewidth=1);ax.set_xticks(range(4),['42*','43','44','Mean'])
        ax.set_title(title);ax.set_ylabel('Half minus control');ax.grid(axis='y',alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('* Seed42 motivated selection; its exact rerun is counted once',fontsize=10)
    fig.tight_layout();fig.savefig(out/'seed_differences.png',dpi=160);plt.close(fig)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--checkpoint-dir',type=Path,required=True)
    report(parser.parse_args().checkpoint_dir.resolve())
