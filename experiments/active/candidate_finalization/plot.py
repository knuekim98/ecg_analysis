"""Render the completed standalone comparison; does not load models or combine predictions."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
LABELS = {'ema':'EMA 0.99 vs A', 'gelu':'GELU residual vs A',
          'detrend':'Linear detrend vs A', 'wander':'Wander vs matched control',
          'noise':'Gaussian vs matched control', 'grid':'250 Hz path vs A',
          'bigru_dropout':'BiGRU dropout 0.4 vs 0.2', 'bigru':'BiGRU 0.2 vs A'}


def main():
    intervals = pd.read_csv(HERE/'tables/bootstrap.csv')
    changes = pd.read_csv(HERE/'tables/mean_deltas.csv')
    assert set(intervals.candidate) == set(LABELS)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), sharey=True)
    for ax, metric, title in zip(axes, ('macro_auroc','macro_ap'), ('Macro-AUROC','Macro-AP')):
        data = intervals.loc[intervals.metric.eq(metric) & intervals.uncertainty.eq('patients_and_seeds')].set_index('candidate').loc[list(LABELS)]
        for i, row in enumerate(data.itertuples()):
            ax.plot([row.ci95_low,row.ci95_high],[i,i],color='#668399',lw=2)
            ax.plot(row.delta,i,'o',color='#234e70',ms=5)
        ax.axvline(0,color='#8a8a8a',lw=1,ls='--')
        ax.set_title(title)
        ax.set_xlabel('Mean paired difference (3 seeds)')
        ax.grid(axis='x',alpha=.2)
    axes[0].set_yticks(range(len(LABELS)),list(LABELS.values()))
    axes[0].invert_yaxis()
    fig.suptitle('Standalone candidates: development fold 8',fontsize=13)
    fig.text(.5,.015,'Exploratory 95% paired patient + seed bootstrap intervals; no ensemble or test-set evaluation.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.04,1,.96))
    output=HERE/'figures';output.mkdir(exist_ok=True)
    fig.savefig(output/'candidate_differences.png',dpi=180)
    plt.close(fig)

    classes=['NORM','MI','STTC','CD','HYP']
    heat=changes.pivot(index='candidate',columns='metric',values='mean_delta').loc[list(LABELS),[c+'_auroc' for c in classes]].to_numpy()
    assert np.isfinite(heat).all()
    fig,ax=plt.subplots(figsize=(9.5,5.7))
    scale=np.abs(heat).max()
    im=ax.imshow(heat,cmap='RdBu',vmin=-scale,vmax=scale,aspect='auto')
    for row in range(len(LABELS)):
        for col in range(5):
            ax.text(col,row,f'{heat[row,col]:+.4f}',ha='center',va='center',fontsize=9,
                    color='white' if abs(heat[row,col])>.65*scale else 'black')
    ax.set_xticks(range(5),classes)
    ax.set_yticks(range(len(LABELS)),list(LABELS.values()))
    ax.set_title('Mean class AUROC differences (3 seeds, development fold 8)')
    fig.colorbar(im,ax=ax,label='Candidate minus its matched control',shrink=.8)
    fig.tight_layout()
    fig.savefig(output/'class_tradeoffs.png',dpi=180)
    plt.close(fig)


if __name__ == '__main__':main()
