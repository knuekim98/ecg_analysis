from pathlib import Path
import sys
import argparse
import json
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from ecg.beat.audit_study import audit
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--checkpoint-dir',type=Path,required=True)
    folder=parser.parse_args().checkpoint_dir.resolve()
    audit(folder,'ssl')
    output=Path(__file__).resolve().parents[3]/'outputs/active/latent_pretraining'/folder.name
    history=pd.DataFrame(json.loads((folder/'pretraining.json').read_text())['history'])
    history.to_csv(output/'pretraining_curve.csv',index=False)
    fig,axes=plt.subplots(1,3,figsize=(12,3.2))
    axes[0].plot(history.epoch,history.loss);axes[0].set_title('Train-only VICReg objective')
    for column in ('invariance','variance','covariance'):
        axes[1].plot(history.epoch,history[column],label=column)
    axes[1].set_yscale('log');axes[1].legend();axes[1].set_title('Unweighted loss components')
    axes[2].plot(history.epoch,history.mean_std);axes[2].axhline(1,ls='--',color='gray')
    axes[2].set_title('Mean projector feature std')
    for ax in axes:ax.set_xlabel('Epoch');ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(output/'pretraining.png',dpi=160);plt.close(fig)
