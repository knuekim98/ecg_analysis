from pathlib import Path
import sys
import argparse
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from ecg.beat.audit_study import audit
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--checkpoint-dir',type=Path,required=True)
    folder=parser.parse_args().checkpoint_dir.resolve()
    audit(folder,'curve')
    table=pd.read_csv(folder/'comparison.csv').sort_values('fraction')
    fig,axes=plt.subplots(1,2,figsize=(9,3.2))
    for ax,metric in zip(axes,('macro_auroc','macro_ap')):
        ax.plot(table.train_patients,table[metric],marker='o');ax.set(xlabel='Training patients',ylabel=metric)
        ax.grid(alpha=.2)
    fig.suptitle('Nested cohorts; 4,680 updates each; development fold 8')
    fig.tight_layout()
    out=Path(__file__).resolve().parents[3]/'outputs/active/data_scaling'/folder.name
    fig.savefig(out/'data_size.png',dpi=160);plt.close(fig)
