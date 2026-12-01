"""Audit every exported adapted head; encoder CPU checks are recorded separately."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from ecg.beat.cache import ROOT,CLASSES,read_metadata
from ecg.beat.evaluate import score_predictions
from experiments.active.input_resolution.prepare import sha256
from experiments.active.external_pretraining.run import ENCODER_SHA
from experiments.active.external_adaptation.model import head_probabilities
from experiments.active.external_adaptation.run import SETTINGS


def analyze(folder):
    run=json.loads((folder/'run.json').read_text())
    if (run['protocol']!='external_last_block_internal8_v1' or run['settings']!=SETTINGS
            or run['split']!='fold8' or run['classes']!=CLASSES or run['encoder_file_sha256']!=ENCODER_SHA
            or run['source_commit']!=(folder/'source_commit.txt').read_text().strip()):raise ValueError('Wrong adaptation provenance')
    reference=ROOT/'checkpoints/active/external_pretraining'/Path(run['reference']).name
    if sha256(reference/'run.json')!=run['reference_run_sha256']:raise ValueError('Wrong original probe')
    _,frame,y=read_metadata(ROOT/'data/ptb-xl/1.0.3');val=frame.strat_fold.eq(8).to_numpy();ids=frame.index[val];y=y[val]
    table=pd.read_csv(folder/'comparison.csv').set_index('model');checks=[];fig,axes=plt.subplots(1,2,figsize=(10,3.5))
    for check in run['checks']:
        name=check['model'];path=folder/(name+'.pt');feature=folder/(name+'_validation_features.npy')
        if sha256(path)!=check['checkpoint_sha256'] or sha256(feature)!=check['feature_sha256']:raise ValueError('Artifact hash differs')
        saved=torch.load(path,map_location='cpu')
        if saved['settings']!=SETTINGS or saved['arm']!=name or saved['classes']!=CLASSES:raise ValueError('Checkpoint configuration differs')
        h=np.load(feature);pred=pd.read_csv(folder/(name+'_validation_predictions.csv')).set_index('ecg_id')
        if h.shape!=(len(ids),768) or not np.isfinite(h).all() or not np.array_equal(pred.index,ids) or not np.array_equal(pred[['true_'+c for c in CLASSES]],y):
            raise ValueError('Validation feature/cohort mismatch')
        p=pred[['p_'+c for c in CLASSES]].to_numpy();error=float(np.max(np.abs(head_probabilities(h,saved['state'])-p)))
        if error>2e-5:raise ValueError('Full validation head replay failed')
        # Metrics are recomputed from the exported float32 probabilities, preserving their ties.
        for key,value in score_predictions(y,p).items():
            np.testing.assert_allclose(value,table.loc[name,key],atol=1e-7 if key=='fmax_threshold' else 1e-9,rtol=1e-9)
        history=pd.DataFrame(saved['history'])
        axes[0].plot(history.epoch,history.val_bce,label=name);axes[1].plot(history.epoch,history.train_bce,label=name)
        checks.append(dict(model=name,max_head_probability_error=error,full_encoder_replay=False,remote_cpu_encoder_records=check['cpu_records']))
    if (table.best_epoch==0).all():
        axes[0].axhline(table.loc['head','validation_bce'],color='black',ls='--',label='Selected epoch 0')
    for ax,title in zip(axes,('Validation BCE','Training BCE')):ax.set_title(title);ax.set_xlabel('Epoch');ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();out=ROOT/'outputs/active/external_adaptation'/folder.name;out.mkdir(parents=True,exist_ok=True)
    fig.savefig(out/'learning.png',dpi=160);plt.close(fig)
    (out/'replay.json').write_text(json.dumps(dict(records=len(ids),checks=checks),indent=2));print(json.dumps(checks,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--checkpoint-dir',type=Path,required=True)
    analyze(parser.parse_args().checkpoint_dir.resolve())
