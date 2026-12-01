"""Frozen-checkpoint sensitivity to a pre-specified, per-record slow-baseline corruption."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from ecg.beat.cache import ROOT,CLASSES,PEAK_FILE
from ecg.beat.preprocessing import build_dataloaders
from ecg.beat.check_alignment import predict
from ecg.beat.evaluate import score_predictions
from ecg.beat.analysis import paired_deltas
from ecg.beat.summarize_study import checkpoint_stem,validate_run
from experiments.active.baseline_wander.model import WanderModel,MODEL_NAMES,KEYS
from experiments.active.baseline_wander.data import BaselineWander


def summarize_drop(output):
    """Pair the same patients across clean/corrupted predictions; no new inference."""
    from ecg.beat.analysis import robustness_bootstrap
    from ecg.beat.cache import read_metadata
    metadata,_,_=read_metadata(ROOT/'data/ptb-xl/1.0.3')
    levels=(0.,.02,.05);predictions={};reference=None
    for key in KEYS:
        predictions[key]={}
        for level in levels:
            with np.load(output/f'{key}_{level:.2f}.npz') as saved:
                ids,y=saved['ecg_id'].copy(),saved['labels'].copy()
                if reference is None:reference=(ids,y)
                assert np.array_equal(ids,reference[0]) and np.array_equal(y,reference[1])
                predictions[key][level]=saved['probabilities'].copy()
    frame=robustness_bootstrap(y,dict(control=predictions['control'],multi=predictions['sine']),
        metadata.loc[ids].patient_id.to_numpy(),offsets=levels)
    frame['metric']=frame.metric.replace({'worst_offset_auroc':'worst_baseline_auroc',
        'mean_nonzero_offset_auroc':'mean_corrupted_auroc','matched_zero_to_worst_drop':'clean_to_worst_drop'})
    frame.to_csv(output/'degradation_paired_deltas.csv',index=False)
    return frame


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint-dir',type=Path,required=True)
    args=parser.parse_args();folder=args.checkpoint_dir
    output=ROOT/'outputs/active/baseline_wander'/folder.name/'baseline_stress';output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4);rows=[];checks=[];predictions={};reference=None
    for key,name in zip(KEYS,MODEL_NAMES):
        stem=checkpoint_stem(name,'wander');path=folder/(stem+'.pt')
        state=torch.load(path,map_location='cpu');validate_run(state,name,'wander')
        assert state['qrs_cache_sha256']==hashlib.sha256((ROOT/'data/cache'/PEAK_FILE).read_bytes()).hexdigest()
        loaders,_,manifest=build_dataloaders(normalization=state['normalization'],validation_fold=8)
        loader=loaders['val'];assert manifest==state['qrs_manifest']
        model=WanderModel(name).eval();model.load_state_dict(state['model'])
        clean=pd.read_csv(folder/(stem+'_validation')/'validation_predictions.csv')
        for level in (0.,.02,.05):
            loader.dataset.raw_transform=BaselineWander(level,seed=1701)
            p,y,ids,counts=predict(model,loader,torch.device('cpu'),f'{key} baseline {level} mV')
            assert ids==clean.ecg_id.tolist() and np.array_equal(y,clean[['true_'+c for c in CLASSES]])
            assert counts==clean.n_beats.tolist()
            if reference is None:reference=(ids,counts,state['normalization'])
            assert reference==(ids,counts,state['normalization'])
            if not level:
                error=float(np.abs(p-clean[['p_'+c for c in CLASSES]].to_numpy()).max());assert error<2e-5
                checks.append(dict(model=key,checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),max_error=error))
            predictions.setdefault(level,{})[key]=p
            rows.append(dict(model=key,peak_mv=level,**score_predictions(y,p)))
            np.savez_compressed(output/f'{key}_{level:.2f}.npz',ecg_id=ids,labels=y,probabilities=p)
        patients=loader.dataset.frame.loc[ids].patient_id.to_numpy()
    deltas=[]
    for level,arms in predictions.items():
        frame=paired_deltas(y,arms,patients,contrasts=[('sine','control')]);frame.insert(0,'peak_mv',level)
        deltas.append(frame)
    pd.DataFrame(rows).to_csv(output/'comparison.csv',index=False)
    pd.concat(deltas).to_csv(output/'paired_deltas.csv',index=False)
    (output/'verification.json').write_text(json.dumps(dict(split='fold8',seed=1701,records=len(y),
        patients=len(np.unique(patients)),frozen_qrs=True,checks=checks),indent=2))
    summarize_drop(output)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    table=pd.DataFrame(rows)
    fig,axes=plt.subplots(1,2,figsize=(9,3.2))
    for ax,metric in zip(axes,('macro_auroc','macro_ap')):
        for key,group in table.groupby('model'):
            ax.plot(group.peak_mv,group[metric],marker='o',label=key)
        ax.set(xlabel='Independent lead peak offset (mV)',ylabel=metric);ax.grid(alpha=.2);ax.legend()
    fig.tight_layout();fig.savefig(output/'baseline_stress.png',dpi=160);plt.close(fig)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__=='__main__':main()
