"""Refit the already selected ensemble on folds1-9; produce no new validation/test scores."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import torch
from ecg.beat.cache import CLASSES
from ecg.baseline.cache_utils import LEADS
from experiments.active.ensemble_selection.data import Cohort
from experiments.active.ensemble_selection.train import fit
from experiments.active.ensemble_selection.inference import EnsemblePredictor

HERE=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('data-dir','cache-dir','output-dir'):parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--num-workers',type=int,default=2)
    args=parser.parse_args();out=args.output_dir
    plan=json.loads((HERE/'FINAL_RECIPE.json').read_text())
    if plan['test_used'] or plan['final_train_folds']!=list(range(1,10)):raise ValueError('Wrong final recipe')
    if (out/'ensemble.json').exists() or any(out.rglob('*.pt')):raise FileExistsError('New output folder required')
    out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4);cohort=Cohort(args.data_dir,args.cache_dir)
    families=list(dict.fromkeys(plan['recipe']['families']+['ema']))
    recipes=dict(default=dict(families=plan['recipe']['families'],combiner=plan['combiner']),
                 ema_reference=dict(families=['ema'],combiner=plan['ema_reference']),
                 base_reference=dict(families=['base'],combiner=plan['base_reference']))
    manifest=dict(protocol='frozen_ecg_ensemble_v1',classes=CLASSES,leads=LEADS,train_folds=list(range(1,10)),seeds=plan['seeds'],
                  selected=plan['selected'],recipes=recipes,entries=[],completed_fits=0,test_used=False,
                  source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                  recipe_sha256=hashlib.sha256((HERE/'FINAL_RECIPE.json').read_bytes()).hexdigest(),
                  torch=str(torch.__version__),device=torch.cuda.get_device_name(0),
                  inference=plan['inference'],score_scope='No validation/test score for these all1-9 weights')
    for seed in plan['seeds']:
        for arm in families:
            entries=fit(arm,seed,list(range(1,10)),[],plan['selection']['fixed_epochs'][arm],plan['selection']['base_reference_epochs'],
                        cohort,out/f'seed{seed}'/arm,args.num_workers)
            for e in entries:e['checkpoint']=Path(e['checkpoint']).relative_to(out).as_posix()
            manifest['entries']+=entries;manifest['completed_fits']+=1
            (out/'ensemble.json').write_text(json.dumps(manifest,indent=2))
    # A tiny training-record fixture checks serialization/inference, not generalization.
    indices=np.linspace(0,len(cohort.frame)-1,24,dtype=int);ids=cohort.frame.index[indices].to_numpy()
    if not cohort.frame.iloc[indices].strat_fold.between(1,9).all():raise ValueError('Fixture must use training records only')
    signals=np.asarray(cohort.signals[cohort.indices[indices]])
    qrs=[cohort.peaks['records'][str(i)]['qrs500'] for i in ids]
    fixture=dict(ecg_id=ids,signals=signals,qrs_json=np.asarray(json.dumps(qrs)))
    latency={}
    for name in recipes:
        model=EnsemblePredictor(out,'cuda',name)
        fixture[name]=model.predict(signals,qrs,leads=LEADS)['probabilities']
        torch.cuda.synchronize();started=time.perf_counter()
        for _ in range(3):
            repeat=model.predict(signals,qrs,leads=LEADS)['probabilities']
            np.testing.assert_allclose(repeat,fixture[name],rtol=0,atol=1e-7)
        torch.cuda.synchronize();latency[name]=(time.perf_counter()-started)*1000/(3*len(signals))
        del model;torch.cuda.empty_cache()
    manifest['latency_gpu_ms_per_ecg']=latency
    manifest['latency_scope']='24-record batch,3 warm repeats; preprocessing/transfers/combining included, model loading and QRS detection excluded'
    (out/'ensemble.json').write_text(json.dumps(manifest,indent=2))
    np.savez_compressed(out/'inference_fixture.npz',**fixture)
    (out/'final_recipe.json').write_bytes((HERE/'FINAL_RECIPE.json').read_bytes())
    print('Final all1-9 weights and GPU inference fixture saved. No fold10 or in-sample performance score.',flush=True)


if __name__=='__main__':main()
