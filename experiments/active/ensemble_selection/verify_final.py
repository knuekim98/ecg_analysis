"""Verify final model hashes and CPU/GPU inference; fixture rows are not a performance test."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
import numpy as np
import torch
from ecg.beat.cache import ROOT
from ecg.baseline.cache_utils import LEADS
from experiments.active.encoder_depth.model import PRECISION
from experiments.active.ensemble_selection.data import Cohort
from experiments.active.global_architectures.analyze import load_checkpoint
from experiments.active.ensemble_selection.inference import EnsemblePredictor


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--bundle',type=Path,required=True)
    args=parser.parse_args();bundle=args.bundle.resolve();torch.set_num_threads(4)
    manifest=json.loads((bundle/'ensemble.json').read_text());plan=json.loads((bundle/'final_recipe.json').read_text())
    if hashlib.sha256((bundle/'final_recipe.json').read_bytes()).hexdigest()!=manifest['recipe_sha256'] or manifest['test_used']:
        raise ValueError('Final recipe changed')
    if manifest['recipes']['default']!={'families':plan['recipe']['families'],'combiner':plan['combiner']}:
        raise ValueError('Final bundle uses a different combiner')
    if manifest['train_folds']!=list(range(1,10)) or manifest['seeds']!=[42,43,44]:raise ValueError('Wrong training population or seeds')
    committed=subprocess.check_output(['git','show',manifest['source_commit']+':experiments/active/ensemble_selection/FINAL_RECIPE.json'])
    if committed!=(bundle/'final_recipe.json').read_bytes():raise ValueError('Training source used a different recipe')
    for name,arm in (('ema_reference','ema'),('base_reference','base')):
        if manifest['recipes'][name]!={'families':[arm],'combiner':plan[name]}:raise ValueError('Reference recipe changed')
    arms=set(plan['recipe']['families'])|{'ema','base'}
    expected={(a,s) for a in arms for s in plan['seeds']}
    if (len(manifest['entries'])!=len(expected) or {(e['arm'],e['seed']) for e in manifest['entries']}!=expected
            or manifest['completed_fits']!=(len(arms)-1)*len(plan['seeds'])):
        raise ValueError('Missing, duplicate or extra final weights')
    cohort=Cohort(ROOT/'data/ptb-xl/1.0.3',ROOT/'data/cache')
    loaders,_,_,info=cohort.prepare('ema',list(range(1,10)),[],42,0);del loaders
    training=[]
    for entry in manifest['entries']:
        path=(bundle/entry['checkpoint']).resolve()
        if bundle not in path.parents or hashlib.sha256(path.read_bytes()).hexdigest()!=entry['checkpoint_sha256']:
            raise ValueError('Changed or unsafe checkpoint')
        state=load_checkpoint(path);arm=entry['arm'];source_arm='ema' if arm=='base' else arm
        epochs=plan['selection']['base_reference_epochs'] if arm=='base' else plan['selection']['fixed_epochs'][arm]
        if (state['protocol']!='ensemble_fixed_epoch_v1' or state['precision']!=PRECISION or state['epochs']!=epochs
                or entry['epochs']!=epochs or state['evaluation_folds'] or entry['evaluation_folds']
                or state['train_folds']!=list(range(1,10)) or entry['train_folds']!=list(range(1,10))
                or state['shared_training_with']!=source_arm):
            raise ValueError('Wrong final fixed-epoch training protocol')
        history=state['history']
        if ([h['epoch'] for h in history]!=list(range(1,plan['selection']['fixed_epochs'][source_arm]+1))
                or any(set(h)!={'epoch','train_loss'} or not np.isfinite(h['train_loss']) for h in history)):
            raise ValueError('Incomplete or holdout-selected training history')
        for key in ('train_ids_sha256','evaluation_ids_sha256','n_train','n_evaluation','qrs_cache_sha256','qrs_manifest'):
            if state[key]!=info[key]:raise ValueError('Final training cohort/cache mismatch: '+key)
        np.testing.assert_allclose(state['normalization']['scale_mv'],info['normalization']['scale_mv'],rtol=1e-12,atol=0)
        if state['normalization']['fit_split']!=info['normalization']['fit_split']:raise ValueError('Wrong RMS population')
        training.append(dict(arm=arm,seed=entry['seed'],epochs=epochs,initial_sha256=state['initial_state_sha256'],sha256=entry['checkpoint_sha256']))
    for arm in arms:
        if len({r['initial_sha256'] for r in training if r['arm']==arm})!=len(plan['seeds']):
            raise ValueError('Final seeds must have distinct initializations')
    fixture=np.load(bundle/'inference_fixture.npz');qrs=json.loads(str(fixture['qrs_json']))
    positions=cohort.frame.index.get_indexer(fixture['ecg_id'])
    if (positions<0).any() or len(np.unique(positions))!=len(positions):raise ValueError('Fixture must contain distinct training ECGs')
    np.testing.assert_array_equal(fixture['signals'],cohort.signals[cohort.indices[positions]])
    if qrs!=[cohort.peaks['records'][str(i)]['qrs500'] for i in fixture['ecg_id']]:raise ValueError('Fixture QRS mismatch')
    checks=[]
    for name in manifest['recipes']:
        predictor=EnsemblePredictor(bundle,'cpu',name)
        p=predictor.predict(fixture['signals'],qrs,leads=LEADS)['probabilities']
        error=float(np.abs(p-fixture[name]).max());np.testing.assert_allclose(p,fixture[name],rtol=0,atol=2e-5)
        started=time.perf_counter()
        for _ in range(3):
            repeat=predictor.predict(fixture['signals'],qrs,leads=LEADS)['probabilities']
            np.testing.assert_array_equal(p,repeat)
        elapsed=(time.perf_counter()-started)*1000/(3*len(p))
        checks.append(dict(recipe=name,cpu_gpu_max_probability_error=error,cpu_ms_per_ecg=elapsed))
        del predictor
    result=dict(bundle=bundle.relative_to(ROOT).as_posix(),manifest_sha256=hashlib.sha256((bundle/'ensemble.json').read_bytes()).hexdigest(),
                checkpoint_count=len(manifest['entries']),training_audit=training,training_records=info['n_train'],
                checks=checks,torch=str(torch.__version__),cpu_threads=4,
                fixture_records=len(fixture['signals']),fixture_is_training_data_not_performance_evaluation=True,test_used=False)
    (Path(__file__).parent/'FINAL_VERIFICATION.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
