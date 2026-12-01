"""Verify final model hashes and CPU/GPU inference; fixture rows are not a performance test."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
import numpy as np
import torch
from ecg.beat.cache import ROOT
from ecg.baseline.cache_utils import LEADS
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
    fixture=np.load(bundle/'inference_fixture.npz');qrs=json.loads(str(fixture['qrs_json']))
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
                checkpoint_count=len(manifest['entries']),checks=checks,torch=str(torch.__version__),cpu_threads=4,
                fixture_records=len(fixture['signals']),fixture_is_training_data_not_performance_evaluation=True,test_used=False)
    (Path(__file__).parent/'FINAL_VERIFICATION.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
