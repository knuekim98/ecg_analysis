import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd

from ecg.beat.cache import CLASSES
from ecg.beat.repeat_study import SEEDS,file_hashes
from ecg.beat.evaluate import score_predictions
from experiments.active.residual_ema import repro,repeat
from experiments.active.residual_ema.model import KEYS


class FactorialReproductionChecks(unittest.TestCase):
    def test_seed_patient_alignment_shared_cost_and_trajectory_rejection(self):
        rng=np.random.default_rng(15);y=np.tile(np.eye(5),(4,1));ids=pd.Index(range(20),name='ecg_id')
        metadata=pd.DataFrame(dict(patient_id=np.repeat(range(10),2)),index=ids)
        inputs={}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for seed in SEEDS:
                part=root/f'seed{seed}';part.mkdir();frames={};runs={};rows=[]
                for i,key in enumerate(KEYS):
                    p=rng.uniform(.05,.95,y.shape);metrics=score_predictions(y,p)
                    frames[key]=pd.DataFrame({'true_'+c:y[:,k] for k,c in enumerate(CLASSES)},index=ids)
                    for k,c in enumerate(CLASSES):frames[key]['p_'+c]=p[:,k]
                    runs[key]=dict(normalization={},qrs_cache_sha256='q',qrs_manifest={},num_workers=2,
                        cpu_threads=4,device='cpu',torch_version='test',shared_initial_state_sha256=str(seed),
                        initial_state_sha256=str(seed)+str(i//2),online_final_state_sha256=str(i//2),
                        ema_updates=10,steps_per_epoch=2,training_seconds=float(seed),validation=metrics)
                    rows.append(dict(model=key,**metrics,validation_bce=.3,worst_offset_auroc=.9,
                        best_epoch=4,epochs_run=5,training_seconds=float(seed)))
                inputs[seed]=(metadata,None,None,frames,runs)
                pd.DataFrame(rows).to_csv(part/'comparison.csv',index=False)
            (root/'reproduction.json').write_text(json.dumps(dict(protocol=repeat.PROTOCOL,seeds=list(SEEDS),
                validation_fold=8,reference_files=file_hashes(root/'seed42'))))
            def load(folder,*args,**kwargs):return inputs[int(folder.name[4:])]
            def bootstrap(y,p,patients):
                self.assertEqual(p.shape,(3,2,20,5))
                np.testing.assert_array_equal(patients,metadata.patient_id)
                return pd.DataFrame([dict(uncertainty='patients_and_seeds',metric='macro_auroc',delta=0.,ci95_low=-.1,ci95_high=.1)])
            with patch.object(repro,'load_exports',side_effect=load),patch.object(repro,'validate_run'), \
                 patch.object(repro,'seed_patient_bootstrap',side_effect=bootstrap) as boot:
                repro.summarize(root,root)
                self.assertEqual(boot.call_count,4)
                cost=json.loads((root/'cost.json').read_text())
                self.assertEqual(cost['new_training_seconds'],3*(43+44))
                self.assertEqual(len(pd.read_csv(root/'per_seed.csv')),18)
                self.assertEqual(len(pd.read_csv(root/'delta_per_seed.csv')),12)
                inputs[44][-1]['gelu_ema']['online_final_state_sha256']='different'
                with self.assertRaises(ValueError):repro.summarize(root,root)

    def test_source_freeze_covers_imported_training_models(self):
        for name in ('ecg/beat/train.py','ecg/beat/models.py','ecg/beat/consistency.py',
                     'ecg/beat/preprocessing.py','experiments/active/nonlinear_readout/model.py',
                     'experiments/active/weight_averaging/model.py','experiments/active/residual_ema/model.py'):
            self.assertIn(name,repeat.FILES)
        self.assertNotIn('ecg/beat/run_study.py',repeat.FILES)


if __name__=='__main__':unittest.main()
