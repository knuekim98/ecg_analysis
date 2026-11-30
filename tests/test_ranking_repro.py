"""Seed pairing, bootstrap target, frozen source, safe reuse and run dispatch."""
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import torch

from ecg.beat.cache import PEAK_FILE
from ecg.beat.summarize_study import checkpoint_stem
from experiments.active.ranking_loss import repeat
from experiments.active.ranking_loss.repro import seed_patient_bootstrap
from experiments.active.ranking_loss.model import MODEL_NAMES
from tools import start_vast


class ReproductionChecks(unittest.TestCase):
    def test_bootstrap_targets_mean_metric_differences_and_preserves_pairing(self):
        rng=np.random.default_rng(7)
        y=np.tile(np.eye(2),(20,1))
        p=rng.uniform(.1,.9,size=(3,2,40,2))
        p[:,1]=np.clip(p[:,1]+.2*y,0,1)
        patients=np.repeat(np.arange(20),2)
        result=seed_patient_bootstrap(y,p,patients,repetitions=12)
        reverse=seed_patient_bootstrap(y,p[:,::-1],patients,repetitions=12)
        for metric,fn in (('macro_auroc',roc_auc_score),('macro_ap',average_precision_score)):
            expected=np.mean([fn(y,s[1],average='macro')-fn(y,s[0],average='macro') for s in p])
            np.testing.assert_allclose(result.query('metric==@metric').delta,expected)
        np.testing.assert_allclose(result.delta,-reverse.delta)
        np.testing.assert_allclose(result.ci95_low,-reverse.ci95_high)
        identical=seed_patient_bootstrap(y,np.repeat(p[:1],3,axis=0),patients,repetitions=12)
        np.testing.assert_allclose(identical.iloc[:2][['ci95_low','ci95_high']],identical.iloc[2:][['ci95_low','ci95_high']])
        with self.assertRaises(ValueError):seed_patient_bootstrap(y,p[:,:,:10],patients,12)

    def test_reference_copy_is_verified_and_never_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            source,target=Path(tmp)/'source',Path(tmp)/'target'
            source.mkdir();(source/'weight.pt').write_bytes(b'weights')
            expected=repeat.preserve_reference(source,target)
            self.assertEqual(repeat.preserve_reference(source,target),expected)
            (target/'weight.pt').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'refusing to overwrite'):
                repeat.preserve_reference(source,target)
            self.assertEqual((source/'weight.pt').read_bytes(),b'weights')

    def test_training_source_must_match_reference_commit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'train.py').write_bytes(b'unchanged\r\n')
            with patch.object(repeat,'ROOT',root),patch.object(repeat,'TRAINING_FILES',('train.py',)), \
                 patch.object(repeat.subprocess,'check_output',return_value=b'unchanged\n'):
                self.assertIn('train.py',repeat.unchanged_training_source('a'*40))
                (root/'train.py').write_text('changed')
                with self.assertRaisesRegex(ValueError,'Training code changed'):
                    repeat.unchanged_training_source('a'*40)

    def test_only_new_seeds_are_launched_on_fold8(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'reference';source.mkdir();cache=root/'cache';cache.mkdir()
            (source/'exit_code.txt').write_text('0')
            (source/'source_commit.txt').write_text('a'*40)
            (cache/PEAK_FILE).write_text('{}')
            env=dict(python=platform.python_version(),torch=str(torch.__version__),cuda=torch.version.cuda,
                     device='cpu',threads=4,workers=2,qrs_sha256=hashlib.sha256(b'{}').hexdigest())
            (source/'environment.json').write_text(json.dumps(env))
            for name in MODEL_NAMES:
                folder=source/(checkpoint_stem(name,'rank')+'_validation');folder.mkdir()
                (folder/'run.json').write_text(json.dumps(dict(ranking=dict(validation_fold=8))))
            args=['repeat','--reference-dir',str(source),'--data-dir',tmp,'--cache-dir',str(cache),'--output-dir',str(root/'out')]
            with patch('sys.argv',args),patch.object(repeat,'unchanged_training_source',return_value={}), \
                 patch.object(repeat,'validate_run'),patch.object(torch.cuda,'is_available',return_value=False), \
                 patch.object(repeat.subprocess,'run') as launch:
                repeat.main()
            commands=[c.args[0] for c in launch.call_args_list]
            self.assertEqual(len(commands),3)
            self.assertEqual([c[c.index('--seed')+1] for c in commands[:2]],['43','44'])
            self.assertTrue(all(c[c.index('--validation-fold')+1]=='8' for c in commands[:2]))
            self.assertEqual(repeat.file_hashes(source),repeat.file_hashes(root/'out/seed42'))

    def test_vast_dispatches_reference_without_changing_single_seed_commands(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'tools').mkdir();(root/'tools/run_vast.sh').write_text('#!/bin/bash\n')
            reference='/workspace/ecg_checkpoints/active/ranking_loss/20261130T205120Z'
            result='ECG_RUN_DIR=/workspace/ecg_checkpoints/active/ranking_loss/20261201T000000Z\n'
            args=['start','--port','2222','--study','rank-repro','--reference-dir',reference,'--remote-data-dir','/workspace/ecg_data/existing']
            with patch.object(start_vast,'ROOT',root),patch('sys.argv',args), \
                 patch.object(start_vast.subprocess,'check_output',return_value='a'*40), \
                 patch.object(start_vast.subprocess,'run',return_value=subprocess.CompletedProcess([],0,result,'')) as launch:
                start_vast.main()
            self.assertTrue(launch.call_args.args[0][-1].endswith(' rank-repro /workspace/ecg_data/existing 8 '+reference))
            receipt=json.loads((root/'outputs/_transfer/vast_last_run.json').read_text())
            self.assertEqual((receipt['study'],receipt['validation_fold']),('rank-repro',8))


if __name__=='__main__':unittest.main()
