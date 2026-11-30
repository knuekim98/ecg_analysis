"""EMA seed dispatch, frozen reference reuse and shared-trajectory aggregation."""
import copy
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from ecg.beat import repeat_study as repeat, reproduce_study as repro, run_study
from ecg.beat.cache import CLASSES, PEAK_FILE
from ecg.beat.summarize_study import checkpoint_stem
from experiments.active.weight_averaging.model import MODEL_NAMES, averaging_settings
from tools import start_vast


class EmaReproductionChecks(unittest.TestCase):
    def test_reference_reuse_launches_two_new_seed_trajectories(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'reference';source.mkdir();cache=root/'cache';cache.mkdir()
            (source/'exit_code.txt').write_text('0');(source/'source_commit.txt').write_text('a'*40)
            (cache/PEAK_FILE).write_text('{}')
            env=dict(python=platform.python_version(),torch=str(torch.__version__),cuda=torch.version.cuda,
                     device='cpu',threads=4,workers=2,qrs_sha256=hashlib.sha256(b'{}').hexdigest())
            (source/'environment.json').write_text(json.dumps(env))
            for name in MODEL_NAMES:
                folder=source/(checkpoint_stem(name,'ema')+'_validation');folder.mkdir()
                (folder/'run.json').write_text(json.dumps(dict(averaging=dict(validation_fold=8))))
            args=['repeat','--reference-dir',str(source),'--data-dir',tmp,'--cache-dir',str(cache),'--output-dir',str(root/'out')]
            with patch('sys.argv',args),patch.object(repeat,'unchanged_training_source',return_value={}) as frozen, \
                 patch.object(repeat,'validate_run'),patch.object(torch.cuda,'is_available',return_value=False), \
                 patch.object(repeat.subprocess,'run') as launch:
                repeat.main('ema')
            self.assertEqual(len(frozen.call_args.args[1]),12)
            commands=[c.args[0] for c in launch.call_args_list]
            self.assertEqual(len(commands),3)
            self.assertEqual([c[c.index('--seed')+1] for c in commands[:2]],['43','44'])
            self.assertTrue(all('weight_averaging' in c[2] for c in commands))
            self.assertEqual(repeat.file_hashes(source),repeat.file_hashes(root/'out/seed42'))

    def test_each_new_seed_runner_trains_once_and_forwards_summary_seed(self):
        for seed in (43,44):
            with self.subTest(seed=seed),tempfile.TemporaryDirectory() as tmp:
                p=Path(tmp);(p/PEAK_FILE).write_text('{}')
                def launch(command,**kwargs):
                    if command[2].endswith('train.py'):
                        self.assertEqual(command[command.index('--seed')+1],str(seed))
                        for name in MODEL_NAMES:
                            stem=checkpoint_stem(name,'ema',seed);(p/(stem+'.pt')).touch()
                            folder=p/(stem+'_validation');folder.mkdir()
                            (folder/'run.json').write_text(json.dumps(dict(num_workers=0,torch_version=str(torch.__version__),device='cpu',averaging=averaging_settings(name,8))))
                with patch('sys.argv',['run','--cache-dir',tmp,'--output-dir',tmp,'--seed',str(seed)]), \
                     patch.object(run_study.subprocess,'check_output',return_value='test'), \
                     patch.object(run_study.subprocess,'run',side_effect=launch) as run, \
                     patch.object(run_study,'validate_run') as validate,patch.object(torch.cuda,'is_available',return_value=False):
                    run_study.main('ema')
                commands=[c.args[0] for c in run.call_args_list]
                self.assertEqual(sum(c[2].endswith('train.py') for c in commands),1)
                self.assertEqual(commands[-1][-2:],['--seed',str(seed)])
                self.assertEqual(validate.call_args.args[-1],seed)
                self.assertEqual(json.loads((p/'environment.json').read_text())['seed'],seed)

    def test_aggregation_keeps_shared_cost_and_rejects_different_trajectories(self):
        y=np.tile(np.eye(5),(4,1));ids=pd.Index(range(len(y)),name='ecg_id')
        metadata=pd.DataFrame({'patient_id':np.repeat(range(10),2)},index=ids)
        rng=np.random.default_rng(19)
        base=pd.DataFrame({'true_'+c:y[:,k] for k,c in enumerate(CLASSES)},index=ids)
        inputs={}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for seed in repeat.SEEDS:
                part=root/f'seed{seed}';part.mkdir()
                frames={};runs={}
                for key in ('control','ema'):
                    p=rng.uniform(.1,.9,y.shape)
                    if key=='ema':p=(p+y)/2
                    frames[key]=base.assign(**{'p_'+c:p[:,k] for k,c in enumerate(CLASSES)})
                    runs[key]=dict(normalization={},qrs_cache_sha256='cache',qrs_manifest={},num_workers=2,
                        cpu_threads=4,device='cpu',torch_version='test',initial_state_sha256=str(seed),
                        online_final_state_sha256=str(seed),ema_updates=2,steps_per_epoch=1,
                        training_seconds=float(seed),best_epoch=2,
                        history=[dict(epoch=k,train_loss=.5,train_bce=.4,train_js=.1,
                                      online_val_loss=.4,ema_val_loss=.3) for k in (1,2)])
                inputs[seed]=(metadata,None,None,frames,runs)
                rows=[]
                for key in frames:
                    p=frames[key][['p_'+c for c in CLASSES]].to_numpy()
                    row=dict(model=key,best_epoch=2,epochs_run=2,training_seconds=seed,
                             macro_auroc=repro.roc_auc_score(y,p),macro_ap=repro.average_precision_score(y,p),
                             validation_bce=.3,worst_offset_auroc=.8,fmax=.7)
                    rows.append(row)
                pd.DataFrame(rows).to_csv(part/'comparison.csv',index=False)
                pd.DataFrame([{'model':'control','class':'CD','auroc':.8}]).to_csv(part/'per_class.csv',index=False)
                pd.DataFrame([dict(metric=m,delta=.1,ci95_low=-.1,ci95_high=.2) for m in ('macro_auroc','macro_ap')]).to_csv(part/'paired_deltas.csv',index=False)
            record=dict(protocol='ema_repro_42_43_44_v1',seeds=list(repeat.SEEDS),validation_fold=8,
                        reference_files=repeat.file_hashes(root/'seed42'))
            (root/'reproduction.json').write_text(json.dumps(record))
            def load(folder,*args,**kwargs):return inputs[int(folder.name[4:])]
            bootstrap=repro.seed_patient_bootstrap
            with patch.object(repro,'load_exports',side_effect=load),patch.object(repro,'validate_run'), \
                 patch.object(repro,'seed_patient_bootstrap',side_effect=lambda *a:bootstrap(*a,repetitions=10)):
                repro.summarize(root,root,'ema')
                table=pd.read_csv(root/'per_seed.csv')
                self.assertEqual(table.shared_training_seconds.sum(),42+43+44)
                self.assertTrue(table.ema_best_at_budget_boundary.all())
                self.assertEqual(set(pd.read_csv(root/'model_summary.csv').model),{'control','ema'})
                self.assertTrue((root/'seed_comparison.png').is_file())
                inputs[43][-1]['ema']['online_final_state_sha256']='wrong'
                with self.assertRaisesRegex(ValueError,'share the online trajectory'):
                    repro.summarize(root,root,'ema')

    def test_vast_ema_reproduction_reference_dispatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'tools').mkdir();(root/'tools/run_vast.sh').write_text('#!/bin/bash\n')
            reference='/workspace/ecg_checkpoints/active/weight_averaging/20261130T220335Z'
            output='ECG_RUN_DIR=/workspace/ecg_checkpoints/active/weight_averaging/20261201T000000Z\n'
            args=['start','--port','2222','--study','ema-repro','--reference-dir',reference,'--remote-data-dir','/workspace/ecg_data/existing']
            with patch.object(start_vast,'ROOT',root),patch('sys.argv',args), \
                 patch.object(start_vast.subprocess,'check_output',return_value='a'*40), \
                 patch.object(start_vast.subprocess,'run',return_value=subprocess.CompletedProcess([],0,output,'')) as launch:
                start_vast.main()
            self.assertTrue(launch.call_args.args[0][-1].endswith(' ema-repro /workspace/ecg_data/existing 8 '+reference))
            self.assertEqual(json.loads((root/'outputs/_transfer/vast_last_run.json').read_text())['validation_fold'],8)


if __name__=='__main__':unittest.main()
