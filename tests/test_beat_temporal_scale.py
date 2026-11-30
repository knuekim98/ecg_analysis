"""Temporal-scale checks with synthetic tensors; no optimizer steps or fitting."""
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ecg.beat.models import ApproachAModel
from experiments.archive.temporal_scale.model import TemporalScaleModel, MODEL_NAMES, MultiScaleConv
from ecg.beat.preprocessing import build_dataloaders, collate_records
from tests.test_beat_system import records
from experiments.archive.temporal_scale.run import training_commands, main as run_pair
from experiments.archive.temporal_scale.summarize import summarize
from ecg.beat.analysis import paired_deltas
from ecg.beat.analysis import robustness_bootstrap, OFFSETS
from ecg.beat.cache import CLASSES, PEAK_FILE

torch.set_num_threads(1)


class ScaleChecks(unittest.TestCase):
    def test_matched_capacity_weights_rng_and_original_control(self):
        torch.manual_seed(42)
        original=ApproachAModel('beat-class-attention-jitter').eval()
        state=torch.random.get_rng_state()
        batch=collate_records(records())
        for name in MODEL_NAMES:
            torch.manual_seed(42)
            model=TemporalScaleModel(name).eval()
            self.assertTrue(torch.equal(state,torch.random.get_rng_state()))
            self.assertEqual(sum(p.numel() for p in model.parameters()),215461)
            for key,value in original.state_dict().items():
                if name==MODEL_NAMES[1] and key.startswith('local.encoder.features.6.'):
                    continue
                self.assertTrue(torch.equal(value,model.state_dict()[key]),key)
            if name==MODEL_NAMES[0]:
                with torch.no_grad():
                    torch.testing.assert_close(model(batch),original(batch),atol=0,rtol=0)
            else:
                conv=model.local.encoder.features[6]
                self.assertEqual([b.dilation[0] for b in conv.branches],[1,2,4])
                torch.testing.assert_close(torch.cat([b.weight for b in conv.branches]),original.local.encoder.features[6].weight)
                torch.testing.assert_close(torch.cat([b.bias for b in conv.branches]),original.local.encoder.features[6].bias)

    def test_all_unit_dilations_recover_original_convolution(self):
        original=torch.nn.Conv1d(64,64,5,stride=2,padding=2)
        x=torch.randn(3,64,40)
        torch.testing.assert_close(MultiScaleConv(original,(1,1,1))(x),original(x),atol=1e-6,rtol=1e-5)

    def test_padding_empty_records_gradients_and_roundtrip(self):
        batch=collate_records(records())
        model=TemporalScaleModel(MODEL_NAMES[1]).eval()
        prediction=model(batch)
        self.assertEqual(tuple(prediction.shape),(10,5))
        self.assertTrue(torch.isfinite(prediction).all())
        changed={**batch,'beats':batch['beats'].clone()}
        changed['beats'][~batch['beat_mask']]=1e5
        torch.testing.assert_close(model(changed),prediction)
        loss=torch.nn.functional.binary_cross_entropy_with_logits(prediction,batch['labels'])
        loss.backward()
        for branch in model.local.encoder.features[6].branches:
            self.assertTrue(torch.isfinite(branch.weight.grad).all())
            self.assertGreater(float(branch.weight.grad.abs().sum()),0)
        buffer=io.BytesIO()
        torch.save(model.state_dict(),buffer)
        buffer.seek(0)
        copy=TemporalScaleModel(MODEL_NAMES[1]).eval()
        copy.load_state_dict(torch.load(buffer,map_location='cpu'),strict=True)
        torch.testing.assert_close(copy(batch),prediction)

    def test_command_pair_and_notebook_compile_without_execution(self):
        for workers in (0,2):
            commands=training_commands('data','cache','output',workers)
            self.assertEqual(len(commands),2)
            for name,cmd in zip(MODEL_NAMES,commands):
                self.assertEqual(cmd[cmd.index('--model')+1],name)
                self.assertEqual(cmd[cmd.index('--epochs')+1],'40')
                self.assertEqual(cmd[cmd.index('--patience')+1],'5')
                self.assertEqual(cmd[cmd.index('--num-workers')+1],str(workers))
        nb=json.loads((Path(__file__).resolve().parents[1]/'experiments/archive/temporal_scale/colab.ipynb').read_text(encoding='utf-8'))
        for cell in nb['cells']:
            if cell['cell_type']=='code':
                self.assertEqual(cell['outputs'],[])
                compile('\n'.join(line for line in ''.join(cell['source']).splitlines() if not line.startswith('%')),'<cell>','exec')

    def test_runner_dispatch_without_launching_training(self):
        with tempfile.TemporaryDirectory() as temp:
            (Path(temp)/PEAK_FILE).write_text('{}')
            args=['runner','--data-dir',temp,'--cache-dir',temp,'--output-dir',temp,
                  '--num-workers','2','--alignment']
            with patch('sys.argv',args), \
                 patch('experiments.archive.temporal_scale.run.subprocess.check_output',return_value='testcommit'), \
                 patch('experiments.archive.temporal_scale.run.subprocess.run') as launch:
                run_pair()
            commands=[c.args[0] for c in launch.call_args_list]
            self.assertEqual(len(commands),5)
            self.assertEqual(sum('train.py' in c[2] for c in commands),2)
            self.assertEqual(sum('check.py' in c[2] for c in commands),2)
            self.assertIn('summarize.py',commands[-1][2])
            for cmd in commands:
                if 'train.py' in cmd[2]:
                    self.assertEqual(cmd[cmd.index('--num-workers')+1],'2')
            self.assertEqual(json.loads((Path(temp)/'environment.json').read_text())['workers'],2)

            # A worker-0 checkpoint cannot silently stand in for the new worker-2 control.
            stem=f'scale_{MODEL_NAMES[0]}_qrs-v1_seed42'
            (Path(temp)/(stem+'.pt')).touch()
            report=Path(temp)/(stem+'_validation')
            report.mkdir()
            (report/'run.json').write_text(json.dumps(dict(model_name=MODEL_NAMES[0],seed=42,
                max_epochs=40,patience=5,batch_size=128,lr=3e-4,weight_decay=.01,
                num_workers=0,cpu_threads=4,device='cpu')))
            with patch('sys.argv',args), \
                 patch('experiments.archive.temporal_scale.run.subprocess.check_output',return_value='testcommit'), \
                 patch('experiments.archive.temporal_scale.run.subprocess.run') as launch, \
                 self.assertRaisesRegex(ValueError,'Existing run differs'):
                run_pair()
            launch.assert_not_called()

    def test_persistent_workers_reproduce_shuffle_and_jitter_across_epochs(self):
        frame=pd.DataFrame({'patient_id':range(8),'strat_fold':[1]*6+[9]*2},index=range(100,108))
        peaks={str(i):dict(qrs500=[500,1500,2500],source='consensus',n_complete=3) for i in frame.index}
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'signals.npy'
            np.save(path,np.arange(8*12*1000,dtype=np.float32).reshape(8,12,1000))
            expected=None
            for _ in range(2):
                with patch('ecg.beat.preprocessing.read_metadata',return_value=(frame,frame,np.zeros((8,5),np.float32))), \
                     patch('ecg.beat.preprocessing.load_peak_cache',return_value={'records':peaks,'manifest':{}}), \
                     patch('ecg.beat.preprocessing.load_signal_cache',return_value=SimpleNamespace(filename=str(path))):
                    loaders,_,_=build_dataloaders(Path(temp),Path(temp),batch_size=2,num_workers=2,
                        normalization={'method':'train_rms_v1','scale_mv':2.},train_jitter=4)
                self.assertTrue(loaders['train'].persistent_workers)
                self.assertEqual(loaders['val'].dataset.jitter,0)
                batches=[[(b['ecg_id'],b['beats']) for b in loaders['train']] for _ in range(2)]
                if expected is not None:
                    for left_epoch,right_epoch in zip(expected,batches):
                        for (ids,beats),(other_ids,other_beats) in zip(left_epoch,right_epoch):
                            self.assertEqual(ids,other_ids)
                            torch.testing.assert_close(beats,other_beats,atol=0,rtol=0)
                expected=batches
                del loaders

    def test_post_training_summary_and_settings_guard(self):
        y=np.tile(np.eye(5),(6,1))
        frame=pd.DataFrame({'true_'+c:y[:,k] for k,c in enumerate(CLASSES)})
        for k,c in enumerate(CLASSES):
            frame['p_'+c]=.2+.6*y[:,k]
        meta=pd.DataFrame({'patient_id':np.repeat(np.arange(15),2)})
        base=dict(batch_size=128,lr=3e-4,weight_decay=.01,max_epochs=40,patience=5,
                  num_workers=0,cpu_threads=4,device='cpu',
                  parameters=215461,torch_version='test',best_epoch=1,training_seconds=0,
                  history=[dict(epoch=1,val_loss=.5)],validation={'macro_auroc':1.0})
        runs={key:dict(base) for key in ('control','multi')}
        with tempfile.TemporaryDirectory() as temp, \
             patch('experiments.archive.temporal_scale.summarize.load_exports',return_value=(meta,None,None,{'control':frame,'multi':frame},runs)), \
             patch('experiments.archive.temporal_scale.summarize.paired_deltas',side_effect=lambda *a,**k: paired_deltas(*a,repetitions=10,**k)):
            summarize(temp,temp)
            self.assertEqual(len(pd.read_csv(Path(temp)/'comparison.csv')),2)
            runs['multi']['lr']=1e-4
            with self.assertRaisesRegex(ValueError,'Unmatched'):
                summarize(temp,temp)

    def test_robustness_bootstrap_uses_matched_models_and_offsets(self):
        y=np.tile(np.eye(5),(6,1))
        rng=np.random.default_rng(4)
        predictions={o:np.clip(.1+.5*y+rng.normal(0,.2,y.shape),.001,.999) for o in OFFSETS}
        result=robustness_bootstrap(y,{'control':predictions,'multi':predictions},
                                    np.repeat(np.arange(15),2),repetitions=10)
        self.assertEqual(len(result),3)
        self.assertTrue((result[['delta','ci95_low','ci95_high']].to_numpy()==0).all())


if __name__ == '__main__':
    unittest.main()
