"""Readout comparison checks; synthetic gradients/mocked orchestration, no fitting."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import torch

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ecg.beat import train
from ecg.beat.cache import CLASSES, PEAK_FILE
from ecg.beat.consistency import ConsistencyModel, paired_loss
from experiments.archive.coarse_readout.model import CoarseReadout, ReadoutModel, MODEL_NAMES, PARAMETERS, WEIGHTS, PROJECTION_PREFIX, READOUT_CONFIGS
from ecg.beat.preprocessing import collate_records
from ecg.beat.run_study import main as run_pair, training_commands
from ecg.beat.summarize_study import checkpoint_stem, summarize, validate_run
from tests.test_beat_system import records

torch.set_num_threads(1)


class ReadoutChecks(unittest.TestCase):
    def test_shared_initialization_rng_control_equivalence_and_masked_gradients(self):
        torch.manual_seed(42)
        original=ConsistencyModel('beat-two-view-js').eval()
        rng=torch.random.get_rng_state()
        batch=collate_records(records())
        batch['beats2']=batch['beats']*.9
        for name in MODEL_NAMES:
            torch.manual_seed(42)
            model=ReadoutModel(name).eval()
            self.assertEqual(sum(p.numel() for p in model.parameters()),PARAMETERS[name])
            self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))
            for key,value in original.state_dict().items():
                if not key.startswith(PROJECTION_PREFIX) or name==MODEL_NAMES[0]:
                    torch.testing.assert_close(value,model.state_dict()[key],rtol=0,atol=0)
            if name==MODEL_NAMES[0]:
                torch.testing.assert_close(model(batch),original(batch),rtol=0,atol=0)
            padded=batch['beats'].clone();padded[~batch['beat_mask']]=999
            torch.testing.assert_close(model(batch),model({**batch,'beats':padded}),rtol=0,atol=0)
            self.assertTrue(torch.isfinite(model(batch)).all())
            model.train()
            loss,_,_=paired_loss(model,batch,torch.nn.BCEWithLogitsLoss(),WEIGHTS[name])
            loss.backward()
            for layer in (model.local.encoder.features[0],model.local.encoder.features[10],model.head):
                self.assertTrue(torch.isfinite(layer.weight.grad).all())
                self.assertGreater(float(layer.weight.grad.abs().sum()),0)
            self.assertEqual(int(model.local.encoder.features[1].num_batches_tracked),2)

    def test_coarse_features_keep_bin_order_and_peak_but_discard_within_bin_position(self):
        x=torch.arange(20.,requires_grad=True).reshape(1,1,20)
        pool=CoarseReadout()
        actual=pool(x)
        expected=torch.tensor([[1.5,5.5,9.5,13.5,17.5,3.,7.,11.,15.,19.]])
        torch.testing.assert_close(actual,expected)
        torch.testing.assert_close(pool(x.reshape(1,1,5,4).flip(-1).flatten(2)),actual)
        self.assertFalse(torch.equal(pool(x.flip(-1)),actual))
        peak=torch.zeros(1,1,20);peak[0,0,0]=8
        self.assertEqual(float(pool(peak)[0,0]),2.)
        self.assertEqual(float(pool(peak)[0,5]),8.)
        self.assertEqual(tuple(pool(torch.zeros(2,64,20)).shape),(2,640))

    def test_training_metadata_and_selection_without_optimizer_steps(self):
        class Loader(list):
            dataset=SimpleNamespace(normalization={'method':'train_rms_v1','scale_mv':.2})
        loaders={'train':Loader([None]),'val':Loader([None])}
        full_hashes,shared_hashes=[],[]
        for name in MODEL_NAMES:
            calls=[]
            def load(*args,**kwargs):
                self.assertTrue(kwargs['paired_train']);self.assertEqual(kwargs['train_jitter'],0)
                torch.manual_seed(42)
                return loaders,CLASSES,{}
            def epoch(model,loader,device,criterion,optimizer=None,progress=None,postfix=None,
                      metric_name='val',consistency_weight=None,components=None):
                if optimizer is not None:
                    self.assertEqual(consistency_weight,1.)
                    components.update(train_bce=.4,train_js=.1)
                    return .5
                self.assertIsNone(consistency_weight)
                calls.append(1)
                return .3 if len(calls)==2 else .5
            def evaluate(model,loader,device,output,**kwargs):
                Path(output).mkdir(parents=True)
                return {'overall':{'macro_auroc':.5}}
            with tempfile.TemporaryDirectory() as temp:
                (Path(temp)/PEAK_FILE).write_text('{}')
                args=['train','--model',name,'--cache-dir',temp,'--output-dir',temp,'--num-workers','2']
                optimizer=MagicMock(param_groups=[{'lr':3e-4}])
                optimizer.step.side_effect=AssertionError('No optimizer steps permitted')
                with patch('sys.argv',args),patch.object(train,'build_dataloaders',side_effect=load), \
                     patch.object(train,'epoch_loss',side_effect=epoch),patch.object(train,'evaluate_model',side_effect=evaluate), \
                     patch.object(train,'tqdm'),patch.object(torch.optim,'AdamW',return_value=optimizer), \
                     patch.object(torch,'get_num_threads',return_value=4):
                    train.main(ReadoutModel,MODEL_NAMES,family='readout',pair_weights=WEIGHTS)
                stem=checkpoint_stem(name,'readout')
                run=json.loads((Path(temp)/(stem+'_validation')/'run.json').read_text())
                validate_run(run,name,'readout')
                self.assertEqual(run['best_epoch'],2)
                self.assertEqual(len(run['history']),7)
                state=torch.load(Path(temp)/(stem+'.pt'),map_location='cpu')
                ReadoutModel(name).load_state_dict(state['model'],strict=True)
                full_hashes.append(run['initial_state_sha256'])
                shared_hashes.append(run['shared_initial_state_sha256'])
                optimizer.step.assert_not_called()
                run['readout']['projection_input']=-1
                with self.assertRaisesRegex(ValueError,'protocol'):
                    validate_run(run,name,'readout')
        self.assertNotEqual(*full_hashes)
        self.assertEqual(*shared_hashes)

    def test_runner_and_notebook_without_launching_training(self):
        with tempfile.TemporaryDirectory() as temp:
            (Path(temp)/PEAK_FILE).write_text('{}')
            args=['runner','--data-dir',temp,'--cache-dir',temp,'--output-dir',temp,'--num-workers','2']
            with patch('sys.argv',args),patch('ecg.beat.run_study.subprocess.check_output',return_value='test'), \
                 patch('ecg.beat.run_study.subprocess.run') as launch:
                run_pair(study='readout')
            commands=[c.args[0] for c in launch.call_args_list]
            self.assertEqual(len(commands),5)
            self.assertEqual(commands[0],training_commands(temp,temp,temp,2,'readout')[0])
            self.assertEqual(commands[2],training_commands(temp,temp,temp,2,'readout')[1])
            self.assertIn('check.py',commands[1][2])
            self.assertIn('summarize.py',commands[-1][2])
            self.assertEqual(json.loads((Path(temp)/'environment.json').read_text())['protocol'],'coarse_readout_v1')
        nb=json.loads((Path(__file__).resolve().parents[1]/'experiments/archive/coarse_readout/colab.ipynb').read_text(encoding='utf-8'))
        self.assertIn("'coarse_readout'",''.join(nb['cells'][1]['source']))
        for cell in nb['cells']:
            if cell['cell_type']=='code':
                self.assertEqual(cell['outputs'],[])
                compile('\n'.join(l for l in ''.join(cell['source']).splitlines() if not l.startswith('%')),'<cell>','exec')
        scope=dict(DRIVE_DATA='data',CACHE_DIR='cache',LOCAL_CACHE_DIR='local',OUTPUT_DIR='output',NUM_WORKERS=2)
        with patch('ecg.beat.cache.read_metadata',return_value=(None,None,None)), \
             patch('ecg.baseline.cache_utils.load_signal_cache'),patch('shutil.copy2'), \
             patch('ecg.beat.notebook.run_live') as launch:
            exec(''.join(nb['cells'][3]['source']),scope)
        command=launch.call_args.args[0]
        self.assertIn('experiments/archive/coarse_readout/run.py',command)
        self.assertEqual(command[command.index('--num-workers')+1],'2')

    def test_summary_allows_different_projections_but_requires_shared_weights(self):
        y=np.tile(np.eye(5),(2,1))
        frame=pd.DataFrame({'true_'+c:y[:,k] for k,c in enumerate(CLASSES)})
        for k,c in enumerate(CLASSES):
            frame['p_'+c]=.2+.6*y[:,k]
        meta=pd.DataFrame({'patient_id':np.arange(len(y))})
        runs={}
        for key,name in zip(('control','coarse'),MODEL_NAMES):
            runs[key]=dict(family='readout',model_name=name,seed=42,parameters=PARAMETERS[name],batch_size=128,
                lr=3e-4,weight_decay=.01,max_epochs=40,patience=5,cpu_threads=4,num_workers=2,device='cpu',
                torch_version='test',initial_state_sha256=key,shared_initial_state_sha256='same',
                best_epoch=1,training_seconds=0,readout=READOUT_CONFIGS[name],
                augmentation=dict(train_record_crop_samples_100hz=4,train_views=2,validation_jitter_samples=0,edge_policy='clip_keep_tokens'),
                consistency=dict(weight=1.,divergence='mean_bernoulli_js',forward_order='view1_then_view2',bn_updates_per_step=2),
                history=[dict(epoch=1,val_loss=.5,train_bce=.4,train_js=.1,train_loss=.5)],
                validation={'macro_auroc':1.})
        with tempfile.TemporaryDirectory() as temp, \
             patch('ecg.beat.summarize_study.load_exports',return_value=(meta,None,None,dict(control=frame,coarse=frame),runs)), \
             patch('ecg.beat.summarize_study.paired_deltas',return_value=pd.DataFrame()) as bootstrap:
            for name in MODEL_NAMES:
                folder=Path(temp)/(checkpoint_stem(name,'readout')+'_alignment');folder.mkdir()
                for offset in (-40,-20,0,20,40):
                    frame.assign(n_beats=3).rename_axis('ecg_id').to_csv(folder/f'offset_{offset:+d}ms.csv')
            summarize(temp,temp,'readout')
            self.assertEqual(bootstrap.call_args.kwargs['contrasts'],[('coarse','control')])
            result=pd.read_csv(Path(temp)/'comparison.csv')
            self.assertEqual(result.parameters.tolist(),[215461,133541])
            self.assertEqual(len(pd.read_csv(Path(temp)/'alignment.csv')),10)
            runs['coarse']['shared_initial_state_sha256']='different'
            with self.assertRaisesRegex(ValueError,'Unmatched shared'):
                summarize(temp,temp,'readout')


if __name__=='__main__':
    unittest.main()
