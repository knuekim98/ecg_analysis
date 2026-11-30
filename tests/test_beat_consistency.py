"""Two-view data/loss/protocol checks. No optimizer steps or model fitting."""
import json
import math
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
from ecg.beat.consistency import ConsistencyModel, MODEL_NAMES, WEIGHTS, bernoulli_js, paired_loss
from ecg.beat.models import ApproachAModel
from ecg.beat.preprocessing import BeatDataset, build_dataloaders, collate_records
from ecg.beat.run_study import main as run_pair, training_commands
from ecg.beat.summarize_study import checkpoint_stem, summarize, validate_run
from ecg.beat.analysis import paired_deltas
from tests.test_beat_system import records

torch.set_num_threads(1)


class ConsistencyChecks(unittest.TestCase):
    def test_initialization_single_view_inference_and_two_forward_bn(self):
        torch.manual_seed(42)
        original=ApproachAModel('beat-class-attention-jitter').eval()
        rng=torch.random.get_rng_state()
        batch=collate_records(records())
        batch['beats2']=batch['beats']*.9
        for name in MODEL_NAMES:
            torch.manual_seed(42)
            model=ConsistencyModel(name).eval()
            self.assertEqual(sum(p.numel() for p in model.parameters()),215461)
            self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))
            for key,value in original.state_dict().items():
                torch.testing.assert_close(value,model.state_dict()[key],rtol=0,atol=0)
            torch.testing.assert_close(model(batch),original(batch),rtol=0,atol=0)
            model.train()
            loss,bce,js=paired_loss(model,batch,torch.nn.BCEWithLogitsLoss(),WEIGHTS[name])
            torch.testing.assert_close(loss,bce+WEIGHTS[name]*js)
            loss.backward()  # Connectivity only; no optimizer or weight update.
            self.assertEqual(int(model.local.encoder.features[1].num_batches_tracked),2)
            self.assertTrue(torch.isfinite(model.head.weight.grad).all())
            self.assertGreater(float(model.head.weight.grad.abs().sum()),0)

    def test_js_binary_formula_symmetry_extremes_and_both_gradients(self):
        a=torch.tensor([[.2,-1.,2.,.7,-.5]],dtype=torch.float64,requires_grad=True)
        b=torch.tensor([[-1.,.6,1.,-.2,.8]],dtype=torch.float64,requires_grad=True)
        value=bernoulli_js(a,b)
        p,q=a.sigmoid(),b.sigmoid()
        m=(p+q)/2
        expected=.5*(p*(p/m).log()+(1-p)*((1-p)/(1-m)).log()
                     +q*(q/m).log()+(1-q)*((1-q)/(1-m)).log()).mean()
        torch.testing.assert_close(value,expected)
        torch.testing.assert_close(value,bernoulli_js(b,a))
        self.assertLess(float(bernoulli_js(a,a)),1e-14)
        value.backward()
        for tensor in (a,b):
            self.assertTrue(torch.isfinite(tensor.grad).all())
            self.assertGreater(float(tensor.grad.abs().sum()),0)
        extreme=torch.tensor([[-1000.,1000.]],requires_grad=True)
        js=bernoulli_js(extreme,-extreme)
        self.assertAlmostEqual(float(js),math.log(2),places=6)
        js.backward()
        self.assertTrue(torch.isfinite(extreme.grad).all())

    def test_epoch_reports_record_weighted_components(self):
        class LogitsModel(torch.nn.Module):
            def forward(self,batch):
                return batch['beats']
        batches=[dict(beats=torch.full((n,5),value),beats2=torch.full((n,5),-value),
                      labels=torch.zeros(n,5)) for n,value in ((3,.3),(1,2.))]
        criterion=torch.nn.BCEWithLogitsLoss()
        for weight in (0.,1.):
            components={}
            total=train.epoch_loss(LogitsModel(),batches,torch.device('cpu'),criterion,
                                  consistency_weight=weight,components=components)
            expected=[paired_loss(LogitsModel(),b,criterion,weight) for b in batches]
            for k,key in enumerate(('train_loss','train_bce','train_js')):
                value=(float(expected[0][k])*3+float(expected[1][k]))/4
                self.assertAlmostEqual(total if k==0 else components[key],value,places=6)

    def test_record_shared_offsets_clipping_timing_labels_and_empty_crops(self):
        frame=pd.DataFrame(index=[100,101])
        peaks={'100':dict(qrs500=[150,2500,4750],source='consensus',n_complete=3),
               '101':dict(qrs500=[],source='few_or_no_beats',n_complete=0)}
        dataset=BeatDataset(frame,np.eye(5,dtype=np.float32)[:2],np.array([0,1]),'unused',peaks,
                            dict(method='train_rms_v1',scale_mv=2.),paired=True)
        raw=np.arange(1000,dtype=np.float32)[None,:]+1000*np.arange(12,dtype=np.float32)[:,None]
        dataset.signals=np.stack((raw,raw))
        with patch('numpy.random.randint',return_value=np.array([-4,4])):
            row,empty=dataset[0],dataset[1]
        np.testing.assert_array_equal(row['beats'][:,0,0],[0,233,458])
        np.testing.assert_array_equal(row['beats2'][:,0,0],[2,237,460])
        np.testing.assert_array_equal(row['beats'][:,1]-row['beats'][:,0],500)
        torch.testing.assert_close(row['labels'],torch.tensor([1.,0,0,0,0]))
        dataset.paired=False
        torch.testing.assert_close(row['timing'],dataset[0]['timing'])
        batch=collate_records([row,empty])
        self.assertEqual(tuple(batch['beats2'].shape),(2,3,12,80))
        self.assertEqual(int(batch['beat_mask'][1].sum()),0)
        self.assertEqual(int(batch['beats2'][1].count_nonzero()),0)
        with self.assertRaisesRegex(ValueError,'identical tokens'):
            collate_records([dict(row,beats2=row['beats2'][:1])])

    def test_two_worker_two_epoch_views_repeat_and_validation_stays_single(self):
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
                        normalization={'method':'train_rms_v1','scale_mv':2.},paired_train=True)
                self.assertTrue(loaders['train'].dataset.paired)
                self.assertFalse(loaders['val'].dataset.paired)
                batches=[[(b['ecg_id'],b['beats'],b['beats2']) for b in loaders['train']] for _ in range(2)]
                self.assertTrue(any(not torch.equal(a,b) for epoch in batches for _,a,b in epoch))
                if expected is not None:
                    for left,right in zip(expected,batches):
                        for (ids,a,b),(ids2,a2,b2) in zip(left,right):
                            self.assertEqual(ids,ids2)
                            torch.testing.assert_close(a,a2,atol=0,rtol=0)
                            torch.testing.assert_close(b,b2,atol=0,rtol=0)
                expected=batches
                del loaders

    def test_training_protocol_selection_and_components_without_training(self):
        class Loader(list):
            dataset=SimpleNamespace(normalization={'method':'train_rms_v1','scale_mv':.2})
        loaders={'train':Loader([None]),'val':Loader([None])}
        hashes=[]
        for name in MODEL_NAMES:
            calls=[]
            def load(*args,**kwargs):
                self.assertTrue(kwargs['paired_train']);self.assertEqual(kwargs['train_jitter'],0)
                torch.manual_seed(42)
                return loaders,CLASSES,{}
            def epoch(model,loader,device,criterion,optimizer=None,progress=None,postfix=None,
                      metric_name='val',consistency_weight=None,components=None):
                if optimizer is not None:
                    self.assertEqual(consistency_weight,WEIGHTS[name])
                    components.update(train_bce=.4,train_js=.1)
                    return .4+WEIGHTS[name]*.1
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
                    train.main(ConsistencyModel,MODEL_NAMES,family='consistency')
                run=json.loads((Path(temp)/(checkpoint_stem(name)+'_validation')/'run.json').read_text())
                validate_run(run,name)
                self.assertEqual(run['best_epoch'],2)
                self.assertEqual(len(run['history']),7)
                self.assertTrue((Path(temp)/(checkpoint_stem(name)+'.pt')).exists())
                hashes.append(run['initial_state_sha256'])
                optimizer.step.assert_not_called()
        self.assertEqual(hashes[0],hashes[1])

    def test_runner_and_notebook_dispatch_without_launching_training(self):
        with tempfile.TemporaryDirectory() as temp:
            (Path(temp)/PEAK_FILE).write_text('{}')
            args=['runner','--data-dir',temp,'--cache-dir',temp,'--output-dir',temp,'--num-workers','2']
            with patch('sys.argv',args),patch('ecg.beat.run_study.subprocess.check_output',return_value='test'), \
                 patch('ecg.beat.run_study.subprocess.run') as launch:
                run_pair()
            commands=[c.args[0] for c in launch.call_args_list]
            self.assertEqual(len(commands),5)
            self.assertEqual(commands[0],training_commands(temp,temp,temp,2)[0])
            self.assertEqual(commands[2],training_commands(temp,temp,temp,2)[1])
            self.assertIn('check.py',commands[1][2])
            self.assertIn('summarize.py',commands[-1][2])
        nb=json.loads((Path(__file__).resolve().parents[1]/'experiments/reference/crop_consistency/colab.ipynb').read_text(encoding='utf-8'))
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
        self.assertIn('experiments/reference/crop_consistency/run.py',command)
        self.assertEqual(command[command.index('--num-workers')+1],'2')
        self.assertNotIn('--alignment',command)

    def test_summary_checks_matched_settings_and_alignment(self):
        y=np.tile(np.eye(5),(6,1))
        frame=pd.DataFrame({'true_'+c:y[:,k] for k,c in enumerate(CLASSES)})
        for k,c in enumerate(CLASSES):
            frame['p_'+c]=.2+.6*y[:,k]
        meta=pd.DataFrame({'patient_id':np.repeat(np.arange(15),2)})
        runs={}
        for key,name in zip(('control','js'),MODEL_NAMES):
            runs[key]=dict(family='consistency',model_name=name,seed=42,parameters=215461,batch_size=128,
                lr=3e-4,weight_decay=.01,max_epochs=40,patience=5,cpu_threads=4,num_workers=2,device='cpu',
                torch_version='test',initial_state_sha256='same',best_epoch=1,training_seconds=0,
                augmentation=dict(train_record_crop_samples_100hz=4,train_views=2,validation_jitter_samples=0,edge_policy='clip_keep_tokens'),
                consistency=dict(weight=WEIGHTS[name],divergence='mean_bernoulli_js',forward_order='view1_then_view2',bn_updates_per_step=2),
                history=[dict(epoch=1,val_loss=.5,train_bce=.4,train_js=.1,train_loss=.4+.1*WEIGHTS[name])],
                validation={'macro_auroc':1.})
        with tempfile.TemporaryDirectory() as temp, \
             patch('ecg.beat.summarize_study.load_exports',return_value=(meta,None,None,dict(control=frame,js=frame),runs)), \
             patch('ecg.beat.summarize_study.paired_deltas',side_effect=lambda *a,**kw:paired_deltas(*a,repetitions=10,**kw)):
            for name in MODEL_NAMES:
                folder=Path(temp)/(checkpoint_stem(name)+'_alignment');folder.mkdir()
                for offset in (-40,-20,0,20,40):
                    frame.assign(n_beats=3).rename_axis('ecg_id').to_csv(folder/f'offset_{offset:+d}ms.csv')
            summarize(temp,temp)
            self.assertEqual(len(pd.read_csv(Path(temp)/'comparison.csv')),2)
            self.assertEqual(set(pd.read_csv(Path(temp)/'per_class.csv')['class']),set(CLASSES))
            self.assertEqual(len(pd.read_csv(Path(temp)/'alignment.csv')),10)
            runs['js']['consistency']['weight']=0
            with self.assertRaisesRegex(ValueError,'protocol'):
                summarize(temp,temp)


if __name__=='__main__':
    unittest.main()
