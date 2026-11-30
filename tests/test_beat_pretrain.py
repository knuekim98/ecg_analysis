"""Masked-pretraining and transfer checks with no real optimizer updates."""
import hashlib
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
from experiments.active.masked_pretraining import pretrain as prepare_pretraining
from ecg.beat.cache import CLASSES, PEAK_FILE
from ecg.beat.consistency import ConsistencyModel
from experiments.active.masked_pretraining.model import (CONFIG, MODEL_NAMES, WEIGHTS, PRETRAIN_FILE, MaskedBeatAutoencoder,
    PretrainModel, mask_beats, masked_loss, train_id_hash, validate_pretraining, initialize_encoder)
from ecg.beat.preprocessing import collate_records
from ecg.beat.run_study import main as run_pair, training_commands
from ecg.beat.summarize_study import checkpoint_stem, validate_run, summarize
from tests.test_beat_system import records

torch.set_num_threads(1)


class TinyDataset:
    normalization={'method':'train_rms_v1','scale_mv':.2}
    frame=pd.DataFrame({'strat_fold':[1,8]},index=[100,101])
    def __len__(self): return len(self.frame)


def source_state():
    model=MaskedBeatAutoencoder()
    with torch.no_grad():
        model.encoder.features[0].weight.add_(.1)
        model.encoder.features[1].running_mean.fill_(7)
    return dict(config=CONFIG,epochs_completed=20,
        history=[dict(epoch=i,masked_mse=.1) for i in range(1,21)],
        encoder=model.encoder.state_dict(),decoder=model.decoder.state_dict(),
        normalization=TinyDataset.normalization,qrs_manifest={},
        qrs_cache_sha256=hashlib.sha256(b'{}').hexdigest(),train_id_sha256=train_id_hash(TinyDataset.frame),
        train_records=2,training_seconds=10.,num_workers=2,torch_version=str(torch.__version__),device='cpu')


class PretrainChecks(unittest.TestCase):
    def test_mask_exact_coverage_shared_leads_and_repeatability(self):
        beats=torch.arange(1.,32*12*80+1).reshape(32,12,80)
        torch.manual_seed(42);corrupted,mask=mask_beats(beats)
        self.assertTrue((mask.sum(1)==40).all())
        self.assertTrue((mask.reshape(32,8,10)==mask.reshape(32,8,10)[:,:,:1]).all())
        torch.testing.assert_close(corrupted,beats*(~mask[:,None,:]))
        torch.manual_seed(42);again,mask2=mask_beats(beats)
        torch.testing.assert_close(corrupted,again,rtol=0,atol=0)
        self.assertTrue(torch.equal(mask,mask2))
        self.assertGreater(len(torch.unique(mask,dim=0)),1)

    def test_loss_is_masked_record_weighted_and_padding_excluded(self):
        class Zero(torch.nn.Module):
            def __init__(self): super().__init__();self.bias=torch.nn.Parameter(torch.tensor(0.))
            def forward(self,x): return torch.zeros_like(x)+self.bias
        beats=torch.full((3,3,12,80),999.)
        beats[0]=1.;beats[1,0]=3.
        valid=torch.tensor([[1,1,1],[1,0,0],[0,0,0]],dtype=torch.bool)
        model=Zero();loss,n=masked_loss(model,beats,valid)
        self.assertEqual(n,2);self.assertAlmostEqual(float(loss),5.)
        loss.backward();self.assertTrue(torch.isfinite(model.bias.grad))
        self.assertEqual(masked_loss(model,beats,torch.zeros_like(valid)),(None,0))
        temporal=torch.zeros(4,80,dtype=torch.bool);temporal[:,:40]=True
        target=beats[valid]
        prediction=target+100*(~temporal[:,None,:])
        with patch('experiments.active.masked_pretraining.model.mask_beats',return_value=(target,temporal)):
            loss,_=masked_loss(lambda x:prediction,beats,valid)
        self.assertEqual(float(loss),0.)  # Visible-sample errors do not enter the objective.

    def test_decoder_gradients_and_control_inference(self):
        batch=collate_records(records())
        model=MaskedBeatAutoencoder()
        loss,n=masked_loss(model,batch['beats'],batch['beat_mask'])
        loss.backward();self.assertEqual(n,6)
        for parameter in (model.encoder.features[0].weight,model.encoder.features[10].weight,model.decoder[-1].weight):
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(float(parameter.grad.abs().sum()),0)
        torch.manual_seed(42);old=ConsistencyModel('beat-two-view-js').eval();rng=torch.get_rng_state()
        for name in MODEL_NAMES:
            torch.manual_seed(42);new=PretrainModel(name).eval()
            self.assertTrue(torch.equal(rng,torch.get_rng_state()))
            self.assertEqual(sum(p.numel() for p in new.parameters()),215461)
            torch.testing.assert_close(new(batch),old(batch),rtol=0,atol=0)

    def test_transfer_resets_bn_preserves_head_rng_and_rejects_wrong_data(self):
        source=source_state()
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/PRETRAIN_FILE;torch.save(source,path)
            torch.manual_seed(42);model=PretrainModel(MODEL_NAMES[1])
            head={k:v.clone() for k,v in model.head.state_dict().items()};rng=torch.get_rng_state()
            result=initialize_encoder(model,MODEL_NAMES[1],path,TinyDataset(),{},source['qrs_cache_sha256'])
            self.assertTrue(torch.equal(rng,torch.get_rng_state()))
            for key,value in head.items(): torch.testing.assert_close(model.head.state_dict()[key],value,rtol=0,atol=0)
            torch.testing.assert_close(model.local.encoder.features[0].weight,source['encoder']['features.0.weight'])
            bn=model.local.encoder.features[1]
            self.assertEqual(int(bn.running_mean.count_nonzero()),0)
            torch.testing.assert_close(bn.running_var,torch.ones_like(bn.running_var))
            self.assertEqual(int(bn.num_batches_tracked),0)
            self.assertTrue(result['bn_reset'])
            with self.assertRaisesRegex(ValueError,'random control'):
                initialize_encoder(model,MODEL_NAMES[0],path,TinyDataset(),{},source['qrs_cache_sha256'])
            with self.assertRaisesRegex(ValueError,'input mismatch'):
                initialize_encoder(model,MODEL_NAMES[1],path,TinyDataset(),{},'different')
            with self.assertRaisesRegex(ValueError,'folds 1-8'):
                train_id_hash(TinyDataset.frame.assign(strat_fold=[1,9]))
            source['epochs_completed']=19
            with self.assertRaisesRegex(ValueError,'incomplete'):
                validate_pretraining(source)

    def test_fixed_pretraining_never_iterates_validation(self):
        class Loader(list): dataset=TinyDataset()
        class Forbidden:
            def __iter__(self): raise AssertionError('Validation must not be read in pretraining')
        loader=Loader([None])
        optimizer=MagicMock();optimizer.step.side_effect=AssertionError('No real training')
        with tempfile.TemporaryDirectory() as temp:
            (Path(temp)/PEAK_FILE).write_text('{}')
            args=['prepare','--cache-dir',temp,'--output-dir',temp,'--num-workers','2']
            with patch('sys.argv',args),patch.object(prepare_pretraining,'build_dataloaders',return_value=({'train':loader,'val':Forbidden()},CLASSES,{})), \
                 patch.object(prepare_pretraining,'reconstruction_epoch',return_value=dict(masked_mse=.1,records_with_beats=2,records_without_beats=0)) as epoch, \
                 patch.object(torch.optim,'AdamW',return_value=optimizer),patch.object(prepare_pretraining,'tqdm'):
                prepare_pretraining.main()
            self.assertEqual(epoch.call_count,20)
            for call in epoch.call_args_list: self.assertIs(call.args[1],loader)
            state=torch.load(Path(temp)/PRETRAIN_FILE,map_location='cpu');validate_pretraining(state)
            self.assertEqual(state['train_id_sha256'],train_id_hash(TinyDataset.frame))
            self.assertTrue((Path(temp)/'pretraining.json').exists())
            optimizer.step.assert_not_called()

    def test_reconstruction_epoch_aggregates_nonempty_records_without_weight_updates(self):
        model=torch.nn.Linear(1,1)
        before=model.weight.detach().clone()
        batches=[dict(beats=torch.zeros(n,1,12,80),beat_mask=torch.ones(n,1,dtype=torch.bool)) for n in (3,2,1)]
        optimizer=MagicMock()
        values=[(model.weight.sum()*0+2.,2),(None,0),(model.weight.sum()*0+5.,1)]
        progress=MagicMock()
        with patch.object(prepare_pretraining,'masked_loss',side_effect=values):
            result=prepare_pretraining.reconstruction_epoch(model,batches,torch.device('cpu'),optimizer,progress)
        self.assertEqual(result,dict(masked_mse=3.,records_with_beats=3,records_without_beats=3))
        self.assertEqual(optimizer.step.call_count,2)
        self.assertEqual(progress.update.call_count,3)
        torch.testing.assert_close(model.weight,before,rtol=0,atol=0)

    def test_downstream_protocol_and_summary_without_training(self):
        class Loader(list): dataset=TinyDataset()
        loaders={'train':Loader([None]),'val':Loader([None])}
        runs={}
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);(root/PEAK_FILE).write_text('{}');source=root/PRETRAIN_FILE;torch.save(source_state(),source)
            for key,name in zip(('control','masked'),MODEL_NAMES):
                calls=[]
                def load(*args,**kwargs):
                    self.assertTrue(kwargs['paired_train']);torch.manual_seed(42)
                    return loaders,CLASSES,{}
                def epoch(model,loader,device,criterion,optimizer=None,progress=None,postfix=None,metric_name='val',consistency_weight=None,components=None):
                    if optimizer is not None:
                        self.assertEqual(consistency_weight,1.);components.update(train_bce=.4,train_js=.1);return .5
                    self.assertIsNone(consistency_weight);calls.append(1);return .3 if len(calls)==2 else .5
                def evaluate(model,loader,device,output,**kwargs):
                    Path(output).mkdir(parents=True);return {'overall':{'macro_auroc':1.}}
                args=['train','--model',name,'--cache-dir',temp,'--output-dir',temp,'--num-workers','2']
                if key=='masked': args+=['--encoder-checkpoint',str(source)]
                optimizer=MagicMock(param_groups=[{'lr':3e-4}]);optimizer.step.side_effect=AssertionError('No real training')
                with patch('sys.argv',args),patch.object(train,'build_dataloaders',side_effect=load), \
                     patch.object(train,'epoch_loss',side_effect=epoch),patch.object(train,'evaluate_model',side_effect=evaluate), \
                     patch.object(train,'tqdm'),patch.object(torch.optim,'AdamW',return_value=optimizer),patch.object(torch,'get_num_threads',return_value=4):
                    train.main(PretrainModel,MODEL_NAMES,family='pretrain',pair_weights=WEIGHTS)
                stem=checkpoint_stem(name,'pretrain');run=json.loads((root/(stem+'_validation')/'run.json').read_text())
                validate_run(run,name,'pretrain');self.assertEqual(run['best_epoch'],2);self.assertEqual(len(run['history']),7)
                PretrainModel(name).load_state_dict(torch.load(root/(stem+'.pt'),map_location='cpu')['model'],strict=True)
                optimizer.step.assert_not_called();runs[key]=run
            self.assertNotEqual(runs['control']['initial_state_sha256'],runs['masked']['initial_state_sha256'])
            self.assertEqual(runs['control']['shared_initial_state_sha256'],runs['masked']['shared_initial_state_sha256'])
            y=np.tile(np.eye(5),(2,1));frame=pd.DataFrame({'true_'+c:y[:,k] for k,c in enumerate(CLASSES)})
            for k,c in enumerate(CLASSES): frame['p_'+c]=.2+.6*y[:,k]
            for name in MODEL_NAMES:
                folder=root/(checkpoint_stem(name,'pretrain')+'_alignment');folder.mkdir()
                for offset in (-40,-20,0,20,40): frame.assign(n_beats=3).rename_axis('ecg_id').to_csv(folder/f'offset_{offset:+d}ms.csv')
            meta=pd.DataFrame({'patient_id':np.arange(len(y))})
            with patch('ecg.beat.summarize_study.load_exports',return_value=(meta,None,None,dict(control=frame,masked=frame),runs)), \
                 patch('ecg.beat.summarize_study.paired_deltas',return_value=pd.DataFrame()) as bootstrap:
                summarize(temp,temp,'pretrain')
            self.assertEqual(bootstrap.call_args.kwargs['contrasts'],[('masked','control')])
            summary=pd.read_csv(root/'comparison.csv')
            self.assertEqual(summary.pretraining_seconds.tolist(),[0.,10.])
            np.testing.assert_allclose(summary.total_training_seconds,summary.training_seconds+summary.pretraining_seconds)

    def test_runner_and_notebook_dispatch(self):
        with tempfile.TemporaryDirectory() as temp:
            (Path(temp)/PEAK_FILE).write_text('{}')
            def launch(command,**kwargs):
                if 'pretrain.py' in command[2]: torch.save(source_state(),Path(temp)/PRETRAIN_FILE)
            args=['run','--data-dir',temp,'--cache-dir',temp,'--output-dir',temp,'--num-workers','2']
            with patch('sys.argv',args),patch('ecg.beat.run_study.subprocess.check_output',return_value='test'), \
                 patch('ecg.beat.run_study.subprocess.run',side_effect=launch) as calls:
                run_pair(study='pretrain')
            commands=[c.args[0] for c in calls.call_args_list];self.assertEqual(len(commands),6)
            expected=training_commands(temp,temp,temp,2,'pretrain')
            self.assertEqual(commands[1],expected[0]);self.assertEqual(commands[3],expected[1])
            self.assertNotIn('--encoder-checkpoint',commands[1]);self.assertIn('--encoder-checkpoint',commands[3])
        nb=json.loads((Path(__file__).resolve().parents[1]/'experiments/active/masked_pretraining/colab.ipynb').read_text(encoding='utf-8'))
        self.assertIn("'masked_pretraining'",''.join(nb['cells'][1]['source']))
        for cell in nb['cells']:
            if cell['cell_type']=='code':
                self.assertEqual(cell['outputs'],[])
                compile('\n'.join(l for l in ''.join(cell['source']).splitlines() if not l.startswith('%')),'<cell>','exec')
        scope=dict(DRIVE_DATA='data',CACHE_DIR='cache',LOCAL_CACHE_DIR='local',OUTPUT_DIR='output',NUM_WORKERS=2)
        with patch('ecg.beat.cache.read_metadata',return_value=(None,None,None)),patch('ecg.baseline.cache_utils.load_signal_cache'), \
             patch('shutil.copy2'),patch('ecg.beat.notebook.run_live') as launch:
            exec(''.join(nb['cells'][3]['source']),scope)
        self.assertIn('experiments/active/masked_pretraining/run.py',launch.call_args.args[0])


if __name__=='__main__':
    unittest.main()
