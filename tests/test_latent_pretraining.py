import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock,patch

import pandas as pd
import torch

from ecg.beat.models import ApproachAModel
from ecg.beat.run_study import training_commands
from ecg.beat import train
from ecg.beat.summarize_study import validate_run
from experiments.active.latent_pretraining import pretrain
from experiments.active.latent_pretraining.model import (CONFIG,MODEL_NAMES,PRETRAIN_FILE,LatentEncoder,
    LatentModel,sample_pair,vicreg_loss,train_id_hash,initialize_encoder,validate_pretraining,WEIGHTS)
from ecg.beat.cache import PEAK_FILE,CLASSES

torch.set_num_threads(1)


class LatentChecks(unittest.TestCase):
    def test_same_valid_beat_pair_and_equal_record_sampling(self):
        x=torch.arange(4*3*2*8).float().reshape(4,3,2,8)
        mask=torch.tensor([[1,1,1],[0,1,0],[0,0,0],[1,0,1]],dtype=torch.bool)
        batch=dict(beats=x,beats2=x+1000,beat_mask=mask)
        torch.manual_seed(42);a,b=sample_pair(batch)
        self.assertEqual(len(a),3);torch.testing.assert_close(b-a,torch.full_like(a,1000))
        torch.testing.assert_close(a[1],x[1,1])
        torch.manual_seed(42);again,_=sample_pair(batch);torch.testing.assert_close(a,again)
        batch['beat_mask']=torch.zeros_like(mask)
        self.assertEqual(len(sample_pair(batch)[0]),0)

    def test_loss_invariance_variance_covariance_and_gradients(self):
        x=torch.tensor([[-1.,-1.],[-1.,1.],[1.,-1.],[1.,1.]],requires_grad=True)
        loss,parts=vicreg_loss(x,x)
        self.assertEqual(float(loss),0.)  # independent dimensions, sufficient variance
        collapsed=torch.zeros(5,3,requires_grad=True)
        loss,parts=vicreg_loss(collapsed,collapsed)
        self.assertAlmostEqual(float(loss),24.75,places=4)
        torch.manual_seed(7);a=torch.randn(8,4,requires_grad=True);b=torch.randn(8,4,requires_grad=True)
        loss,parts=vicreg_loss(a,b);loss.backward()
        self.assertTrue(torch.isfinite(a.grad).all() and torch.isfinite(b.grad).all())
        self.assertGreater(float(a.grad.abs().sum()),0)
        for bad in (torch.zeros(1,4),torch.zeros(4)):
            with self.assertRaises(ValueError):vicreg_loss(bad,bad)

    def test_original_classifier_and_encoder_gradients(self):
        torch.manual_seed(42);original=ApproachAModel('beat-class-attention-jitter')
        for name in MODEL_NAMES:
            torch.manual_seed(42);model=LatentModel(name)
            self.assertEqual(sum(p.numel() for p in model.parameters()),215461)
            for k,v in original.state_dict().items():torch.testing.assert_close(v,model.state_dict()[k],rtol=0,atol=0)
        ssl=LatentEncoder();loss,_=vicreg_loss(ssl(torch.randn(4,12,80)),ssl(torch.randn(4,12,80)))
        loss.backward()
        for p in (ssl.encoder.features[0].weight,ssl.projector[-1].weight):
            self.assertTrue(torch.isfinite(p.grad).all());self.assertGreater(float(p.grad.abs().sum()),0)

    def test_train_only_transfer_resets_bn_preserves_head_and_rng(self):
        frame=pd.DataFrame({'strat_fold':[1,7]},index=[10,20])
        class Dataset(SimpleNamespace):
            def __len__(self):return len(self.frame)
        dataset=Dataset(frame=frame,normalization={'scale_mv':.2})
        encoder=LatentEncoder().encoder
        encoder.features[1].running_mean.fill_(9)
        values=dict(loss=1.,invariance=0.,variance=0.,covariance=1.,mean_std=1.)
        state=dict(config=CONFIG,epochs_completed=20,history=[dict(epoch=e,**values) for e in range(1,21)],
            encoder=encoder.state_dict(),normalization=dataset.normalization,qrs_manifest={},qrs_cache_sha256='abc',
            train_id_sha256=train_id_hash(frame),train_records=2,training_seconds=3.)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/PRETRAIN_FILE;torch.save(state,path)
            model=LatentModel(MODEL_NAMES[1]);head=model.head.weight.clone();rng=torch.get_rng_state()
            initialize_encoder(model,MODEL_NAMES[1],path,dataset,{},'abc')
            torch.testing.assert_close(head,model.head.weight,rtol=0,atol=0)
            self.assertTrue(torch.equal(rng,torch.get_rng_state()))
            self.assertEqual(int(model.local.encoder.features[1].running_mean.count_nonzero()),0)
            with self.assertRaises(ValueError):initialize_encoder(model,MODEL_NAMES[1],path,dataset,{},'wrong')
            with self.assertRaises(ValueError):initialize_encoder(model,MODEL_NAMES[0],path,dataset,{},'abc')
        with self.assertRaises(ValueError):train_id_hash(frame.assign(strat_fold=[1,8]))
        state['epochs_completed']=19
        with self.assertRaises(ValueError):validate_pretraining(state)

    def test_fixed_pretraining_never_iterates_validation(self):
        class Data:
            frame=pd.DataFrame({'strat_fold':[1,7]},index=[10,20])
            normalization={'scale_mv':.2}
            def __len__(self):return 2
        class Loader(list):dataset=Data()
        class Forbidden:
            def __iter__(self):raise AssertionError('No validation access in pretraining')
        loader=Loader([None]);values=dict(loss=1.,invariance=0.,variance=0.,covariance=1.,mean_std=1.)
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp)/PEAK_FILE).write_text('{}')
            with patch('sys.argv',['pretrain','--cache-dir',tmp,'--output-dir',tmp]), \
                 patch.object(pretrain,'build_dataloaders',return_value=({'train':loader,'val':Forbidden()},[],{})) as build, \
                 patch.object(pretrain,'latent_epoch',return_value=values) as epoch,patch.object(pretrain,'tqdm'):
                pretrain.main()
            self.assertEqual(epoch.call_count,20)
            self.assertEqual(build.call_args.kwargs['validation_fold'],8)
            self.assertTrue(build.call_args.kwargs['paired_train'])
            state=torch.load(Path(tmp)/PRETRAIN_FILE,map_location='cpu');validate_pretraining(state)

    def test_training_commands_pass_fold_and_source_only_to_candidate(self):
        commands=training_commands('data','cache','out',2,'ssl')
        self.assertEqual(len(commands),2)
        for cmd in commands:self.assertEqual(cmd[cmd.index('--validation-fold')+1],'8')
        self.assertNotIn('--encoder-checkpoint',commands[0])
        self.assertEqual(Path(commands[1][commands[1].index('--encoder-checkpoint')+1]).name,PRETRAIN_FILE)

    def test_downstream_export_uses_fold8_and_shared_head_hash(self):
        class Loader(list):
            dataset=SimpleNamespace(normalization=dict(method='train_rms_v1',scale_mv=.2,
                                                        fit_split='labeled_train_folds_1_to_7'))
        def epoch(model,loader,device,criterion,optimizer=None,progress=None,postfix=None,metric_name='val',consistency_weight=None,components=None):
            if optimizer is not None:components.update(train_bce=.4,train_js=.01);return .41
            return .3
        def evaluate(model,loader,device,folder,**kwargs):
            self.assertEqual(kwargs['split'],'fold8');folder.mkdir(parents=True)
            return {'overall':{'macro_auroc':.5}}
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp)/PEAK_FILE).write_text('{}')
            with patch('sys.argv',['train','--model',MODEL_NAMES[0],'--cache-dir',tmp,'--output-dir',tmp]), \
                 patch.object(train,'build_dataloaders',return_value=(dict(train=Loader([None]),val=Loader([None])),CLASSES,{})) as build, \
                 patch.object(train,'epoch_loss',side_effect=epoch),patch.object(train,'evaluate_model',side_effect=evaluate), \
                 patch.object(train,'tqdm'),patch.object(torch,'get_num_threads',return_value=4),patch.object(torch.cuda,'is_available',return_value=False):
                train.main(LatentModel,MODEL_NAMES,'ssl',WEIGHTS)
            import json
            run=json.loads(next(Path(tmp).glob('*_validation/run.json')).read_text())
            validate_run(run,MODEL_NAMES[0],'ssl')
            self.assertEqual(run['latent']['validation_fold'],8)
            self.assertEqual(build.call_args.kwargs['validation_fold'],8)
            self.assertEqual(len(run['shared_initial_state_sha256']),64)


if __name__=='__main__':unittest.main()
