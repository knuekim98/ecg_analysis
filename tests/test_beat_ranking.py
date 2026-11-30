"""Ranking direction/reduction, matched control, protocol and fold dispatch."""
import copy
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import torch
from ecg.beat.cache import PEAK_FILE
from ecg.beat.consistency import ConsistencyModel, paired_loss
from ecg.beat.preprocessing import collate_records
from ecg.beat.run_study import main, training_commands
from ecg.beat.summarize_study import validate_run
from ecg.beat.train import epoch_loss
from ecg.beat import train
from experiments.active.ranking_loss.loss import pairwise_logistic
from experiments.active.ranking_loss.model import RankingModel, MODEL_NAMES, ranking_settings
from tests.test_beat_system import records

torch.set_num_threads(1)


class RankingChecks(unittest.TestCase):
    def test_exact_pair_formula_class_balance_and_shift_invariance(self):
        z=torch.tensor([[2.,-1.,0.],[1.,2.,1.],[-2.,.5,2.]],dtype=torch.float64,requires_grad=True)
        y=torch.tensor([[1.,0.,1.],[1.,1.,1.],[0.,0.,1.]])
        expected=(torch.nn.functional.softplus(torch.tensor([-4.,-3.],dtype=torch.float64)).mean()
                  +torch.nn.functional.softplus(torch.tensor([-3.,-1.5],dtype=torch.float64)).mean())/3
        loss=pairwise_logistic(z,y)
        torch.testing.assert_close(loss,expected)
        torch.testing.assert_close(loss,pairwise_logistic(z+torch.tensor([8.,-10.,7.]),y))
        loss.backward()
        self.assertTrue((z.grad[y==1]<=0).all())
        self.assertTrue((z.grad[y==0]>=0).all())
        self.assertEqual(float(z.grad[:,2].abs().sum()),0.)

    def test_missing_pairs_ties_extremes_and_shape(self):
        labels=torch.tensor([[1.,0.],[0.,1.]])
        ties=torch.zeros(2,2,requires_grad=True)
        self.assertAlmostEqual(float(pairwise_logistic(ties,labels)),math.log(2),places=6)
        for y in (torch.ones(2,2),torch.zeros(2,2)):
            loss=pairwise_logistic(ties,y)
            self.assertEqual(float(loss),0.)
            torch.testing.assert_close(torch.autograd.grad(loss,ties)[0],torch.zeros_like(ties))
        extremes=torch.tensor([[-1000.,1000.],[1000.,-1000.]],requires_grad=True)
        bad=pairwise_logistic(extremes,labels)
        good=pairwise_logistic(-extremes,labels)
        self.assertGreater(float(bad),float(good))
        bad.backward();self.assertTrue(torch.isfinite(extremes.grad).all())
        with self.assertRaises(ValueError):pairwise_logistic(ties,labels[:1])

    def test_same_initial_state_no_rng_change_control_gradient_and_two_bn_updates(self):
        batch=collate_records(records());batch['beats2']=batch['beats']*.9
        torch.manual_seed(42);base=ConsistencyModel('beat-two-view-js')
        rng=torch.random.get_rng_state()
        criterion=torch.nn.BCEWithLogitsLoss()
        original_loss,*_=paired_loss(base,batch,criterion,1.)
        original_loss.backward()
        for name,weight in zip(MODEL_NAMES,(0.,.1)):
            torch.manual_seed(42);model=RankingModel(name)
            self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))
            self.assertEqual(sum(p.numel() for p in model.parameters()),215461)
            extra={}
            loss,bce,js=paired_loss(model,batch,criterion,1.,weight,extra)
            torch.testing.assert_close(loss,bce+js+weight*extra['rank'])
            loss.backward()
            self.assertEqual(int(model.local.encoder.features[1].num_batches_tracked),2)
            if weight==0:
                torch.testing.assert_close(loss,original_loss,rtol=0,atol=0)
                for a,b in zip(model.parameters(),base.parameters()):
                    torch.testing.assert_close(a,b,rtol=0,atol=0)
                    torch.testing.assert_close(a.grad,b.grad,rtol=1e-5,atol=1e-7)
            else:
                self.assertGreater(float((model.head.weight.grad-base.head.weight.grad).abs().sum()),0.)

    def test_epoch_logs_separate_components_and_protocol_rejects_drift(self):
        class Logits(torch.nn.Module):
            def forward(self,batch):return batch['beats']
        batch=dict(beats=torch.tensor([[2.,-1.],[-1.,2.]]),beats2=torch.zeros(2,2),labels=torch.eye(2))
        parts={}
        total=epoch_loss(Logits(),[batch],torch.device('cpu'),torch.nn.BCEWithLogitsLoss(),
                         consistency_weight=1.,ranking_weight=.1,components=parts)
        self.assertAlmostEqual(total,parts['train_bce']+parts['train_js']+.1*parts['train_rank'],places=6)
        run=dict(family='rank',model_name=MODEL_NAMES[1],seed=42,parameters=215461,batch_size=128,
                 lr=3e-4,weight_decay=.01,max_epochs=40,patience=5,cpu_threads=4,best_epoch=1,
                 augmentation=dict(train_record_crop_samples_100hz=4,train_views=2,validation_jitter_samples=0,edge_policy='clip_keep_tokens'),
                 consistency=dict(weight=1.,divergence='mean_bernoulli_js',forward_order='view1_then_view2',bn_updates_per_step=2),
                 ranking=ranking_settings(MODEL_NAMES[1],8),validation_split='fold8',
                 normalization=dict(fit_split='labeled_train_folds_1_to_7'),
                 history=[dict(epoch=1,train_loss=total,val_loss=.3,**parts)])
        validate_run(run,MODEL_NAMES[1],'rank')
        for field,value in (('weight',.2),('validation_fold',9)):
            bad=copy.deepcopy(run);bad['ranking'][field]=value
            with self.assertRaises(ValueError):validate_run(bad,MODEL_NAMES[1],'rank')
        bad=copy.deepcopy(run);bad['history'][0]['train_loss']+=.01
        with self.assertRaisesRegex(ValueError,'components'):validate_run(bad,MODEL_NAMES[1],'rank')

    def test_dispatch_both_folds_keep_recipe(self):
        for fold,seed in ((8,42),(8,43),(8,44),(9,42)):
            with tempfile.TemporaryDirectory() as tmp:
                (Path(tmp)/PEAK_FILE).write_text('{}')
                with patch('sys.argv',['run','--data-dir',tmp,'--cache-dir',tmp,'--output-dir',tmp,
                                       '--num-workers','2','--validation-fold',str(fold),'--seed',str(seed)]), \
                     patch('ecg.beat.run_study.subprocess.check_output',return_value='test'), \
                     patch('ecg.beat.run_study.subprocess.run') as launch:
                    main(study='rank')
                commands=[c.args[0] for c in launch.call_args_list]
                self.assertEqual(len(commands),5)
                self.assertEqual(commands[:4:2],training_commands(tmp,tmp,tmp,2,'rank',fold,seed))
                self.assertEqual(commands[-1][-2:],['--seed',str(seed)])
                self.assertEqual(json.loads((Path(tmp)/'environment.json').read_text())['protocol'],ranking_settings(MODEL_NAMES[0],fold)['protocol'])
        for a,b in zip(training_commands('d','c','o',2,'rank',8),training_commands('d','c','o',2,'rank',9)):
            self.assertEqual(a[:-1],b[:-1]);self.assertEqual((a[-1],b[-1]),('8','9'))

    def test_training_export_preserves_fold_and_bce_selection(self):
        class Loader(list):
            dataset=SimpleNamespace(normalization=dict(method='train_rms_v1',scale_mv=.2,
                fit_split='labeled_train_folds_1_to_7'))
        calls=[]
        def epoch(model,loader,device,criterion,optimizer=None,progress=None,postfix=None,
                  metric_name='val',consistency_weight=None,components=None,ranking_weight=None):
            if optimizer is not None:
                self.assertEqual(ranking_weight,.1)
                self.assertEqual(consistency_weight,1.)
                components.update(train_bce=.4,train_js=.01,train_rank=.2)
                return .43
            self.assertIsNone(ranking_weight)
            calls.append(1)
            return .3 if len(calls)==2 else .5
        def evaluate(model,loader,device,folder,**kwargs):
            self.assertEqual(kwargs['split'],'fold8')
            folder.mkdir(parents=True)
            return {'overall':{'macro_auroc':.5}}
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp)/PEAK_FILE).write_text('{}')
            args=['train','--model',MODEL_NAMES[1],'--cache-dir',tmp,'--output-dir',tmp,'--validation-fold','8','--seed','43']
            with patch('sys.argv',args),patch.object(train,'build_dataloaders',return_value=(dict(train=Loader([None]),val=Loader([None])),['CD'],{})) as load, \
                 patch.object(train,'epoch_loss',side_effect=epoch),patch.object(train,'evaluate_model',side_effect=evaluate), \
                 patch.object(train,'tqdm'),patch.object(torch,'get_num_threads',return_value=4):
                train.main(RankingModel,MODEL_NAMES,family='rank',pair_weights=dict.fromkeys(MODEL_NAMES,1.))
            self.assertEqual(load.call_args.kwargs['validation_fold'],8)
            self.assertTrue(load.call_args.kwargs['paired_train'])
            run=json.loads(next(Path(tmp).glob('*_validation/run.json')).read_text())
            validate_run(run,MODEL_NAMES[1],'rank',seed=43)
            self.assertTrue(next(Path(tmp).glob('*.pt')).stem.endswith('seed43'))
            self.assertEqual(run['best_epoch'],2)
            self.assertEqual(len(run['history']),7)
            self.assertEqual(torch.load(next(Path(tmp).glob('*.pt')))['ranking'],run['ranking'])


if __name__=='__main__':unittest.main()
