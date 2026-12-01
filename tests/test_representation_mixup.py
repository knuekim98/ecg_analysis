import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import torch
from ecg.beat import train,run_study
from ecg.beat.cache import CLASSES,PEAK_FILE
from ecg.beat.consistency import ConsistencyModel,paired_loss
from ecg.beat.preprocessing import collate_records
from ecg.beat.summarize_study import validate_run
from experiments.active.representation_mixup.model import MixupModel,InterpolationBCE,MODEL_NAMES,WEIGHTS
from tests.test_beat_system import records


class MixupChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(4)

    def test_affine_logit_mix_equals_feature_mix_with_gradients(self):
        features=torch.randn(7,5,128,requires_grad=True);weight=torch.randn(5,128,requires_grad=True);bias=torch.randn(5,requires_grad=True)
        order=torch.arange(7).flip(0);lam=.71
        logits=(features*weight).sum(-1)+bias
        actual=lam*logits+(1-lam)*logits[order]
        expected=((lam*features+(1-lam)*features[order])*weight).sum(-1)+bias
        torch.testing.assert_close(actual,expected,atol=1e-5,rtol=1e-5)
        a=torch.autograd.grad(actual.square().mean(),(features,weight,bias),retain_graph=True)
        b=torch.autograd.grad(expected.square().mean(),(features,weight,bias))
        for left,right in zip(a,b):torch.testing.assert_close(left,right,atol=1e-5,rtol=1e-5)

    def test_paired_loss_control_exact_and_private_draws_shared(self):
        rows=records()
        for row in rows:row['beats2']=row['beats'].clone()+.01
        batch=collate_records(rows);torch.manual_seed(42);model=MixupModel(MODEL_NAMES[0]).eval()
        rng=torch.random.get_rng_state();np.random.seed(73);expected=np.random.random();np.random.seed(73)
        control=InterpolationBCE(MODEL_NAMES[0]);candidate=InterpolationBCE(MODEL_NAMES[1])
        baseline=paired_loss(model,batch,torch.nn.BCEWithLogitsLoss(),1.)[0]
        extra={};actual=paired_loss(model,batch,control,1.,components=extra)[0]
        torch.testing.assert_close(actual,baseline,atol=0,rtol=0)
        mixed=paired_loss(model,batch,candidate,1.)[0];mixed.backward()
        self.assertTrue(torch.isfinite(mixed));self.assertGreater(float(model.head.weight.grad.abs().sum()),0.)
        self.assertEqual(control.rng.bit_generator.state,candidate.rng.bit_generator.state)
        self.assertTrue(torch.equal(rng,torch.random.get_rng_state()));self.assertEqual(np.random.random(),expected)
        fixed=torch.randn(1,5).repeat(4,1);labels=torch.zeros_like(fixed)
        torch.testing.assert_close(candidate.paired_supervised(fixed,fixed,labels),torch.nn.functional.binary_cross_entropy_with_logits(fixed,labels))

    def test_train_metadata_loss_decomposition_unweighted_selection(self):
        class Loader(list):
            dataset=SimpleNamespace(normalization=dict(method='train_rms_v1',scale_mv=.2,fit_split='labeled_train_folds_1_to_7'))
        def epoch(model,loader,device,criterion,optimizer=None,progress=None,postfix=None,metric_name='val',consistency_weight=None,components=None):
            if optimizer is not None:
                self.assertIsInstance(criterion,InterpolationBCE)
                components.update(train_bce=.4,train_supervised=.45,train_js=.01);return .46
            self.assertIsInstance(criterion,torch.nn.BCEWithLogitsLoss);return .3
        def evaluate(model,loader,device,folder,**kwargs):
            self.assertEqual(kwargs['split'],'fold8');folder.mkdir(parents=True)
            return {'overall':{'macro_auroc':.5}}
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp)/PEAK_FILE).write_text('{}')
            with patch('sys.argv',['train','--model',MODEL_NAMES[1],'--cache-dir',tmp,'--output-dir',tmp]), \
                 patch.object(train,'build_dataloaders',return_value=(dict(train=Loader([None]),val=Loader([None])),CLASSES,{})), \
                 patch.object(train,'epoch_loss',side_effect=epoch),patch.object(train,'evaluate_model',side_effect=evaluate), \
                 patch.object(train,'tqdm'),patch.object(torch.cuda,'is_available',return_value=False):
                train.main(MixupModel,MODEL_NAMES,'mix',WEIGHTS)
            run=json.loads(next(Path(tmp).glob('*_validation/run.json')).read_text());validate_run(run,MODEL_NAMES[1],'mix')
            run['representation_mixup']['mixed_fraction']=1.
            with self.assertRaises(ValueError):validate_run(run,MODEL_NAMES[1],'mix')
        commands=run_study.training_commands('data','cache','out',2,'mix')
        self.assertEqual(len(commands),2);self.assertTrue(all(c[-2:]==['--validation-fold','8'] for c in commands))


if __name__=='__main__':unittest.main()
