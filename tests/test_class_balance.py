"""Bounded fit, exact objective scaling, untouched JS/control and unweighted selection."""
import copy
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from ecg.beat import train, run_study
from ecg.beat.cache import CLASSES, PEAK_FILE
from ecg.beat.consistency import ConsistencyModel, paired_loss
from ecg.beat.preprocessing import collate_records
from ecg.beat.summarize_study import validate_run
from experiments.active.class_balance.model import BalanceModel, CombinationBCE, MODEL_NAMES, WEIGHTS, fit_settings, settings_from_counts
from tests.test_beat_system import records
from tools import start_vast


class BalanceChecks(unittest.TestCase):
    def test_bounds_mean_rare_groups_and_no_rng_consumption(self):
        counts=np.zeros(32,dtype=int);counts[[1,2,4,8]]=[29,30,400,1000]
        state=torch.random.get_rng_state()
        info=settings_from_counts(counts,'a'*64,MODEL_NAMES[1]);w=np.asarray(info['weights'])
        self.assertTrue(torch.equal(state,torch.random.get_rng_state()))
        self.assertAlmostEqual(float(counts@w/counts.sum()),1.,places=12)
        self.assertTrue(((w>=.5)&(w<=2.)).all())
        self.assertTrue((w[counts<30]==1).all())
        self.assertGreater(w[2],w[8])
        self.assertEqual(settings_from_counts(counts,'a'*64,MODEL_NAMES[0])['weights'],[1.]*32)
        counts[:]=1
        self.assertEqual(settings_from_counts(counts,'a'*64,MODEL_NAMES[1])['weights'],[1.]*32)
        y=np.eye(5,dtype=np.float32);ids=np.arange(5)
        fitted=fit_settings(y,ids,MODEL_NAMES[1])
        self.assertEqual(sum(fitted['counts']),5)
        self.assertNotEqual(fitted['train_records_sha256'],fit_settings(y[::-1],ids,MODEL_NAMES[1])['train_records_sha256'])
        with self.assertRaises(ValueError):fit_settings(y,ids*0,MODEL_NAMES[1])
        with self.assertRaises(ValueError):fit_settings(y*.5,ids,MODEL_NAMES[1])
        with self.assertRaises(ValueError):settings_from_counts(np.zeros(32),'a'*64,MODEL_NAMES[1])

    def test_formula_gradient_record_denominator_and_unweighted_js(self):
        y=torch.eye(5)[:3]
        weights=torch.ones(32);weights[[1,2,4]]=torch.tensor([.5,2.,1.])
        criterion=CombinationBCE({'weights':weights.tolist()})
        z=torch.arange(15,dtype=torch.float32).view(3,5).div(4).requires_grad_()
        expected=(F.binary_cross_entropy_with_logits(z,y,reduction='none').mean(1)*torch.tensor([.5,2.,1.])).sum()/3
        actual=criterion(z,y);torch.testing.assert_close(actual,expected)
        actual.backward()
        torch.testing.assert_close(z.grad,(z.sigmoid()-y)*torch.tensor([.5,2.,1.])[:,None]/15)
        class Logits(torch.nn.Module):
            def forward(self,batch):return batch['beats']
        batch=dict(beats=z.detach(),beats2=z.detach()*.7,labels=y)
        total,bce,js=paired_loss(Logits(),batch,criterion,1.)
        original,_,original_js=paired_loss(Logits(),batch,torch.nn.BCEWithLogitsLoss(),1.)
        torch.testing.assert_close(js,original_js,rtol=0,atol=0)
        torch.testing.assert_close(total,bce+js)
        self.assertNotEqual(float(total),float(original))

    def test_control_same_initial_state_loss_and_gradient(self):
        batch=collate_records(records());batch['beats2']=batch['beats']*.9
        torch.manual_seed(42);base=ConsistencyModel('beat-two-view-js')
        state=torch.random.get_rng_state()
        original,*_=paired_loss(base,batch,torch.nn.BCEWithLogitsLoss(),1.);original.backward()
        torch.manual_seed(42);control=BalanceModel(MODEL_NAMES[0])
        fit_settings(np.eye(5),np.arange(5),MODEL_NAMES[0])
        self.assertTrue(torch.equal(state,torch.random.get_rng_state()))
        loss,*_=paired_loss(control,batch,torch.nn.BCEWithLogitsLoss(),1.);loss.backward()
        torch.testing.assert_close(loss,original,rtol=0,atol=0)
        self.assertEqual(sum(p.numel() for p in control.parameters()),215461)
        self.assertEqual(int(control.local.encoder.features[1].num_batches_tracked),2)
        for a,b in zip(base.parameters(),control.parameters()):
            torch.testing.assert_close(a,b,rtol=0,atol=0)
            torch.testing.assert_close(a.grad,b.grad,rtol=0,atol=0)

    def test_training_uses_train_only_fit_and_unweighted_validation(self):
        class Loader(list):
            dataset=SimpleNamespace(labels=np.eye(5),frame=pd.DataFrame(index=range(5)),
                normalization=dict(method='train_rms_v1',scale_mv=.2,fit_split='labeled_train_folds_1_to_7'))
        epochs=[]
        def epoch(model,loader,device,criterion,optimizer=None,progress=None,postfix=None,
                  metric_name='val',consistency_weight=None,components=None):
            if optimizer is not None:
                self.assertIsInstance(criterion,CombinationBCE)
                self.assertEqual(consistency_weight,1.)
                components.update(train_bce=.4,train_js=.01)
                return .41
            self.assertIsInstance(criterion,torch.nn.BCEWithLogitsLoss)
            self.assertEqual(criterion.reduction,'mean')
            epochs.append(1);return .3 if len(epochs)==2 else .5
        def evaluate(model,loader,device,folder,**kwargs):
            self.assertEqual(kwargs['split'],'fold8');folder.mkdir(parents=True)
            return {'overall':{'macro_auroc':.5}}
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp)/PEAK_FILE).write_text('{}')
            with patch('sys.argv',['train','--model',MODEL_NAMES[1],'--cache-dir',tmp,'--output-dir',tmp]), \
                 patch.object(train,'build_dataloaders',return_value=(dict(train=Loader([None]),val=Loader([None])),CLASSES,{})) as load, \
                 patch.object(train,'epoch_loss',side_effect=epoch),patch.object(train,'evaluate_model',side_effect=evaluate), \
                 patch.object(train,'tqdm'),patch.object(torch,'get_num_threads',return_value=4),patch.object(torch.cuda,'is_available',return_value=False):
                train.main(BalanceModel,MODEL_NAMES,'balance',WEIGHTS)
            self.assertEqual(load.call_args.kwargs['validation_fold'],8)
            run=json.loads(next(Path(tmp).glob('*_validation/run.json')).read_text())
            validate_run(run,MODEL_NAMES[1],'balance')
            self.assertEqual(run['best_epoch'],2);self.assertEqual(len(run['history']),7)
            self.assertEqual(sum(run['balancing']['counts']),5)
            bad=copy.deepcopy(run);bad['balancing']['weights'][1]=.8
            with self.assertRaises(ValueError):validate_run(bad,MODEL_NAMES[1],'balance')
            bad=copy.deepcopy(run);bad['validation_split']='fold9'
            with self.assertRaises(ValueError):validate_run(bad,MODEL_NAMES[1],'balance')

    def test_runner_and_vast_dispatch_internal_fold_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/PEAK_FILE).write_text('{}')
            with patch('sys.argv',['run','--cache-dir',tmp,'--output-dir',tmp]), \
                 patch.object(run_study.subprocess,'check_output',return_value='a'*40),patch.object(run_study.subprocess,'run') as call:
                run_study.main('balance')
            commands=[c.args[0] for c in call.call_args_list]
            self.assertEqual(len(commands),5)
            self.assertEqual([c[c.index('--model')+1] for c in commands[:4:2]],list(MODEL_NAMES))
            self.assertTrue(all(c[-2:]==['--validation-fold','8'] for c in commands[:4:2]))
            with patch('sys.argv',['run','--validation-fold','9']),self.assertRaises(SystemExit):run_study.main('balance')
            (root/'tools').mkdir();(root/'tools/run_vast.sh').write_text('#!/bin/bash\n')
            output='ECG_RUN_DIR=/workspace/ecg_checkpoints/active/class_balance/20261201T000000Z\n'
            with patch.object(start_vast,'ROOT',root),patch('sys.argv',['start','--port','2222','--study','balance','--remote-data-dir','/workspace/ecg_data/existing']), \
                 patch.object(start_vast.subprocess,'check_output',return_value='a'*40), \
                 patch.object(start_vast.subprocess,'run',return_value=subprocess.CompletedProcess([],0,output,'')):
                start_vast.main()
            self.assertEqual(json.loads((root/'outputs/_transfer/vast_last_run.json').read_text())['validation_fold'],8)


if __name__=='__main__':unittest.main()
