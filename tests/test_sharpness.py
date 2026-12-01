import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from ecg.beat import train,run_study
from ecg.beat.cache import CLASSES,PEAK_FILE
from ecg.beat.consistency import ConsistencyModel,paired_loss
from ecg.beat.preprocessing import collate_records
from ecg.beat.summarize_study import validate_run
from experiments.active.sharpness.model import SharpnessModel,MODEL_NAMES,WEIGHTS
from experiments.active.sharpness.step import sam_step
from tests.test_beat_system import records


class SharpnessChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(4)

    def batch(self):
        batch=collate_records(records())
        batch['beats2']=batch['beats'].clone()+.01
        return batch

    def test_zero_radius_exact_adamw_weights_and_bn_buffers(self):
        torch.manual_seed(42);base=ConsistencyModel('beat-two-view-js').train()
        sam=copy.deepcopy(base);batch=self.batch();criterion=torch.nn.BCEWithLogitsLoss()
        a=torch.optim.AdamW(base.parameters(),lr=3e-4,weight_decay=.01)
        b=torch.optim.AdamW(sam.parameters(),lr=3e-4,weight_decay=.01)
        for _ in range(3):
            a.zero_grad();loss,_,_=paired_loss(base,batch,criterion,1.);loss.backward();a.step()
            values=sam_step(sam,batch,criterion,1.,b,0.)
            self.assertAlmostEqual(values[0],values[3],places=7)
            for key,value in base.state_dict().items():
                torch.testing.assert_close(sam.state_dict()[key],value,atol=0,rtol=0)
        for bn in [m for m in sam.modules() if isinstance(m,torch.nn.BatchNorm1d)]:
            self.assertEqual(int(bn.num_batches_tracked),6)

    def test_nonzero_update_matches_manual_perturbed_gradient(self):
        torch.manual_seed(7);base=SharpnessModel(MODEL_NAMES[1]).train();manual=copy.deepcopy(base)
        batch=self.batch();criterion=torch.nn.BCEWithLogitsLoss()
        optimizer=torch.optim.SGD(base.parameters(),lr=.01)
        values=sam_step(base,batch,criterion,1.,optimizer,.05)
        loss,_,_=paired_loss(manual,batch,criterion,1.);loss.backward()
        parameters=[p for p in manual.parameters() if p.grad is not None]
        norm=torch.sqrt(sum((p.grad**2).sum() for p in parameters))
        original=[p.detach().clone() for p in parameters]
        buffers={k:v.clone() for k,v in manual.named_buffers()}
        with torch.no_grad():
            for p in parameters:p.add_(.05*p.grad/(norm+1e-12))
        manual.zero_grad();second,_,_=paired_loss(manual,batch,criterion,1.);second.backward()
        self.assertAlmostEqual(values[3],float(second),places=6)
        self.assertAlmostEqual(values[4],.05,places=6)
        for p,old,got in zip(parameters,original,[p for p in base.parameters() if p.grad is not None]):
            torch.testing.assert_close(got,old-.01*p.grad,atol=1e-7,rtol=1e-6)
        for key,value in base.named_buffers():torch.testing.assert_close(value,buffers[key],atol=0,rtol=0)

    def test_failure_restores_weights_without_optimizer_step(self):
        model=SharpnessModel(MODEL_NAMES[1]).train();initial={k:p.clone() for k,p in model.named_parameters()}
        optimizer=torch.optim.AdamW(model.parameters());calls=[]
        def objective(*args):
            if calls:raise ValueError('synthetic second-pass failure')
            calls.append(1);return paired_loss(*args)
        with patch('experiments.active.sharpness.step.paired_loss',side_effect=objective),self.assertRaises(ValueError):
            sam_step(model,self.batch(),torch.nn.BCEWithLogitsLoss(),1.,optimizer,.05)
        for key,p in model.named_parameters():torch.testing.assert_close(p,initial[key],atol=0,rtol=0)
        self.assertFalse(optimizer.state)

    def test_protocol_export_and_dispatch(self):
        class Loader(list):
            dataset=SimpleNamespace(normalization=dict(method='train_rms_v1',scale_mv=.2,fit_split='labeled_train_folds_1_to_7'))
        def epoch(model,loader,device,criterion,optimizer=None,progress=None,postfix=None,metric_name='val',consistency_weight=None,components=None):
            components.update(train_bce=.4,train_js=.01,train_perturbed_loss=.45,train_perturbation_norm=.05)
            return .41
        def evaluate(model,loader,device,folder,**kwargs):
            self.assertEqual(kwargs['split'],'fold8');folder.mkdir(parents=True)
            return {'overall':{'macro_auroc':.5}}
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp)/PEAK_FILE).write_text('{}')
            with patch('sys.argv',['train','--model',MODEL_NAMES[1],'--cache-dir',tmp,'--output-dir',tmp]), \
                 patch.object(train,'build_dataloaders',return_value=(dict(train=Loader([None]),val=Loader([None])),CLASSES,{})), \
                 patch.object(train,'epoch_loss',return_value=.3),patch.object(train,'evaluate_model',side_effect=evaluate), \
                 patch.object(train,'tqdm'),patch.object(torch.cuda,'is_available',return_value=False):
                train.main(SharpnessModel,MODEL_NAMES,'sam',WEIGHTS,training_epoch=epoch)
            run=json.loads(next(Path(tmp).glob('*_validation/run.json')).read_text());validate_run(run,MODEL_NAMES[1],'sam')
            bad=copy.deepcopy(run);bad['sharpness']['rho']=.1
            with self.assertRaises(ValueError):validate_run(bad,MODEL_NAMES[1],'sam')
        commands=run_study.training_commands('data','cache','out',2,'sam')
        self.assertEqual(len(commands),2)
        self.assertTrue(all(c[-2:]==['--validation-fold','8'] for c in commands))
        for name in MODEL_NAMES:
            torch.manual_seed(42);model=SharpnessModel(name)
            self.assertEqual(sum(p.numel() for p in model.parameters()),215461)


if __name__=='__main__':unittest.main()
