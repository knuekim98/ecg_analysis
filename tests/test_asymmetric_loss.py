"""ASL reduction/gradient semantics and isolation from validation BCE."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F
from ecg.beat import train,run_study
from ecg.beat.cache import CLASSES,PEAK_FILE
from ecg.beat.consistency import ConsistencyModel,paired_loss
from ecg.beat.preprocessing import collate_records
from ecg.beat.summarize_study import validate_run
from experiments.active.asymmetric_loss.model import AsymmetricLoss,AsymmetricModel,MODEL_NAMES,WEIGHTS
from tests.test_beat_system import records

torch.set_num_threads(1)


class ASLChecks(unittest.TestCase):
    def test_zero_focusing_recovers_bce_values_and_gradients(self):
        z=torch.tensor([[2.,-3.],[-2.,4.]],dtype=torch.float64,requires_grad=True)
        y=torch.tensor([[1.,0.],[1.,0.]],dtype=torch.float64)
        actual=AsymmetricLoss(0,0,0)(z,y);expected=F.binary_cross_entropy_with_logits(z,y)
        torch.testing.assert_close(actual,expected)
        torch.testing.assert_close(torch.autograd.grad(actual,z)[0],torch.autograd.grad(expected,z)[0])

    def test_formula_focusing_gradient_and_extremes(self):
        z=torch.tensor([[-2.,1.],[.1,-.3]],dtype=torch.float64,requires_grad=True)
        y=torch.tensor([[1.,0.],[0.,1.]],dtype=torch.float64)
        p=z.sigmoid();q=(1-p+.05).clamp(max=1)
        expected=-(y*(1-p)*p.log()+(1-y)*(1-q).pow(4)*q.log()).mean()
        actual=AsymmetricLoss()(z,y)
        torch.testing.assert_close(actual,expected)
        torch.testing.assert_close(torch.autograd.grad(actual,z)[0],torch.autograd.grad(expected,z)[0])
        extreme=torch.tensor([[-1000.,1000.],[1000.,-1000.]],requires_grad=True)
        value=AsymmetricLoss()(extreme,y.float());value.backward()
        self.assertTrue(torch.isfinite(value) and torch.isfinite(extreme.grad).all())
        easy=torch.full((1,2),-10.,requires_grad=True)
        zero=AsymmetricLoss()(easy,torch.zeros_like(easy));zero.backward()
        self.assertEqual(zero.item(),0.);torch.testing.assert_close(easy.grad,torch.zeros_like(easy))
        with self.assertRaises(ValueError):AsymmetricLoss(clip=1)

    def test_matched_models_and_raw_bce_logging(self):
        batch=collate_records(records());batch['beats2']=batch['beats']*.9
        torch.manual_seed(42);base=ConsistencyModel('beat-two-view-js')
        for name in MODEL_NAMES:
            torch.manual_seed(42);model=AsymmetricModel(name)
            for key,value in model.state_dict().items():torch.testing.assert_close(value,base.state_dict()[key],rtol=0,atol=0)
        extra={};loss,supervised,js=paired_loss(model,batch,AsymmetricLoss(),1.,components=extra)
        torch.testing.assert_close(loss,supervised+js)
        self.assertNotAlmostEqual(supervised.item(),extra['plain_bce'].item())
        components={};optimizer=torch.optim.SGD(model.parameters(),lr=0)
        value=train.epoch_loss(model,[batch],torch.device('cpu'),AsymmetricLoss(),optimizer,
                              consistency_weight=1.,components=components)
        self.assertAlmostEqual(value,components['train_supervised']+components['train_js'],places=6)
        self.assertGreater(components['train_bce'],components['train_supervised'])

    def test_fixed_selection_criterion_protocol_and_dispatch(self):
        class Loader(list):
            dataset=SimpleNamespace(normalization=dict(method='train_rms_v1',scale_mv=.2,fit_split='labeled_train_folds_1_to_7'))
        def epoch(model,loader,device,criterion,optimizer=None,progress=None,postfix=None,metric_name='val',consistency_weight=None,components=None):
            if optimizer is not None:
                self.assertIsInstance(criterion,AsymmetricLoss)
                components.update(train_bce=.4,train_supervised=.1,train_js=.01);return .11
            self.assertIsInstance(criterion,torch.nn.BCEWithLogitsLoss);return .3
        def evaluate(model,loader,device,folder,**kwargs):
            self.assertEqual(kwargs['split'],'fold8');folder.mkdir(parents=True)
            return {'overall':{'macro_auroc':.5}}
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp)/PEAK_FILE).write_text('{}')
            with patch('sys.argv',['train','--model',MODEL_NAMES[1],'--cache-dir',tmp,'--output-dir',tmp]), \
                 patch.object(train,'build_dataloaders',return_value=(dict(train=Loader([None]),val=Loader([None])),CLASSES,{})), \
                 patch.object(train,'epoch_loss',side_effect=epoch),patch.object(train,'evaluate_model',side_effect=evaluate), \
                 patch.object(train,'tqdm'),patch.object(torch,'get_num_threads',return_value=4),patch.object(torch.cuda,'is_available',return_value=False):
                train.main(AsymmetricModel,MODEL_NAMES,'asl',WEIGHTS)
            run=json.loads(next(Path(tmp).glob('*_validation/run.json')).read_text());validate_run(run,MODEL_NAMES[1],'asl')
        commands=run_study.training_commands('data','cache','out',2,'asl')
        self.assertEqual(len(commands),2)
        self.assertTrue(all(c[-2:]==['--validation-fold','8'] for c in commands))


if __name__=='__main__':unittest.main()
