import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch
from ecg.beat import train, run_study
from ecg.beat.cache import CLASSES, PEAK_FILE
from ecg.beat.consistency import ConsistencyModel
from ecg.beat.preprocessing import collate_records
from ecg.beat.summarize_study import validate_run
from experiments.active.morphology_experts.model import ExpertModel, MODEL_NAMES, PARAMETERS, WEIGHTS
from tests.test_beat_system import records


class ExpertChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(4)

    def test_rng_encoder_equal_heads_mean_anchor_and_parameter_count(self):
        batch=collate_records(records());torch.manual_seed(42)
        base=ConsistencyModel('beat-two-view-js').eval();rng=torch.random.get_rng_state()
        models=[]
        for name in MODEL_NAMES:
            torch.manual_seed(42);model=ExpertModel(name).eval();models.append(model)
            self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))
            self.assertEqual(sum(p.numel() for p in model.parameters()),PARAMETERS[name])
            for key,value in base.state_dict().items():
                if not key.startswith('head.'):torch.testing.assert_close(model.state_dict()[key],value,atol=0,rtol=0)
        torch.testing.assert_close(models[0](batch),base(batch),atol=0,rtol=0)
        torch.testing.assert_close(models[1](batch),base(batch),atol=1e-7,rtol=1e-6)
        for key,value in models[1].state_dict().items():torch.testing.assert_close(models[2].state_dict()[key],value,atol=0,rtol=0)
        self.assertTrue((models[2](batch)>=models[1](batch)-1e-7).all())

    def test_max_is_nonlinear_each_winner_learns_padding_is_ignored(self):
        score=torch.tensor([[[2.,-1.]], [[-1.,2.]]],requires_grad=True)
        score.max(-1).values.sum().backward()
        torch.testing.assert_close(score.grad,torch.tensor([[[1.,0.]],[[0.,1.]]]))
        self.assertNotEqual(float(score.mean(0).max(-1).values),float(score.max(-1).values.mean(0)))
        batch=collate_records(records());model=ExpertModel(MODEL_NAMES[2]).eval();original=model(batch)
        changed={**batch,'beats':batch['beats'].clone()};changed['beats'][~batch['beat_mask']]=1e6
        torch.testing.assert_close(model(changed),original,atol=0,rtol=0)
        changed={**batch,'beats':batch['beats'].flip(1),'beat_mask':batch['beat_mask'].flip(1)}
        torch.testing.assert_close(model(changed),original)
        self.assertTrue(torch.isfinite(original).all())
        original.sum().backward();self.assertGreater(float(model.head.weight.grad.abs().sum()),0.)

    def test_training_export_validates_split_settings_shared_hash(self):
        class Loader(list):
            dataset=SimpleNamespace(normalization=dict(method='train_rms_v1',scale_mv=.2,fit_split='labeled_train_folds_1_to_7'))
        def epoch(model,loader,device,criterion,optimizer=None,progress=None,postfix=None,metric_name='val',consistency_weight=None,components=None):
            if optimizer is not None:components.update(train_bce=.4,train_js=.01);return .41
            return .3
        def evaluate(model,loader,device,folder,**kwargs):
            self.assertEqual(kwargs['split'],'fold8');folder.mkdir(parents=True)
            return {'overall':{'macro_auroc':.5}}
        hashes=[]
        for name in MODEL_NAMES:
            with tempfile.TemporaryDirectory() as tmp:
                (Path(tmp)/PEAK_FILE).write_text('{}')
                torch.manual_seed(42)  # The mocked loader normally sets the training seed.
                with patch('sys.argv',['train','--model',name,'--cache-dir',tmp,'--output-dir',tmp]), \
                     patch.object(train,'build_dataloaders',return_value=(dict(train=Loader([None]),val=Loader([None])),CLASSES,{})), \
                     patch.object(train,'epoch_loss',side_effect=epoch),patch.object(train,'evaluate_model',side_effect=evaluate), \
                     patch.object(train,'tqdm'),patch.object(torch.cuda,'is_available',return_value=False):
                    train.main(ExpertModel,MODEL_NAMES,'experts',WEIGHTS)
                run=json.loads(next(Path(tmp).glob('*_validation/run.json')).read_text());validate_run(run,name,'experts')
                hashes.append(run['shared_initial_state_sha256'])
                wrong=copy.deepcopy(run);wrong['morphology_experts']['mode']='invalid'
                with self.assertRaises(ValueError):validate_run(wrong,name,'experts')
        self.assertEqual(len(set(hashes)),1)
        commands=run_study.training_commands('data','cache','out',2,'experts')
        self.assertEqual(len(commands),3)
        self.assertTrue(all(c[-2:]==['--validation-fold','8'] for c in commands))


if __name__=='__main__':unittest.main()
