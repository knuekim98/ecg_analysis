"""Fixed-filter frequency response, parameter matching and unchanged control operator."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
from ecg.beat import train,run_study
from ecg.beat.cache import CLASSES,PEAK_FILE
from ecg.beat.consistency import ConsistencyModel
from ecg.beat.preprocessing import collate_records
from ecg.beat.summarize_study import validate_run
from experiments.active.anti_alias.model import AntiAliasModel,FixedDecimation,MODEL_NAMES,WEIGHTS,FILTER_PREFIXES,alias_settings
from tests.test_beat_system import records


class AntiAliasChecks(unittest.TestCase):
    def test_identity_is_original_stride_and_binomial_preserves_dc(self):
        torch.manual_seed(42);original=nn.Conv1d(12,64,5,stride=2,padding=2)
        identity=FixedDecimation(copy.deepcopy(original),[0.,0.,1.,0.,0.])
        x=torch.randn(4,12,80)
        torch.testing.assert_close(identity(x),original(x),atol=1e-6,rtol=1e-5)
        conv=nn.Conv1d(1,1,1,bias=False)
        with torch.no_grad():conv.weight.fill_(1)
        blur=FixedDecimation(conv,[1/16,4/16,6/16,4/16,1/16])
        torch.testing.assert_close(blur(torch.ones(1,1,80)),torch.ones(1,1,40),atol=0,rtol=0)
        self.assertEqual(float(blur(torch.tensor([1.,-1.]*40)[None,None,:])[...,2:-2].abs().max()),0)
        self.assertFalse(blur.filter.requires_grad)

    def test_matched_parameters_rng_buffers_mask_and_gradients(self):
        batch=collate_records(records())
        torch.manual_seed(42);base=ConsistencyModel('beat-two-view-js').eval();rng=torch.random.get_rng_state()
        models=[]
        for name in MODEL_NAMES:
            torch.manual_seed(42);model=AntiAliasModel(name).eval();models.append(model)
            self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))
            self.assertEqual(sum(p.numel() for p in model.parameters()),215461)
            for a,b in zip(base.parameters(),model.parameters()):torch.testing.assert_close(a,b,rtol=0,atol=0)
            y=model(batch);self.assertTrue(torch.isfinite(y).all());y.sum().backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
            corrupted={**batch,'beats':batch['beats'].clone()};corrupted['beats'][~batch['beat_mask']]=1e8
            torch.testing.assert_close(model(corrupted),y,rtol=0,atol=0)
        torch.testing.assert_close(models[0](batch),base(batch),atol=2e-6,rtol=2e-6)
        for key,value in models[0].state_dict().items():
            if key not in FILTER_PREFIXES:torch.testing.assert_close(value,models[1].state_dict()[key],atol=0,rtol=0)
        with self.assertRaises(ValueError):models[0].load_state_dict(models[1].state_dict())

    def test_training_metadata_fixed_protocol_and_dispatch(self):
        class Loader(list):
            dataset=SimpleNamespace(normalization=dict(method='train_rms_v1',scale_mv=.2,fit_split='labeled_train_folds_1_to_7'))
        def epoch(model,loader,device,criterion,optimizer=None,progress=None,postfix=None,metric_name='val',consistency_weight=None,components=None):
            if optimizer is not None:components.update(train_bce=.4,train_js=.01);return .41
            return .3
        def evaluate(model,loader,device,folder,**kwargs):
            self.assertEqual(kwargs['split'],'fold8');folder.mkdir(parents=True);return {'overall':{'macro_auroc':.5}}
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp)/PEAK_FILE).write_text('{}')
            with patch('sys.argv',['train','--model',MODEL_NAMES[1],'--cache-dir',tmp,'--output-dir',tmp]), \
                 patch.object(train,'build_dataloaders',return_value=(dict(train=Loader([None]),val=Loader([None])),CLASSES,{})), \
                 patch.object(train,'epoch_loss',side_effect=epoch),patch.object(train,'evaluate_model',side_effect=evaluate), \
                 patch.object(train,'tqdm'),patch.object(torch,'get_num_threads',return_value=4),patch.object(torch.cuda,'is_available',return_value=False):
                train.main(AntiAliasModel,MODEL_NAMES,'alias',WEIGHTS)
            run=json.loads(next(Path(tmp).glob('*_validation/run.json')).read_text());validate_run(run,MODEL_NAMES[1],'alias')
            bad=copy.deepcopy(run);bad['anti_alias']['kernel']=alias_settings(MODEL_NAMES[0])['kernel']
            with self.assertRaises(ValueError):validate_run(bad,MODEL_NAMES[1],'alias')
        commands=run_study.training_commands('data','cache','out',2,'alias')
        self.assertEqual(len(commands),2);self.assertTrue(all(c[-2:]==['--validation-fold','8'] for c in commands))
        with patch('sys.argv',['run','--validation-fold','9']),self.assertRaises(SystemExit):run_study.main('alias')


if __name__=='__main__':unittest.main()
