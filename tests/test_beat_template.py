"""Template statistics, matched initialization and paired-view autograd checks."""
import json
from pathlib import Path
import tempfile
import unittest
import runpy
from unittest.mock import patch

import torch

from ecg.beat.consistency import ConsistencyModel, paired_loss
from ecg.beat.preprocessing import collate_records
from ecg.beat.run_study import main, training_commands
from ecg.beat.cache import PEAK_FILE
from experiments.active.template_morphology.model import TemplateModel, MODEL_NAMES, waveform_template
from tests.test_beat_system import records

torch.set_num_threads(1)


class TemplateChecks(unittest.TestCase):
    def test_entrypoint_sets_threads_before_starting_training(self):
        calls=[]
        with patch('torch.set_num_threads',side_effect=lambda n:calls.append(('threads',n))), \
             patch('ecg.beat.train.main',side_effect=lambda *a,**k:calls.append(('train',k['family']))):
            runpy.run_path(str(Path(__file__).resolve().parents[1]/'experiments/active/template_morphology/train.py'),run_name='__main__')
        self.assertEqual(calls,[('threads',4),('train','template')])

    def test_even_median_padding_empty_and_outlier(self):
        beats=torch.tensor([[1.,3.,999.,999.],[1.,2.,100.,999.],[999.,999.,999.,999.]]).reshape(3,4,1,1)
        mask=torch.tensor([[1,1,0,0],[1,1,1,0],[0,0,0,0]],dtype=torch.bool)
        torch.testing.assert_close(waveform_template(beats,mask,'mean').flatten(),torch.tensor([2.,103/3,0.]))
        torch.testing.assert_close(waveform_template(beats,mask,'median').flatten(),torch.tensor([2.,2.,0.]))

    def test_initial_logits_state_rng_and_paired_gradients(self):
        torch.manual_seed(42)
        original=ConsistencyModel('beat-two-view-js').eval()
        rng=torch.random.get_rng_state()
        batch=collate_records(records());batch['beats2']=batch['beats']*.9
        for name in MODEL_NAMES:
            torch.manual_seed(42)
            model=TemplateModel(name).eval()
            self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))
            self.assertEqual(sum(p.numel() for p in model.parameters()),215466)
            for key,value in original.state_dict().items():
                torch.testing.assert_close(value,model.state_dict()[key],rtol=0,atol=0)
            torch.testing.assert_close(model(batch),original(batch),rtol=0,atol=0)
            if name!=MODEL_NAMES[0]:
                with torch.no_grad():model.template_gate.fill_(.3)
            changed=batch['beats'].clone();changed[~batch['beat_mask']]=999
            torch.testing.assert_close(model(batch),model({**batch,'beats':changed}),rtol=0,atol=0)
            model.train()
            loss,_,_=paired_loss(model,batch,torch.nn.BCEWithLogitsLoss(),1.)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            for layer in (model.local.encoder.features[0],model.local.encoder.features[10],model.head):
                self.assertTrue(torch.isfinite(layer.weight.grad).all())
                self.assertGreater(float(layer.weight.grad.abs().sum()),0)
            if name!=MODEL_NAMES[0]:
                self.assertGreater(float(model.template_gate.grad.abs().sum()),0)
            for layer in model.local.encoder.modules():
                if isinstance(layer,torch.nn.BatchNorm1d):
                    self.assertTrue(layer.training)
                    self.assertEqual(int(layer.num_batches_tracked),2)
            restored=TemplateModel(name).eval();restored.load_state_dict(model.state_dict(),strict=True)
            torch.testing.assert_close(restored(batch),model.eval()(batch),rtol=0,atol=0)

    def test_zero_gate_gets_gradient_and_does_not_change_beat_bn(self):
        batch=collate_records(records());batch['beats2']=batch['beats']*.9
        states=[]
        for name in MODEL_NAMES:
            torch.manual_seed(42); model=TemplateModel(name).train()
            loss,_,_=paired_loss(model,batch,torch.nn.BCEWithLogitsLoss(),1.)
            loss.backward()
            states.append({k:v.clone() for k,v in model.state_dict().items() if 'running_' in k})
            if name!=MODEL_NAMES[0]:self.assertGreater(float(model.template_gate.grad.abs().sum()),0)
        for state in states[1:]:
            for key in state:torch.testing.assert_close(state[key],states[0][key],rtol=0,atol=0)

    def test_three_arm_dispatch_without_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp)/PEAK_FILE).write_text('{}')
            argv=['run','--data-dir',tmp,'--cache-dir',tmp,'--output-dir',tmp,'--num-workers','2']
            with patch('sys.argv',argv),patch('ecg.beat.run_study.subprocess.check_output',return_value='test'), \
                 patch('ecg.beat.run_study.subprocess.run') as launch:
                main(study='template')
            commands=[c.args[0] for c in launch.call_args_list]
            self.assertEqual(len(commands),7)
            self.assertEqual(commands[::2][:-1],training_commands(tmp,tmp,tmp,2,'template'))
            self.assertIn('summarize.py',commands[-1][2])
            self.assertEqual(json.loads((Path(tmp)/'environment.json').read_text())['protocol'],'template_morphology_v1')


if __name__=='__main__':
    unittest.main()
