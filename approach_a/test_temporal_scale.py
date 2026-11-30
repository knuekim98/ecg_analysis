"""Temporal-scale checks with synthetic tensors; no optimizer steps or fitting."""
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from approach_a.models import ApproachAModel
from approach_a.temporal_scale import TemporalScaleModel, MODEL_NAMES, MultiScaleConv
from approach_a.preprocessing import collate_records
from approach_a.test_system import records
from approach_a.run_temporal_scale import training_commands, main as run_pair
from approach_a.summarize_temporal_scale import summarize
from approach_a.analyze_complementarity import paired_deltas
from approach_a.cache import CLASSES, PEAK_FILE

torch.set_num_threads(1)


class ScaleChecks(unittest.TestCase):
    def test_matched_capacity_weights_rng_and_original_control(self):
        torch.manual_seed(42)
        original=ApproachAModel('beat-class-attention-jitter').eval()
        state=torch.random.get_rng_state()
        batch=collate_records(records())
        for name in MODEL_NAMES:
            torch.manual_seed(42)
            model=TemporalScaleModel(name).eval()
            self.assertTrue(torch.equal(state,torch.random.get_rng_state()))
            self.assertEqual(sum(p.numel() for p in model.parameters()),215461)
            for key,value in original.state_dict().items():
                if name==MODEL_NAMES[1] and key.startswith('local.encoder.features.6.'):
                    continue
                self.assertTrue(torch.equal(value,model.state_dict()[key]),key)
            if name==MODEL_NAMES[0]:
                with torch.no_grad():
                    torch.testing.assert_close(model(batch),original(batch),atol=0,rtol=0)
            else:
                conv=model.local.encoder.features[6]
                self.assertEqual([b.dilation[0] for b in conv.branches],[1,2,4])
                torch.testing.assert_close(torch.cat([b.weight for b in conv.branches]),original.local.encoder.features[6].weight)
                torch.testing.assert_close(torch.cat([b.bias for b in conv.branches]),original.local.encoder.features[6].bias)

    def test_all_unit_dilations_recover_original_convolution(self):
        original=torch.nn.Conv1d(64,64,5,stride=2,padding=2)
        x=torch.randn(3,64,40)
        torch.testing.assert_close(MultiScaleConv(original,(1,1,1))(x),original(x),atol=1e-6,rtol=1e-5)

    def test_padding_empty_records_gradients_and_roundtrip(self):
        batch=collate_records(records())
        model=TemporalScaleModel(MODEL_NAMES[1]).eval()
        prediction=model(batch)
        self.assertEqual(tuple(prediction.shape),(10,5))
        self.assertTrue(torch.isfinite(prediction).all())
        changed={**batch,'beats':batch['beats'].clone()}
        changed['beats'][~batch['beat_mask']]=1e5
        torch.testing.assert_close(model(changed),prediction)
        loss=torch.nn.functional.binary_cross_entropy_with_logits(prediction,batch['labels'])
        loss.backward()
        for branch in model.local.encoder.features[6].branches:
            self.assertTrue(torch.isfinite(branch.weight.grad).all())
            self.assertGreater(float(branch.weight.grad.abs().sum()),0)
        buffer=io.BytesIO()
        torch.save(model.state_dict(),buffer)
        buffer.seek(0)
        copy=TemporalScaleModel(MODEL_NAMES[1]).eval()
        copy.load_state_dict(torch.load(buffer,map_location='cpu'),strict=True)
        torch.testing.assert_close(copy(batch),prediction)

    def test_command_pair_and_notebook_compile_without_execution(self):
        commands=training_commands('data','cache','output')
        self.assertEqual(len(commands),2)
        for name,cmd in zip(MODEL_NAMES,commands):
            self.assertEqual(cmd[cmd.index('--model')+1],name)
            self.assertEqual(cmd[cmd.index('--epochs')+1],'40')
            self.assertEqual(cmd[cmd.index('--patience')+1],'5')
            self.assertEqual(cmd[cmd.index('--num-workers')+1],'0')
        nb=json.loads((Path(__file__).parent/'colab_temporal_scale.ipynb').read_text(encoding='utf-8'))
        for cell in nb['cells']:
            if cell['cell_type']=='code':
                self.assertEqual(cell['outputs'],[])
                compile('\n'.join(line for line in ''.join(cell['source']).splitlines() if not line.startswith('%')),'<cell>','exec')

    def test_runner_dispatch_without_launching_training(self):
        with tempfile.TemporaryDirectory() as temp:
            (Path(temp)/PEAK_FILE).write_text('{}')
            args=['runner','--data-dir',temp,'--cache-dir',temp,'--output-dir',temp,'--alignment']
            with patch('sys.argv',args), \
                 patch('approach_a.run_temporal_scale.subprocess.check_output',return_value='testcommit'), \
                 patch('approach_a.run_temporal_scale.subprocess.run') as launch:
                run_pair()
            commands=[c.args[0] for c in launch.call_args_list]
            self.assertEqual(len(commands),5)
            self.assertEqual(sum('train_temporal_scale.py' in c[2] for c in commands),2)
            self.assertEqual(sum('check_temporal_scale.py' in c[2] for c in commands),2)
            self.assertIn('summarize_temporal_scale.py',commands[-1][2])

    def test_post_training_summary_and_settings_guard(self):
        y=np.tile(np.eye(5),(6,1))
        frame=pd.DataFrame({'true_'+c:y[:,k] for k,c in enumerate(CLASSES)})
        for k,c in enumerate(CLASSES):
            frame['p_'+c]=.2+.6*y[:,k]
        meta=pd.DataFrame({'patient_id':np.repeat(np.arange(15),2)})
        base=dict(batch_size=128,lr=3e-4,weight_decay=.01,max_epochs=40,patience=5,
                  num_workers=0,cpu_threads=4,device='cpu',
                  parameters=215461,torch_version='test',best_epoch=1,training_seconds=0,
                  history=[dict(epoch=1,val_loss=.5)],validation={'macro_auroc':1.0})
        runs={key:dict(base) for key in ('control','multi')}
        with tempfile.TemporaryDirectory() as temp, \
             patch('approach_a.summarize_temporal_scale.load_exports',return_value=(meta,None,None,{'control':frame,'multi':frame},runs)), \
             patch('approach_a.summarize_temporal_scale.paired_deltas',side_effect=lambda *a,**k: paired_deltas(*a,repetitions=10,**k)):
            summarize(temp,temp)
            self.assertEqual(len(pd.read_csv(Path(temp)/'comparison.csv')),2)
            runs['multi']['lr']=1e-4
            with self.assertRaisesRegex(ValueError,'Unmatched'):
                summarize(temp,temp)


if __name__ == '__main__':
    unittest.main()
