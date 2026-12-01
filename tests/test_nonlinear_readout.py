"""Controlled readout initialization, learnability, masking, protocol and dispatch."""
import copy
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import pandas as pd

from ecg.beat import train, run_study
from ecg.beat.cache import CLASSES, PEAK_FILE
from ecg.beat.consistency import ConsistencyModel
from ecg.beat.preprocessing import collate_records
from ecg.beat.summarize_study import validate_run
from experiments.active.nonlinear_readout.model import ReadoutModel, MODEL_NAMES, PARAMETERS, WEIGHTS
from experiments.active.nonlinear_readout.analyze import decision
from tests.test_beat_system import records
from tools import start_vast


class ReadoutChecks(unittest.TestCase):
    def test_primary_cannot_be_replaced_by_secondary_gain(self):
        rows=[]
        for contrast in ('gelu minus control','gelu minus affine','affine minus control'):
            for metric in ('macro_auroc','macro_ap',*[c+'_auroc' for c in CLASSES]):
                rows.append(dict(contrast=contrast,metric=metric,delta=.01,ci95_low=.001,ci95_high=.02))
        paired=pd.DataFrame(rows)
        robust=pd.DataFrame([dict(contrast='gelu minus control',metric='worst_offset_auroc',ci95_high=.01)])
        self.assertTrue(decision(paired,robust)['further_seed_candidate'])
        paired.loc[(paired.contrast=='gelu minus control')&(paired.metric=='macro_auroc'),'ci95_low']=-.01
        result=decision(paired,robust)
        self.assertFalse(result['further_seed_candidate'])
        self.assertTrue(result['nonlinearity_supported'])
        paired.loc[paired.contrast=='gelu minus affine','ci95_low']=-.01
        self.assertFalse(decision(paired,robust)['nonlinearity_supported'])

    def test_exact_base_rng_initial_logits_and_equal_candidate_tensors(self):
        batch=collate_records(records())
        torch.manual_seed(42);base=ConsistencyModel('beat-two-view-js').eval()
        state=torch.random.get_rng_state();initial=base(batch)
        candidates=[]
        for name in MODEL_NAMES:
            torch.manual_seed(42);model=ReadoutModel(name).eval()
            self.assertTrue(torch.equal(state,torch.random.get_rng_state()))
            self.assertEqual(sum(p.numel() for p in model.parameters()),PARAMETERS[name])
            for key,value in base.state_dict().items():
                torch.testing.assert_close(model.state_dict()[key],value,atol=0,rtol=0)
            torch.testing.assert_close(model(batch),initial,atol=0,rtol=0)
            candidates.append(model)
        for a,b in zip(candidates[1].residual.parameters(),candidates[2].residual.parameters()):
            torch.testing.assert_close(a,b,atol=0,rtol=0)

    def test_zero_final_is_learnable_and_affine_branch_collapses(self):
        pooled=torch.randn(7,128)
        model=ReadoutModel(MODEL_NAMES[2]);branch=model.residual[0]
        optimizer=torch.optim.SGD(branch.parameters(),lr=.1)
        (branch(pooled)-1).square().mean().backward()
        self.assertGreater(float(branch[-1].weight.grad.abs().sum()),0)
        self.assertEqual(float(branch[0].weight.grad.abs().sum()),0)
        optimizer.step();optimizer.zero_grad()
        branch(pooled).square().mean().backward()
        self.assertGreater(float(branch[0].weight.grad.abs().sum()),0)
        affine=ReadoutModel(MODEL_NAMES[1]).residual[0]
        with torch.no_grad():affine[-1].weight.normal_();affine[-1].bias.normal_()
        effective_weight=affine[-1].weight@affine[0].weight
        effective_bias=affine[-1].weight@affine[0].bias+affine[-1].bias
        torch.testing.assert_close(affine(pooled),pooled@effective_weight.T+effective_bias)

    def test_learned_branch_ignores_padding_and_token_order(self):
        model=ReadoutModel(MODEL_NAMES[2]).eval()
        with torch.no_grad():
            for branch in model.residual:branch[-1].weight.normal_()
            model.attention.score.weight.normal_()
        batch=collate_records(records());original=model(batch)
        self.assertTrue(torch.isfinite(original).all())
        modified={**batch,'beats':batch['beats'].clone()}
        modified['beats'][~batch['beat_mask']]=1e6
        torch.testing.assert_close(model(modified),original,atol=0,rtol=0)
        reversed_batch={**batch,'beats':batch['beats'].flip(1),'beat_mask':batch['beat_mask'].flip(1)}
        torch.testing.assert_close(model(reversed_batch),original)

    def test_training_metadata_shared_hash_and_unweighted_selection(self):
        class Loader(list):
            dataset=SimpleNamespace(normalization=dict(method='train_rms_v1',scale_mv=.2,fit_split='labeled_train_folds_1_to_7'))
        hashes=[]
        for name in MODEL_NAMES:
            epochs=[]
            def epoch(model,loader,device,criterion,optimizer=None,progress=None,postfix=None,
                      metric_name='val',consistency_weight=None,components=None):
                self.assertIsInstance(criterion,torch.nn.BCEWithLogitsLoss)
                if optimizer is not None:
                    self.assertEqual(consistency_weight,1.)
                    components.update(train_bce=.4,train_js=.01);return .41
                epochs.append(1);return .3 if len(epochs)==2 else .5
            def evaluate(model,loader,device,folder,**kwargs):
                self.assertEqual(kwargs['split'],'fold8');folder.mkdir(parents=True)
                return {'overall':{'macro_auroc':.5}}
            with tempfile.TemporaryDirectory() as tmp:
                (Path(tmp)/PEAK_FILE).write_text('{}');torch.manual_seed(42)
                with patch('sys.argv',['train','--model',name,'--cache-dir',tmp,'--output-dir',tmp]), \
                     patch.object(train,'build_dataloaders',return_value=(dict(train=Loader([None]),val=Loader([None])),CLASSES,{})) as load, \
                     patch.object(train,'epoch_loss',side_effect=epoch),patch.object(train,'evaluate_model',side_effect=evaluate), \
                     patch.object(train,'tqdm'),patch.object(torch,'get_num_threads',return_value=4),patch.object(torch.cuda,'is_available',return_value=False):
                    train.main(ReadoutModel,MODEL_NAMES,'head',WEIGHTS)
                self.assertEqual(load.call_args.kwargs['validation_fold'],8)
                run=json.loads(next(Path(tmp).glob('*_validation/run.json')).read_text())
                validate_run(run,name,'head');hashes.append(run['shared_initial_state_sha256'])
                self.assertEqual(run['best_epoch'],2);self.assertEqual(len(run['history']),7)
                for field,value in [('parameters',1),('validation_split','fold9'),('shared_initial_state_sha256','')]:
                    bad=copy.deepcopy(run);bad[field]=value
                    with self.assertRaises(ValueError):validate_run(bad,name,'head')
        self.assertEqual(len(set(hashes)),1)

    def test_runner_and_vast_dispatch_fold8_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/PEAK_FILE).write_text('{}')
            with patch('sys.argv',['run','--cache-dir',tmp,'--output-dir',tmp]), \
                 patch.object(run_study.subprocess,'check_output',return_value='a'*40),patch.object(run_study.subprocess,'run') as call:
                run_study.main('head')
            commands=[c.args[0] for c in call.call_args_list]
            self.assertEqual(len(commands),7)
            self.assertEqual([c[c.index('--model')+1] for c in commands[:6:2]],list(MODEL_NAMES))
            self.assertTrue(all(c[-2:]==['--validation-fold','8'] for c in commands[:6:2]))
            with patch('sys.argv',['run','--validation-fold','9']),self.assertRaises(SystemExit):run_study.main('head')
            (root/'tools').mkdir();(root/'tools/run_vast.sh').write_text('#!/bin/bash\n')
            output='ECG_RUN_DIR=/workspace/ecg_checkpoints/active/nonlinear_readout/20261201T000000Z\n'
            with patch.object(start_vast,'ROOT',root),patch('sys.argv',['start','--port','2222','--study','head','--remote-data-dir','/workspace/ecg_data/existing']), \
                 patch.object(start_vast.subprocess,'check_output',return_value='a'*40), \
                 patch.object(start_vast.subprocess,'run',return_value=subprocess.CompletedProcess([],0,output,'')):
                start_vast.main()
            self.assertEqual(json.loads((root/'outputs/_transfer/vast_last_run.json').read_text())['validation_fold'],8)


if __name__=='__main__':unittest.main()
