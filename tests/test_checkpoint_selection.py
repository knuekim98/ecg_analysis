"""Independent folds, first-tie selection, shared stopping and metric collection."""
import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from experiments.active.checkpoint_selection.run import (
    SELECTORS, PROTOCOL, PRECISION, chosen_epoch, improved, split_evidence, selection_scores)
from experiments.active.checkpoint_selection.analyze import verify_history
from ecg.beat import preprocessing
from experiments.active.checkpoint_selection import run
from experiments.active.checkpoint_selection.repro import joint_bootstrap


class SelectionChecks(unittest.TestCase):
    def test_joint_bootstrap_keeps_identical_arms_and_offsets_paired(self):
        y=np.tile(np.array([[0.,1.],[1.,0.],[1.,1.],[0.,0.]]),(3,1))
        base=np.random.default_rng(2).uniform(.1,.9,size=y.shape)
        p=np.tile(base,(3,3,6,1,1))
        result=joint_bootstrap(y,p,np.arange(len(y)),repetitions=8)
        np.testing.assert_array_equal(result[['delta','ci95_low','ci95_high']],0.)
        with self.assertRaises(ValueError):joint_bootstrap(y,p[:,:,:5],np.arange(len(y)),repetitions=8)

    def test_independent_folds_and_patient_leak_rejected(self):
        train = pd.DataFrame(dict(strat_fold=range(1,7), patient_id=range(1,7)), index=range(1,7))
        select = pd.DataFrame(dict(strat_fold=[7], patient_id=[7]), index=[7])
        assess = pd.DataFrame(dict(strat_fold=[8], patient_id=[8]), index=[8])
        self.assertEqual(split_evidence(train, select, assess)['train']['ecg_ids'], list(range(1,7)))
        for a, b in ((train,select),(train,assess),(select,assess)):
            changed = b.copy(); changed['patient_id'] = a.patient_id.iloc[0]
            args = [train, select, assess]; args[1 if b is select else 2] = changed
            with self.assertRaisesRegex(ValueError, 'share patient'): split_evidence(*args)
        assess['strat_fold'] = 10
        with self.assertRaises(ValueError): split_evidence(train, select, assess)

    def test_strict_ties_extrema_and_invalid_metric(self):
        history = [dict(epoch=i+1, selection_bce=b, selection_auroc=a, selection_ap=p)
                   for i,(b,a,p) in enumerate(((.4,.8,.6),(.3,.85,.7),(.3,.9,.7),(.35,.88,.75)))]
        self.assertEqual([chosen_epoch(history,k) for k in SELECTORS], [2,3,4])
        for key in SELECTORS:
            self.assertFalse(improved(key,.5,.5))
            self.assertTrue(improved(key,.5,None))
            with self.assertRaises(ValueError): improved(key,np.nan,.5)

    def test_one_pass_metrics_match_reference_and_no_gradients(self):
        class Model(torch.nn.Module):
            def forward(self,batch): return batch['logits']
        y=torch.tensor([[1.,0.],[0.,1.],[1.,1.],[0.,0.]])
        z=torch.tensor([[2.,-2.],[-1.,1.],[1.,2.],[-2.,-1.]],requires_grad=True)
        model=Model().train()
        scores=selection_scores(model,[dict(logits=z[:3],labels=y[:3]),dict(logits=z[3:],labels=y[3:])],torch.device('cpu'))
        self.assertAlmostEqual(scores['bce'],float(torch.nn.functional.binary_cross_entropy_with_logits(z,y).detach()),places=6)
        self.assertEqual((scores['auroc'],scores['ap']),(1.,1.))
        self.assertFalse(model.training);self.assertIsNone(z.grad)

    def test_fold7_supported_but_fold10_never_opened(self):
        with patch.object(preprocessing,'read_metadata',side_effect=RuntimeError('reached loader')):
            with self.assertRaisesRegex(RuntimeError,'reached loader'): preprocessing.build_dataloaders(validation_fold=7)
            with self.assertRaises(ValueError): preprocessing.build_dataloaders(validation_fold=10)

    def test_stopping_budget_and_selection_epoch_verification(self):
        history=[dict(epoch=i,selection_bce=.3 if i==1 else .4,selection_auroc=.8+i*.01,
                      selection_ap=.7,train_loss=.5) for i in range(1,7)]
        state=dict(protocol=PROTOCOL,precision=PRECISION,classes=['CD','HYP','MI','NORM','STTC'],
                   train_folds=list(range(1,7)),selection_fold=7,assessment_fold=8,ema=False,
                   extra_residual=False,crop_average=False,parameters=215461,consistency_weight=1.,
                   batch_size=128,lr=3e-4,weight_decay=.01,history=history,selector='auroc',best_epoch=6)
        verify_history(state)
        with self.assertRaises(AssertionError): verify_history({**state,'best_epoch':5})
        with self.assertRaises(AssertionError): verify_history({**state,'history':history[:-1],'best_epoch':5})

    def test_freezes_all_selectors_before_any_assessment(self):
        class Loader(list): pass
        train, select, assess = Loader([None]), Loader([None]), Loader([None])
        for loader, folds in ((train,list(range(1,7))),(select,[7]),(assess,[8])):
            loader.dataset=SimpleNamespace(frame=pd.DataFrame(dict(strat_fold=folds,patient_id=folds),index=folds),
                normalization=dict(method='train_rms_v1',scale_mv=.2,fit_split='labeled_train_folds_1_to_6'))
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);(folder/run.PEAK_FILE).write_text('{}')
            args=SimpleNamespace(data_dir=folder,cache_dir=folder,output_dir=folder,num_workers=0)
            calls=[]
            def evaluate(model,loader,device,path,**kwargs):
                self.assertIs(loader,assess)
                self.assertEqual(len(list(folder.glob('*.pt'))),3)
                states=[torch.load(p) for p in folder.glob('*.pt')]
                self.assertTrue(all(len(s['history'])==6 for s in states))
                self.assertEqual(sorted(s['best_epoch'] for s in states),[1,1,6])
                path.mkdir();calls.append(path)
                return dict(overall=dict(macro_auroc=.8))
            with patch.object(run,'build_dataloaders',return_value=(dict(train=train,val=select),run.CLASSES,{})), \
                 patch.object(run,'assessment_loader',return_value=assess), \
                 patch.object(run,'epoch_loss',return_value=.5), \
                 patch.object(run,'selection_scores',side_effect=[dict(bce=.3,auroc=.8+i*.01,ap=.7) for i in range(6)]), \
                 patch.object(run,'evaluate_model',side_effect=evaluate),patch.object(run,'export_alignment'), \
                 patch.object(run,'tqdm'),patch.object(torch.cuda,'is_available',return_value=False):
                run.train_seed(args,42)
            self.assertEqual(len(calls),3)


if __name__ == '__main__': unittest.main()
