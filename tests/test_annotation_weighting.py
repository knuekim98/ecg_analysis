import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch

from ecg.beat import train,run_study
from ecg.beat.cache import CLASSES,PEAK_FILE
from ecg.beat.consistency import paired_loss
from ecg.beat.preprocessing import collate_records
from ecg.beat.summarize_study import validate_run
from ecg.beat.analysis import load_exports
from ecg.beat.evaluate import score_predictions
from experiments.active.annotation_weighting.data import make_weights
from experiments.active.annotation_weighting.model import ConfidenceModel,ConfidenceBCE,MODEL_NAMES,WEIGHTS
from tests.test_beat_system import records


def fixture():
    statements=pd.DataFrame(dict(diagnostic=1,diagnostic_class=CLASSES),index=CLASSES)
    frame=pd.DataFrame(dict(strat_fold=[1,2,3,4],scp_codes=["{'CD':50,'HYP':100}","{'CD':100,'HYP':35}","{'STTC':0}","{'MI':80,'NORM':100}"]))
    labels=np.array([[1,1,0,0,0],[1,1,0,0,0],[0,0,0,0,1],[0,0,1,1,0]],dtype=np.float32)
    return frame,labels,statements


class ConfidenceChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(4)

    def test_unknown_unchanged_and_target_class_totals_matched(self):
        frame,labels,statements=fixture();old=labels.copy()
        control,_=make_weights(frame,labels,statements,MODEL_NAMES[0])
        mean,info=make_weights(frame,labels,statements,MODEL_NAMES[1])
        individual,other=make_weights(frame,labels,statements,MODEL_NAMES[2])
        np.testing.assert_array_equal(control,1.)
        np.testing.assert_array_equal(labels,old)
        for target in (0,1):np.testing.assert_allclose((mean*(labels==target)).sum(0),(individual*(labels==target)).sum(0),atol=1e-6)
        self.assertAlmostEqual(float(mean.mean()),1.,places=6);self.assertAlmostEqual(float(individual.mean()),1.,places=6)
        self.assertAlmostEqual(float(individual[2,4]),1/info['normalizer'],places=6)
        self.assertAlmostEqual(float(individual[0,0]),.5/info['normalizer'],places=6)
        frame.loc[0,'strat_fold']=8
        with self.assertRaises(ValueError):make_weights(frame,labels,statements,MODEL_NAMES[1])

    def test_multiple_export_arms_keep_validation_record_ids(self):
        frame,labels,statements=fixture()
        frame=pd.concat([frame,frame.assign(strat_fold=8)],ignore_index=True)
        frame.index.name='ecg_id';frame['patient_id']=range(len(frame))
        labels=np.concatenate([labels,labels]);ids=frame.index[4:];probabilities=np.full((4,5),.4)
        metrics=score_predictions(labels[4:],probabilities)
        stems={}
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);statements.to_csv(folder/'scp_statements.csv')
            for name in MODEL_NAMES:
                stem='confidence_'+name+'_qrs-v1_seed42';stems[name]=stem
                directory=folder/(stem+'_validation');directory.mkdir()
                _,settings=make_weights(frame.iloc[:4],labels[:4],statements,name)
                run=dict(model_name=name,seed=42,classes=CLASSES,validation=metrics,family='confidence',
                         confidence_weights=settings,normalization={},qrs_manifest={},qrs_cache_sha256='x',augmentation={})
                (directory/'run.json').write_text(json.dumps(run))
                pred=pd.DataFrame({'ecg_id':ids,'source':'qrs','n_beats':5})
                for c,label in enumerate(CLASSES):pred['true_'+label]=labels[4:,c];pred['p_'+label]=probabilities[:,c]
                pred.to_csv(directory/'validation_predictions.csv',index=False)
            with patch('ecg.beat.analysis.read_metadata',return_value=(frame,frame,labels)):
                _,_,_,frames,_=load_exports(folder,folder,stems,validation_fold=8)
            self.assertEqual(len(frames),3)

    def test_weighted_loss_gradient_plain_logging_and_collation(self):
        rows=records()
        for row in rows:row['beats2']=row['beats'].clone();row['supervised_weights']=torch.ones(5)
        batch=collate_records(rows);model=ConfidenceModel(MODEL_NAMES[0]).eval()
        extra={};loss,bce,js=paired_loss(model,batch,ConfidenceBCE(),1.,components=extra)
        original={k:v for k,v in batch.items() if k!='supervised_weights'}
        plain,_,_=paired_loss(model,original,torch.nn.BCEWithLogitsLoss(),1.)
        torch.testing.assert_close(loss,plain,atol=0,rtol=0)
        torch.testing.assert_close(extra['plain_bce'],bce,atol=0,rtol=0)
        logits=torch.randn(4,5,requires_grad=True);labels=torch.eye(5)[:4];weights=torch.full_like(labels,.5)
        weighted=ConfidenceBCE()(logits,labels,weights);weighted.backward()
        torch.testing.assert_close(logits.grad,(logits.detach().sigmoid()-labels)*weights/labels.numel())

    def test_training_metadata_weighted_total_and_unweighted_validation(self):
        frame,labels,statements=fixture();_,settings=make_weights(frame,labels,statements,MODEL_NAMES[2])
        class Loader(list):
            dataset=SimpleNamespace(confidence_weights=settings,normalization=dict(method='train_rms_v1',scale_mv=.2,fit_split='labeled_train_folds_1_to_7'))
        def epoch(model,loader,device,criterion,optimizer=None,progress=None,postfix=None,metric_name='val',consistency_weight=None,components=None):
            if optimizer is not None:
                self.assertIsInstance(criterion,ConfidenceBCE)
                components.update(train_bce=.4,train_supervised=.3,train_js=.01);return .31
            self.assertIsInstance(criterion,torch.nn.BCEWithLogitsLoss);return .3
        def evaluate(model,loader,device,folder,**kwargs):
            self.assertEqual(kwargs['split'],'fold8');folder.mkdir(parents=True)
            return {'overall':{'macro_auroc':.5}}
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp)/PEAK_FILE).write_text('{}')
            with patch('sys.argv',['train','--model',MODEL_NAMES[2],'--cache-dir',tmp,'--output-dir',tmp]), \
                 patch.object(train,'build_dataloaders',return_value=(dict(train=Loader([None]),val=Loader([None])),CLASSES,{})), \
                 patch.object(train,'epoch_loss',side_effect=epoch),patch.object(train,'evaluate_model',side_effect=evaluate), \
                 patch.object(train,'tqdm'),patch.object(torch.cuda,'is_available',return_value=False):
                train.main(ConfidenceModel,MODEL_NAMES,'confidence',WEIGHTS)
            run=json.loads(next(Path(tmp).glob('*_validation/run.json')).read_text());validate_run(run,MODEL_NAMES[2],'confidence')
            run['confidence_weights']['unknown_weight']=0.
            with self.assertRaises(ValueError):validate_run(run,MODEL_NAMES[2],'confidence')
        commands=run_study.training_commands('data','cache','out',2,'confidence')
        self.assertEqual(len(commands),3)
        self.assertTrue(all(c[-2:]==['--validation-fold','8'] for c in commands))


if __name__=='__main__':unittest.main()
