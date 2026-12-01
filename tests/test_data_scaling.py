import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from ecg.beat import train,run_study
from ecg.beat.cache import CLASSES,PEAK_FILE
from ecg.beat.preprocessing import BeatDataset,collate_records
from ecg.beat.summarize_study import validate_run
from experiments.active.data_scaling.data import cohort,build_scaling_loaders,validate_cohort,verify_refitted_scale
from experiments.active.data_scaling.model import MODEL_NAMES,WEIGHTS,ScalingModel,FRACTIONS


def fixture():
    frame=pd.DataFrame(dict(patient_id=np.repeat(np.arange(20),5),strat_fold=1),index=np.arange(100))
    return frame,np.tile(np.eye(5,dtype=np.float32),(20,1))


class ScalingChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(4)

    def test_scale_audit_accepts_only_roundoff_not_different_fit(self):
        saved=dict(method='train_rms_v1',fit_split='subset_25',scale_mv=.23)
        actual={**saved,'scale_mv':np.nextafter(.23,1.)}
        self.assertLess(verify_refitted_scale(actual,saved),1e-15)
        with self.assertRaises(ValueError):verify_refitted_scale({**saved,'scale_mv':.2300001},saved)
        with self.assertRaises(ValueError):verify_refitted_scale({**saved,'fit_split':'subset_50'},saved)

    def test_nested_whole_patients_and_unchanged_rng(self):
        frame,labels=fixture();patients=[]
        np.random.seed(7);expected=np.random.random();np.random.seed(7)
        for fraction in (.25,.5,1.):
            keep,settings=cohort(frame,labels,fraction)
            got=set(frame.loc[keep].patient_id);patients.append(got)
            self.assertEqual(int(keep.sum()),len(got)*5)
            self.assertEqual(settings['sampled_records_per_round'],100)
            self.assertEqual(settings['positive_counts'],[len(got)]*5)
        self.assertLess(patients[0],patients[1]);self.assertLess(patients[1],patients[2])
        self.assertEqual(np.random.random(),expected)
        frame.iloc[0,frame.columns.get_loc('strat_fold')]=8
        with self.assertRaises(ValueError):cohort(frame,labels,.5)

    def test_subset_only_rms_and_equal_sampler_exposure(self):
        frame,labels=fixture()
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'raw.npy';raw=np.broadcast_to(np.arange(1,101,dtype=np.float32)[:,None,None],(100,12,1000)).copy();np.save(path,raw)
            results=[]
            for fraction in (.25,.5,1.):
                dataset=BeatDataset(frame.copy(),labels.copy(),np.arange(100),path,{}, {})
                val=SimpleNamespace(normalization=None)
                loaders={'train':DataLoader(dataset,batch_size=128,collate_fn=collate_records),'val':SimpleNamespace(dataset=val)}
                with patch('experiments.active.data_scaling.data.build_dataloaders',return_value=(loaders,CLASSES,{})):
                    got,_,_=build_scaling_loaders(fraction=fraction,validation_fold=8)
                selected=got['train'].dataset
                expected=np.sqrt(np.square(raw[selected.signal_indices].astype(np.float64)).mean())
                self.assertEqual(selected.normalization['scale_mv'],expected)
                self.assertEqual(val.normalization,selected.normalization)
                sampled=list(got['train'].sampler);self.assertEqual(len(sampled),100)
                self.assertTrue(all(0<=i<len(selected) for i in sampled))
                results.append(len(got['train']))
            self.assertEqual(len(set(results)),1)

    def test_fixed_budget_export_and_cohort_validation(self):
        frame,labels=fixture();_,settings=cohort(frame,labels,.5)
        class Loader(list):
            dataset=SimpleNamespace(scaling=settings,normalization=dict(method='train_rms_v1',scale_mv=.2,
                fit_split='labeled_train_folds_1_to_7_subset_50'))
        calls=[]
        def epoch(model,loader,device,criterion,optimizer=None,progress=None,postfix=None,metric_name='val',consistency_weight=None,components=None):
            if optimizer is not None:
                calls.append(1);components.update(train_bce=.4,train_js=.01);return .41
            return .3
        def evaluate(model,loader,device,folder,**kwargs):
            self.assertEqual(kwargs['split'],'fold8');folder.mkdir(parents=True)
            return {'overall':{'macro_auroc':.5}}
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp)/PEAK_FILE).write_text('{}')
            with patch('sys.argv',['train','--model',MODEL_NAMES[1],'--cache-dir',tmp,'--output-dir',tmp,'--patience','41']), \
                 patch.object(train,'build_dataloaders',return_value=(dict(train=Loader([None]),val=Loader([None])),CLASSES,{})), \
                 patch.object(train,'epoch_loss',side_effect=epoch),patch.object(train,'evaluate_model',side_effect=evaluate), \
                 patch.object(train,'tqdm'),patch.object(torch.cuda,'is_available',return_value=False):
                train.main(ScalingModel,MODEL_NAMES,'curve',WEIGHTS)
            run=json.loads(next(Path(tmp).glob('*_validation/run.json')).read_text())
            validate_run(run,MODEL_NAMES[1],'curve');validate_cohort(run,frame,labels)
            self.assertEqual(len(calls),40)
            wrong=copy.deepcopy(run);wrong['data_scaling']['train_record_sha256']='wrong'
            with self.assertRaises(ValueError):validate_cohort(wrong,frame,labels)
        commands=run_study.training_commands('data','cache','out',2,'curve')
        self.assertEqual(len(commands),3)
        for c in commands:
            self.assertEqual(c[c.index('--patience')+1],'41');self.assertEqual(c[-2:],['--validation-fold','8'])


if __name__=='__main__':unittest.main()
