from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from ecg.beat import train
from ecg.beat.cache import CLASSES,PEAK_FILE
from ecg.beat.preprocessing import BeatDataset
from ecg.beat.summarize_study import validate_run
from experiments.active.baseline_wander.data import BaselineWander,build_wander_loaders
from experiments.active.baseline_wander.model import MODEL_NAMES,WEIGHTS,WanderModel


class WanderChecks(unittest.TestCase):
    def test_limb_relations_scale_cache_and_matched_rng(self):
        raw=np.zeros((12,1000),dtype=np.float32)
        np.random.seed(42);control=BaselineWander(0)(raw,7);after0=np.random.randint(1000000)
        np.random.seed(42);noisy=BaselineWander(.02)(raw,7);after1=np.random.randint(1000000)
        self.assertEqual(after0,after1);self.assertEqual(noisy.dtype,np.float32)
        self.assertFalse(np.any(control));self.assertFalse(np.any(raw))
        self.assertLessEqual(float(np.abs(noisy[[0,1,6,7,8,9,10,11]]).max()),.020001)
        self.assertGreater(float(noisy.std()),.005)
        for actual,expected in [(noisy[2],noisy[1]-noisy[0]),(noisy[3],-(noisy[0]+noisy[1])/2),
                                (noisy[4],noisy[0]-noisy[1]/2),(noisy[5],noisy[1]-noisy[0]/2)]:
            np.testing.assert_allclose(actual,expected,atol=1e-8)
        # A slow waveform, not independent sample noise.
        self.assertLess(float(np.abs(np.diff(noisy,axis=1)).max()),.0013)
        fixed=BaselineWander(.02,1701)
        np.testing.assert_array_equal(fixed(raw,7),fixed(raw,7))
        self.assertFalse(np.array_equal(fixed(raw,7),fixed(raw,8)))
        with self.assertRaises(ValueError):BaselineWander(-.1)
        with self.assertRaises(ValueError):fixed(np.zeros((8,1000)),7)

    def test_transform_once_before_both_crops_and_validation_unchanged(self):
        frame=pd.DataFrame(index=[7]);signals=np.ones((1,12,1000),dtype=np.float32)
        records={'7':{'qrs500':[1000,2000,3000],'source':'test','n_complete':3}}
        base=BeatDataset(frame,np.zeros((1,5),dtype=np.float32),np.array([0]),'unused',records,
                         {'method':'train_rms_v1','scale_mv':1.},paired=True)
        base.signals=signals
        calls=[]
        def transform(raw,ecg_id):calls.append(ecg_id);return raw+3
        base.raw_transform=transform;row=base[0]
        self.assertEqual(calls,[7])
        self.assertTrue(torch.all(row['beats']==4) and torch.all(row['beats2']==4))
        self.assertTrue(np.all(signals==1))
        loaders={k:SimpleNamespace(dataset=SimpleNamespace(raw_transform=None)) for k in ('train','val')}
        with patch('experiments.active.baseline_wander.data.build_dataloaders',return_value=(loaders,[],{})):
            got,_,_=build_wander_loaders(peak_mv=.02)
        self.assertIsInstance(got['train'].dataset.raw_transform,BaselineWander)
        self.assertIsNone(got['val'].dataset.raw_transform)

    def test_exported_noise_protocol_and_clean_fold8_selection(self):
        class Loader(list):
            dataset=SimpleNamespace(normalization=dict(method='train_rms_v1',scale_mv=.2,fit_split='labeled_train_folds_1_to_7'))
        def epoch(model,loader,device,criterion,optimizer=None,progress=None,postfix=None,metric_name='val',consistency_weight=None,components=None):
            if optimizer is not None:components.update(train_bce=.4,train_js=.01);return .41
            return .3
        def evaluate(model,loader,device,folder,**kwargs):
            self.assertEqual(kwargs['split'],'fold8');folder.mkdir(parents=True)
            return {'overall':{'macro_auroc':.5}}
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp)/PEAK_FILE).write_text('{}')
            with patch('sys.argv',['train','--model',MODEL_NAMES[1],'--cache-dir',tmp,'--output-dir',tmp]), \
                 patch.object(train,'build_dataloaders',return_value=(dict(train=Loader([None]),val=Loader([None])),CLASSES,{})), \
                 patch.object(train,'epoch_loss',side_effect=epoch),patch.object(train,'evaluate_model',side_effect=evaluate), \
                 patch.object(train,'tqdm'),patch.object(torch,'get_num_threads',return_value=4),patch.object(torch.cuda,'is_available',return_value=False):
                train.main(WanderModel,MODEL_NAMES,'wander',WEIGHTS)
            import json
            run=json.loads(next(Path(tmp).glob('*_validation/run.json')).read_text());validate_run(run,MODEL_NAMES[1],'wander')
            self.assertEqual(run['baseline_wander']['peak_mv'],.02)


if __name__=='__main__':unittest.main()
