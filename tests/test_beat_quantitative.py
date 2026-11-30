"""Internal split, train-only scaling, initialization, gradients and dispatch."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from ecg.beat.preprocessing import build_dataloaders, collate_records
from ecg.beat.consistency import ConsistencyModel, paired_loss
from ecg.beat.run_study import main, training_commands
from ecg.beat.cache import PEAK_FILE
from experiments.active.quantitative_features.data import fit_scaler, transform, build_feature_loaders, FEATURES
from experiments.active.quantitative_features.model import QuantModel, MODEL_NAMES, PARAMETERS
from tests.test_beat_system import records

torch.set_num_threads(1)


class QuantitativeChecks(unittest.TestCase):
    def test_train_scaling_missing_constant_feature_and_validation_extreme(self):
        train = np.array([[1.,2.],[2.,2.],[3.,np.nan]])
        scaler = fit_scaler(train)
        self.assertEqual(scaler['median'],[2.,2.])
        out = transform(np.array([[1000.,np.nan],[-1000.,3.]]),scaler)
        np.testing.assert_array_equal(out,[[5.,0.,0.,1.],[-5.,1.,0.,0.]])
        self.assertEqual(fit_scaler(train),scaler)
        with self.assertRaisesRegex(ValueError,'entirely missing'):
            fit_scaler(np.full((3,2),np.nan))

    def test_internal_split_excludes_fold9_and_fits_rms_only_on_1_to_7(self):
        frame = pd.DataFrame({'patient_id':[1,2,3,4], 'strat_fold':[1,7,8,9]},index=[11,12,13,14])
        peaks = {str(i):dict(qrs500=[500,1500,2500],source='consensus',n_complete=3) for i in frame.index}
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'raw.npy'
            raw=np.empty((4,12,1000),dtype=np.float32)
            raw[0]=2.;raw[1]=4.;raw[2]=100.;raw[3]=np.nan
            np.save(path,raw)
            mapped=np.load(path,mmap_mode='r')
            with patch('ecg.beat.preprocessing.read_metadata',return_value=(frame,frame,np.zeros((4,5),np.float32))), \
                 patch('ecg.beat.preprocessing.load_peak_cache',return_value={'records':peaks,'manifest':{}}), \
                 patch('ecg.beat.preprocessing.load_signal_cache',return_value=mapped):
                loaders,_,_=build_dataloaders(Path(tmp),Path(tmp),validation_fold=8)
                confirm,_,_=build_dataloaders(Path(tmp),Path(tmp),validation_fold=9)
            self.assertEqual(confirm['train'].dataset.frame.index.tolist(),[11,12,13])
            self.assertEqual(confirm['val'].dataset.frame.index.tolist(),[14])
            self.assertAlmostEqual(confirm['train'].dataset.normalization['scale_mv'],np.sqrt((4+16+10000)/3))
            self.assertEqual(confirm['train'].dataset.normalization['fit_split'],'labeled_train_folds_1_to_8')
            self.assertEqual(loaders['train'].dataset.frame.index.tolist(),[11,12])
            self.assertEqual(loaders['val'].dataset.frame.index.tolist(),[13])
            norm=loaders['train'].dataset.normalization
            self.assertAlmostEqual(norm['scale_mv'],np.sqrt(10))
            self.assertEqual(norm['fit_split'],'labeled_train_folds_1_to_7')
            table=pd.DataFrame([[1.]*5,[3.]*5,[100.]*5],index=[11,12,13],columns=FEATURES)
            with patch('experiments.active.quantitative_features.data.build_dataloaders',return_value=(loaders,['x'],{})), \
                 patch('experiments.active.quantitative_features.data.feature_table',return_value=(table,{})):
                combined,_,_=build_feature_loaders()
            self.assertEqual(combined['train'].dataset.settings['scaler']['median'],[2.]*5)
            row=next(iter(combined['val']))
            np.testing.assert_array_equal(row['quantitative'],[[5.]*5+[0.]*5])
            self.assertEqual(row['ecg_id'],[13])
            combined['val'].dataset.signals._mmap.close()
            mapped._mmap.close()

    def test_fold8_replay_refuses_old_fold9_scale(self):
        with self.assertRaisesRegex(ValueError,'folds 1-7'):
            build_feature_loaders(normalization=dict(method='train_rms_v1',scale_mv=1.,fit_split='labeled_train_folds_1_to_8'))

    def test_matched_initial_outputs_then_real_features_get_gradient(self):
        batch=collate_records(records());batch['beats2']=batch['beats']*.9
        batch['quantitative']=torch.arange(len(batch['labels'])*10,dtype=torch.float32).reshape(-1,10)/10
        torch.manual_seed(42);original=ConsistencyModel('beat-two-view-js').eval()
        initial=[]
        for name in MODEL_NAMES:
            torch.manual_seed(42);model=QuantModel(name).eval()
            self.assertEqual(sum(p.numel() for p in model.parameters()),PARAMETERS)
            torch.testing.assert_close(model(batch),original(batch),rtol=0,atol=0)
            initial.append({k:v.clone() for k,v in model.state_dict().items()})
            model.train();loss,_,_=paired_loss(model,batch,torch.nn.BCEWithLogitsLoss(),1.)
            loss.backward()
            self.assertTrue(torch.isfinite(model.quant_head[-1].weight.grad).all())
            self.assertGreater(float(model.quant_head[-1].weight.grad.abs().sum()),0.)
            self.assertEqual(int(model.local.encoder.features[1].num_batches_tracked),2)
            with torch.no_grad():model.quant_head[-1].weight.fill_(.1)
            model.eval();changed={**batch,'quantitative':batch['quantitative']+1}
            if name==MODEL_NAMES[0]:
                torch.testing.assert_close(model(batch),model(changed),rtol=0,atol=0)
            else:
                self.assertGreater(float((model(batch)-model(changed)).abs().max()),0.)
        for key in initial[0]:
            torch.testing.assert_close(initial[0][key],initial[1][key],rtol=0,atol=0)

    def test_two_arm_dispatch_and_protocol(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp)/PEAK_FILE).write_text('{}')
            with patch('sys.argv',['run','--data-dir',tmp,'--cache-dir',tmp,'--output-dir',tmp,'--num-workers','2']), \
                 patch('ecg.beat.run_study.subprocess.check_output',return_value='test'), \
                 patch('ecg.beat.run_study.subprocess.run') as launch:
                main(study='quant')
            commands=[call.args[0] for call in launch.call_args_list]
            self.assertEqual(len(commands),5)
            self.assertEqual(commands[:4:2],training_commands(tmp,tmp,tmp,2,'quant'))
            self.assertEqual(json.loads((Path(tmp)/'environment.json').read_text())['protocol'],'quantitative_features_internal8_v1')

    def test_confirmation_commands_keep_recipe_and_change_only_fold(self):
        internal=training_commands('data','cache','out',2,'quant',8)
        confirmation=training_commands('data','cache','out',2,'quant',9)
        for a,b in zip(internal,confirmation):
            self.assertEqual(a[:-1],b[:-1])
            self.assertEqual(a[-2:],['--validation-fold','8'])
            self.assertEqual(b[-2:],['--validation-fold','9'])


if __name__=='__main__':
    unittest.main()
