"""Context extraction keeps central crops/RNG/tokens and isolates outer information."""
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

from ecg.beat import train, run_study
from ecg.beat.cache import CLASSES, PEAK_FILE
from ecg.beat.consistency import ConsistencyModel, paired_loss
from ecg.beat.preprocessing import BeatDataset, collate_records
from ecg.beat.check_alignment import shifted_windows
from ecg.beat.summarize_study import validate_run
from experiments.active.extended_context.data import ContextDataset, context_windows, collate_context, ShiftedContext
from experiments.active.extended_context.model import ContextModel, MODEL_NAMES, PARAMETERS, WEIGHTS, PROJECTION_PREFIX


class ContextChecks(unittest.TestCase):
    def test_edges_empty_and_central_window(self):
        raw=np.arange(12000,dtype=np.float32).reshape(12,1000)
        centres=np.array([30,500,950]);beats,mask=context_windows(raw,centres,2.)
        self.assertEqual(beats.shape,(3,12,120));self.assertFalse(mask[0,:20].any());self.assertFalse(mask[-1,-20:].any())
        self.assertTrue((beats[0,:,:20]==0).all());self.assertTrue((beats[-1,:,-20:]==0).all())
        for i,c in enumerate(centres):np.testing.assert_array_equal(beats[i,:,20:100],raw[:,c-30:c+50]/2.)
        self.assertEqual(context_windows(raw,np.array([],dtype=int),1)[0].shape,(0,12,120))

    def test_paired_rng_central_crops_and_matched_offsets_reproduce_original(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'raw.npy';raw=np.random.default_rng(1).normal(size=(1,12,1000)).astype('float32');np.save(path,raw)
            args=(pd.DataFrame(index=[1]),np.eye(5,dtype='float32')[:1],np.array([0]),path,
                  {'1':dict(qrs500=[150,170,2500,4730,4750],source='consensus')},dict(method='train_rms_v1',scale_mv=.2))
            base=BeatDataset(*args,paired=True);extended=ContextDataset(*args,paired=True)
            np.random.seed(42);original=base[0];rng=np.random.get_state()
            np.random.seed(42);row=extended[0]
            np.testing.assert_equal(rng,np.random.get_state())
            for key in ('beats','beats2'):torch.testing.assert_close(row[key][...,20:100],original[key],atol=0,rtol=0)
            batch=collate_context([row]);self.assertEqual(batch['beats'].shape,(1,5,12,120))
            torch.manual_seed(42);reference=ConsistencyModel('beat-two-view-js').eval()
            torch.manual_seed(42);anchor=ContextModel(MODEL_NAMES[1]).eval()
            torch.testing.assert_close(anchor(batch),reference(collate_records([original])),atol=0,rtol=0)
            counts=[]
            for offset in (-4,-2,0,2,4):
                shifted=ShiftedContext(extended,offset)[0]
                expected,timing=shifted_windows(raw[0],args[4]['1']['qrs500'],.2,offset)
                np.testing.assert_array_equal(shifted['beats'][...,20:100],expected)
                np.testing.assert_array_equal(shifted['timing'],timing);counts.append(len(expected))
            self.assertEqual(len(set(counts)),1)
            base.signals._mmap.close();extended.signals._mmap.close()

    def test_matched_weights_rng_mask_and_real_information(self):
        models=[]
        torch.manual_seed(42);base=ConsistencyModel('beat-two-view-js');rng=torch.random.get_rng_state()
        for name in MODEL_NAMES:
            torch.manual_seed(42);model=ContextModel(name).eval();models.append(model)
            self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))
            self.assertEqual(sum(p.numel() for p in model.parameters()),PARAMETERS[name])
            for key,value in base.state_dict().items():
                if not key.startswith(PROJECTION_PREFIX):torch.testing.assert_close(model.state_dict()[key],value,atol=0,rtol=0)
        for key,value in models[0].state_dict().items():torch.testing.assert_close(models[2].state_dict()[key],value,atol=0,rtol=0)
        batch=dict(beats=torch.randn(2,3,12,120),sample_mask=torch.ones(2,3,120,dtype=torch.bool),beat_mask=torch.tensor([[True,True,False],[False,False,False]]))
        batch['sample_mask'][0,0,:20]=False
        original=[m(batch) for m in models];self.assertTrue(all(torch.isfinite(v).all() for v in original))
        changed=copy.deepcopy(batch);changed['beats'][...,:20]+=30;changed['beats'][...,100:]-=30
        torch.testing.assert_close(models[0](changed),original[0],atol=0,rtol=0)
        torch.testing.assert_close(models[1](changed),original[1],atol=0,rtol=0)
        self.assertGreater(float((models[2](changed)-original[2]).abs().max()),0)
        masked=copy.deepcopy(batch);masked['beats'][0,0,:,:20]=1e6
        torch.testing.assert_close(models[2](masked),original[2],atol=0,rtol=0)

    def test_second_view_uses_its_own_sample_mask(self):
        masks=[]
        class Probe(torch.nn.Module):
            def forward(self,batch):
                masks.append(batch['sample_mask'].clone());return batch['beats']
        batch=dict(beats=torch.zeros(2,5),beats2=torch.ones(2,5),labels=torch.ones(2,5),
            sample_mask=torch.ones(2,5,dtype=torch.bool),sample_mask2=torch.zeros(2,5,dtype=torch.bool))
        paired_loss(Probe(),batch,torch.nn.BCEWithLogitsLoss(),1.)
        self.assertTrue(masks[0].all());self.assertFalse(masks[1].any());self.assertTrue(batch['sample_mask'].all())

    def test_training_metadata_and_fold8_dispatch(self):
        class Loader(list):
            dataset=SimpleNamespace(normalization=dict(method='train_rms_v1',scale_mv=.2,fit_split='labeled_train_folds_1_to_7'))
        def epoch(model,loader,device,criterion,optimizer=None,progress=None,postfix=None,metric_name='val',consistency_weight=None,components=None):
            if optimizer is not None:components.update(train_bce=.4,train_js=.01);return .41
            return .3
        def evaluate(model,loader,device,folder,**kwargs):
            self.assertEqual(kwargs['split'],'fold8');folder.mkdir(parents=True);return {'overall':{'macro_auroc':.5}}
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp)/PEAK_FILE).write_text('{}')
            with patch('sys.argv',['train','--model',MODEL_NAMES[2],'--cache-dir',tmp,'--output-dir',tmp]), \
                 patch.object(train,'build_dataloaders',return_value=(dict(train=Loader([None]),val=Loader([None])),CLASSES,{})), \
                 patch.object(train,'epoch_loss',side_effect=epoch),patch.object(train,'evaluate_model',side_effect=evaluate), \
                 patch.object(train,'tqdm'),patch.object(torch,'get_num_threads',return_value=4),patch.object(torch.cuda,'is_available',return_value=False):
                train.main(ContextModel,MODEL_NAMES,'context',WEIGHTS)
            run=json.loads(next(Path(tmp).glob('*_validation/run.json')).read_text());validate_run(run,MODEL_NAMES[2],'context')
            bad=copy.deepcopy(run);bad['context']['before']=40
            with self.assertRaises(ValueError):validate_run(bad,MODEL_NAMES[2],'context')
        commands=run_study.training_commands('data','cache','out',2,'context')
        self.assertEqual(len(commands),3);self.assertTrue(all(c[-2:]==['--validation-fold','8'] for c in commands))
        with patch('sys.argv',['run','--validation-fold','9']),self.assertRaises(SystemExit):run_study.main('context')


if __name__=='__main__':unittest.main()
