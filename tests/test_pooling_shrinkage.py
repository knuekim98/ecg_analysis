import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch
from ecg.beat import train,run_study
from ecg.beat.cache import CLASSES,PEAK_FILE
from ecg.beat.consistency import ConsistencyModel
from ecg.beat.preprocessing import collate_records
from ecg.beat.summarize_study import validate_run
from experiments.active.pooling_shrinkage.model import PoolingModel,MODEL_NAMES,WEIGHTS
from experiments.active.pooling_shrinkage.analyze import weight_summary
from tests.test_beat_system import records


class PoolingChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(4)

    def test_initial_weights_rng_and_logits_match_anchor(self):
        batch=collate_records(records());torch.manual_seed(42)
        base=ConsistencyModel('beat-two-view-js').eval();rng=torch.random.get_rng_state()
        for name in MODEL_NAMES:
            torch.manual_seed(42);model=PoolingModel(name).eval()
            self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))
            self.assertEqual(sum(p.numel() for p in model.parameters()),215461)
            for key,value in base.state_dict().items():torch.testing.assert_close(model.state_dict()[key],value,atol=0,rtol=0)
            torch.testing.assert_close(model(batch),base(batch),atol=1e-7,rtol=1e-6)

    def test_shrinkage_weights_gradients_mask_and_missing(self):
        model=PoolingModel(MODEL_NAMES[1]).eval()
        encoded=torch.randn(2,3,128,requires_grad=True)
        mask=torch.tensor([[True,True,False],[False,False,False]])
        with torch.no_grad():model.attention.score.weight.normal_()
        raw,weights=model.attention(encoded,mask);pooled,mixed=model.pooled_features(encoded,mask)
        torch.testing.assert_close(pooled[0],.5*raw[0]+.5*encoded[0,:2].mean(0))
        torch.testing.assert_close(mixed[0,:2],.5*weights[0,:2]+.25)
        self.assertEqual(float(mixed[~mask].abs().sum()),0.)
        pooled.sum().backward();self.assertEqual(float(encoded.grad[~mask].abs().sum()),0.)
        a,b=weight_summary(mixed,mask);a0,b0=weight_summary(weights,mask)
        self.assertTrue((a>=a0-1e-6).all());torch.testing.assert_close(torch.tensor(b),.5*torch.tensor(b0))
        batch=collate_records(records());original=model(batch)
        changed={**batch,'beats':batch['beats'].clone()};changed['beats'][~batch['beat_mask']]=1e6
        torch.testing.assert_close(model(changed),original,atol=0,rtol=0)
        self.assertTrue(torch.isfinite(original).all())

    def test_training_metadata_and_dispatch(self):
        class Loader(list):
            dataset=SimpleNamespace(normalization=dict(method='train_rms_v1',scale_mv=.2,fit_split='labeled_train_folds_1_to_7'))
        def epoch(model,loader,device,criterion,optimizer=None,progress=None,postfix=None,metric_name='val',consistency_weight=None,components=None):
            if optimizer is not None:components.update(train_bce=.4,train_js=.01);return .41
            return .3
        def evaluate(model,loader,device,folder,**kwargs):
            self.assertEqual(kwargs['split'],'fold8');folder.mkdir(parents=True)
            return {'overall':{'macro_auroc':.5}}
        hashes=[]
        for name in MODEL_NAMES:
            with tempfile.TemporaryDirectory() as tmp:
                (Path(tmp)/PEAK_FILE).write_text('{}');torch.manual_seed(42)
                with patch('sys.argv',['train','--model',name,'--cache-dir',tmp,'--output-dir',tmp]), \
                     patch.object(train,'build_dataloaders',return_value=(dict(train=Loader([None]),val=Loader([None])),CLASSES,{})), \
                     patch.object(train,'epoch_loss',side_effect=epoch),patch.object(train,'evaluate_model',side_effect=evaluate), \
                     patch.object(train,'tqdm'),patch.object(torch.cuda,'is_available',return_value=False):
                    train.main(PoolingModel,MODEL_NAMES,'pool',WEIGHTS)
                run=json.loads(next(Path(tmp).glob('*_validation/run.json')).read_text());validate_run(run,name,'pool')
                hashes.append(run['initial_state_sha256']);wrong=copy.deepcopy(run);wrong['pooling']['attention_fraction']=.2
                with self.assertRaises(ValueError):validate_run(wrong,name,'pool')
        self.assertEqual(len(set(hashes)),1)
        commands=run_study.training_commands('data','cache','out',2,'pool')
        self.assertEqual(len(commands),2)
        self.assertTrue(all(c[-2:]==['--validation-fold','8'] for c in commands))


if __name__=='__main__':unittest.main()
