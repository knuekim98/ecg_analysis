import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from ecg.beat.preprocessing import BeatDataset,collate_records
from ecg.beat import train,run_study
from ecg.beat.cache import CLASSES,PEAK_FILE
from ecg.beat.summarize_study import validate_run
from experiments.active.encoder_capacity.model import CapacityModel,MODEL_NAMES,PARAMETERS,PREFIXES,WEIGHTS


class CapacityChecks(unittest.TestCase):
    def test_shared_tensors_rng_and_output_shape(self):
        torch.set_num_threads(4);torch.manual_seed(42);a=CapacityModel(MODEL_NAMES[0]);rng=torch.get_rng_state()
        torch.manual_seed(42);b=CapacityModel(MODEL_NAMES[1]);self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        for name,model in zip(MODEL_NAMES,(a,b)):
            self.assertEqual(sum(p.numel() for p in model.parameters()),PARAMETERS[name])
        for key,value in a.state_dict().items():
            if not key.startswith(PREFIXES):torch.testing.assert_close(value,b.state_dict()[key],rtol=0,atol=0)
        for model,length in ((a,80),(b,80)):
            batch=dict(beats=torch.randn(2,3,12,length),beat_mask=torch.tensor([[True,False,False],[False,False,False]]),timing=torch.zeros(2,3,5))
            model.eval();p=model(batch);self.assertEqual(p.shape,(2,5));self.assertTrue(torch.isfinite(p).all())
            batch['beats'][~batch['beat_mask']]=1e8;torch.testing.assert_close(p,model(batch),rtol=0,atol=0)

    def test_train_protocol_and_dispatch(self):
        class Loader(list):
            dataset=SimpleNamespace(normalization=dict(method='train_rms_v1',scale_mv=.2,fit_split='labeled_train_folds_1_to_7'))
        def epoch(model,loader,device,criterion,optimizer=None,progress=None,postfix=None,metric_name='val',consistency_weight=None,components=None):
            if optimizer is not None:components.update(train_bce=.4,train_js=.01);return .41
            return .3
        def evaluate(model,loader,device,folder,**kwargs):
            self.assertEqual(kwargs['split'],'fold8');folder.mkdir(parents=True);return {'overall':{'macro_auroc':.5}}
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp)/PEAK_FILE).write_text('{}')
            with patch('sys.argv',['train','--model',MODEL_NAMES[1],'--cache-dir',tmp,'--output-dir',tmp]),patch.object(train,'build_dataloaders',return_value=(dict(train=Loader([None]),val=Loader([None])),CLASSES,{})),patch.object(train,'epoch_loss',side_effect=epoch),patch.object(train,'evaluate_model',side_effect=evaluate),patch.object(train,'tqdm'),patch.object(torch.cuda,'is_available',return_value=False):
                train.main(CapacityModel,MODEL_NAMES,'width',WEIGHTS)
            run=json.loads(next(Path(tmp).glob('*_validation/run.json')).read_text());validate_run(run,MODEL_NAMES[1],'width')
        commands=run_study.training_commands('data','cache','out',2,'width');self.assertEqual(len(commands),2)
        self.assertTrue(all(c[-2:]==['--validation-fold','8'] for c in commands))


if __name__=='__main__':unittest.main()
