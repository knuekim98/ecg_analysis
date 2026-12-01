"""Factorial trajectories, independent selection, initialization and paired interactions."""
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
from torch.optim.swa_utils import AveragedModel

from ecg.beat import train,run_study
from ecg.beat.analysis import paired_deltas
from ecg.beat.cache import CLASSES, PEAK_FILE
from ecg.beat.summarize_study import validate_run,checkpoint_stem
from experiments.active.nonlinear_readout.model import ReadoutModel
from experiments.active.residual_ema.model import CombinedModel, MODEL_NAMES, WEIGHTS, HEAD_BY_NAME, PARAMETERS, group, averaging_settings, INTERACTIONS


class FactorialChecks(unittest.TestCase):
    def test_each_pair_reuses_exact_readout_model_and_rng(self):
        for name in MODEL_NAMES:
            torch.manual_seed(42);reference=ReadoutModel(HEAD_BY_NAME[name]);rng=torch.random.get_rng_state()
            torch.manual_seed(42);model=CombinedModel(name)
            self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))
            self.assertEqual(sum(p.numel() for p in model.parameters()),PARAMETERS[name])
            for key,value in reference.state_dict().items():torch.testing.assert_close(model.state_dict()[key],value,atol=0,rtol=0)
            self.assertEqual(group(name)[0],group(name)[1].replace('-ema','-online'))
            with self.assertRaises(ValueError):averaging_settings(name,9)

    def test_same_trajectory_selects_online_and_ema_independently(self):
        class Loader(list):
            dataset=SimpleNamespace(normalization=dict(method='train_rms_v1',scale_mv=.2,fit_split='labeled_train_folds_1_to_7'))
        for start in MODEL_NAMES[::2]:
            count=[]
            def epoch(model,loader,device,criterion,optimizer=None,progress=None,postfix=None,
                      metric_name='val',consistency_weight=None,components=None,averaged_model=None):
                if optimizer is not None:
                    count.append(1)
                    with torch.no_grad():model.head.bias.add_(.01)
                    averaged_model.update_parameters(model)
                    components.update(train_bce=.4,train_js=.01);return .41
                return .6-.01*len(count) if isinstance(model,AveragedModel) else .3
            def evaluate(model,loader,device,folder,**kwargs):
                self.assertEqual(kwargs['split'],'fold8');folder.mkdir(parents=True);return {'overall':{'macro_auroc':.5}}
            with tempfile.TemporaryDirectory() as tmp:
                (Path(tmp)/PEAK_FILE).write_text('{}')
                with patch('sys.argv',['train','--model',start,'--cache-dir',tmp,'--output-dir',tmp]), \
                     patch.object(train,'build_dataloaders',return_value=(dict(train=Loader([None]),val=Loader([None])),CLASSES,{})), \
                     patch.object(train,'epoch_loss',side_effect=epoch),patch.object(train,'evaluate_model',side_effect=evaluate), \
                     patch.object(train,'tqdm'),patch.object(torch,'get_num_threads',return_value=4),patch.object(torch.cuda,'is_available',return_value=False):
                    train.main(CombinedModel,MODEL_NAMES,'combo',WEIGHTS)
                runs=[]
                for name in group(start):
                    run=json.loads((Path(tmp)/(checkpoint_stem(name,'combo')+'_validation')/'run.json').read_text())
                    validate_run(run,name,'combo');runs.append(run)
                self.assertEqual(runs[0]['best_epoch'],1);self.assertEqual(runs[1]['best_epoch'],6)
                self.assertEqual(runs[0]['online_final_state_sha256'],runs[1]['online_final_state_sha256'])
                self.assertEqual(runs[0]['training_seconds'],runs[1]['training_seconds'])
                self.assertEqual(runs[0]['ema_updates'],6)
                bad=copy.deepcopy(runs[1]);bad['head_readout']['hidden_width']=100
                with self.assertRaises(ValueError):validate_run(bad,group(start)[1],'combo')

    def test_runner_trains_only_three_online_paths_and_checks_six(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/PEAK_FILE).write_text('{}')
            def execute(command,**kwargs):
                if '--model' in command:
                    name=command[command.index('--model')+1]
                    self.assertTrue(name.endswith('-online'))
                    for member in group(name):
                        stem=checkpoint_stem(member,'combo');(root/(stem+'.pt')).touch()
                        dest=root/(stem+'_validation');dest.mkdir()
                        (dest/'run.json').write_text(json.dumps(dict(num_workers=0,torch_version=str(torch.__version__),device='cpu')))
            with patch('sys.argv',['run','--cache-dir',tmp,'--output-dir',tmp,'--seed','42']), \
                 patch.object(run_study.subprocess,'check_output',return_value='a'*40), \
                 patch.object(run_study.subprocess,'run',side_effect=execute) as call, \
                 patch.object(run_study,'validate_run'),patch.object(torch.cuda,'is_available',return_value=False):
                run_study.main('combo')
            commands=[c.args[0] for c in call.call_args_list]
            self.assertEqual(sum('--model' in c for c in commands),3)
            self.assertEqual(sum('--checkpoint' in c for c in commands),6)
            self.assertEqual(len(commands),10)
            self.assertEqual(commands[-1][-2:],['--seed','42'])

    def test_followup_seed_is_used_by_all_training_commands(self):
        for seed in (43,44):
            commands=run_study.training_commands('d','c','o',2,'combo',seed=seed)
            self.assertEqual(len(commands),6)
            self.assertTrue(all(c[c.index('--seed')+1]==str(seed) for c in commands))

    def test_interaction_uses_joint_patient_samples(self):
        rng=np.random.default_rng(4);y=rng.integers(0,2,size=(60,5));p=rng.uniform(.01,.99,size=(60,5))
        predictions={key:p.copy() for key in ('control','ema','affine','affine_ema','gelu','gelu_ema')}
        result=paired_deltas(y,predictions,np.repeat(np.arange(30),2),repetitions=12,
            contrasts=[('ema','control'),('control','control')],interactions=INTERACTIONS)
        self.assertEqual(len(result),28)
        self.assertTrue((result[['delta','ci95_low','ci95_high']].to_numpy()==0).all())
        self.assertTrue((result.replicates==12).all())


if __name__=='__main__':unittest.main()
