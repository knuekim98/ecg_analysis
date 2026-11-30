"""EMA arithmetic, untouched online trajectory, selection/export and runner wiring."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.optim.swa_utils import AveragedModel
from torch.utils.data import DataLoader
from ecg.beat import train, run_study
from ecg.beat.cache import PEAK_FILE
from ecg.beat.preprocessing import collate_records
from ecg.beat.summarize_study import validate_run, checkpoint_stem
from experiments.active.weight_averaging.model import AverageModel, MODEL_NAMES, WEIGHTS, make_average, averaging_settings
from tests.test_beat_system import records


class AverageChecks(unittest.TestCase):
    def test_parameter_buffer_formula_integer_copy_and_no_alias(self):
        model=torch.nn.BatchNorm1d(2)
        rng=torch.random.get_rng_state()
        average=make_average(model)
        self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))
        self.assertTrue(all(not p.requires_grad for p in average.parameters()))
        with torch.no_grad():
            model.weight.fill_(2);model.running_mean.fill_(3);model.num_batches_tracked.fill_(2)
        average.update_parameters(model)
        first=copy.deepcopy(average.module.state_dict())
        for k,v in model.state_dict().items():torch.testing.assert_close(first[k],v)
        with torch.no_grad():
            model.weight.fill_(4);model.running_mean.fill_(7);model.num_batches_tracked.fill_(4)
        torch.testing.assert_close(average.module.weight,torch.full((2,),2.))
        average.update_parameters(model)
        torch.testing.assert_close(average.module.weight,torch.full((2,),2.02))
        torch.testing.assert_close(average.module.running_mean,torch.full((2,),3.04))
        self.assertEqual(int(average.module.num_batches_tracked),4)
        self.assertEqual(int(average.n_averaged),2)

    def test_shadow_updates_and_extra_validation_preserve_online_rng_weights_and_bn(self):
        batch=collate_records(records());batch['beats2']=batch['beats']*.9
        outcomes=[]
        for use_average in (False,True):
            torch.manual_seed(42)
            model=AverageModel(MODEL_NAMES[0]);average=make_average(model) if use_average else None
            optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4)
            criterion=torch.nn.BCEWithLogitsLoss()
            for _ in range(2):
                train.epoch_loss(model,[batch],torch.device('cpu'),criterion,optimizer,
                                 consistency_weight=1.,averaged_model=average)
                if average is not None:
                    before=copy.deepcopy(average.module.state_dict())
                    with torch.random.fork_rng(devices=[]):
                        loader=DataLoader(records(),batch_size=10,collate_fn=collate_records)
                        train.epoch_loss(average,loader,torch.device('cpu'),criterion)
                    for k,v in before.items():torch.testing.assert_close(v,average.module.state_dict()[k])
            outcomes.append((copy.deepcopy(model.state_dict()),torch.random.get_rng_state()))
            if use_average:self.assertEqual(int(average.n_averaged),2)
            self.assertEqual(int(model.local.encoder.features[1].num_batches_tracked),4)
        for k,v in outcomes[0][0].items():torch.testing.assert_close(v,outcomes[1][0][k],rtol=0,atol=0)
        self.assertTrue(torch.equal(outcomes[0][1],outcomes[1][1]))

    def test_shared_training_exports_independently_selected_states_and_protocol(self):
        class Loader(list):
            dataset=SimpleNamespace(normalization=dict(method='train_rms_v1',scale_mv=.2,
                fit_split='labeled_train_folds_1_to_7'))
        epochs=[];online_states=[];ema_states=[]
        def epoch(model,loader,device,criterion,optimizer=None,progress=None,postfix=None,
                  metric_name='val',consistency_weight=None,components=None,averaged_model=None,**kwargs):
            if optimizer is not None:
                epochs.append(1)
                with torch.no_grad():next(model.parameters()).fill_(len(epochs))
                averaged_model.update_parameters(model)
                online_states.append(copy.deepcopy(model.state_dict()))
                ema_states.append(copy.deepcopy(averaged_model.module.state_dict()))
                components.update(train_bce=.4,train_js=.01)
                return .41
            if isinstance(model,AveragedModel):return .2 if len(epochs)==3 else .4
            return .3 if len(epochs)==2 else .5
        def evaluate(model,loader,device,folder,**kwargs):
            self.assertEqual(kwargs['split'],'fold8');folder.mkdir(parents=True)
            return {'overall':{'macro_auroc':.5}}
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);(p/PEAK_FILE).write_text('{}')
            with patch('sys.argv',['train','--cache-dir',tmp,'--output-dir',tmp]), \
                 patch.object(train,'build_dataloaders',return_value=(dict(train=Loader([None]),val=Loader([None])),['CD'],{})) as load, \
                 patch.object(train,'epoch_loss',side_effect=epoch),patch.object(train,'evaluate_model',side_effect=evaluate), \
                 patch.object(train,'tqdm'),patch.object(torch,'get_num_threads',return_value=4):
                train.main(AverageModel,MODEL_NAMES,'ema',WEIGHTS)
            self.assertEqual(load.call_args.kwargs['validation_fold'],8)
            self.assertEqual(len(epochs),7)
            runs=[]
            for name,selected,best in zip(MODEL_NAMES,(online_states[1],ema_states[2]),(2,3)):
                stem=checkpoint_stem(name,'ema')
                state=torch.load(p/(stem+'.pt'))
                run=json.loads((p/(stem+'_validation')/'run.json').read_text())
                validate_run(run,name,'ema');runs.append(run)
                self.assertEqual(run['best_epoch'],best)
                self.assertEqual(run['ema_updates'],7)
                for k,v in selected.items():torch.testing.assert_close(v,state['model'][k])
            for key in ('initial_state_sha256','online_final_state_sha256','training_seconds'):
                self.assertEqual(runs[0][key],runs[1][key])
            for key,value in (('decay',.9),('floating_buffers','copy_latest'),('validation_fold',9)):
                bad=copy.deepcopy(runs[1]);bad['averaging'][key]=value
                with self.assertRaises(ValueError):validate_run(bad,MODEL_NAMES[1],'ema')
            bad=copy.deepcopy(runs[1]);bad['ema_updates']+=1
            with self.assertRaises(ValueError):validate_run(bad,MODEL_NAMES[1],'ema')

    def test_runner_trains_once_then_checks_both_and_rejects_partial_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);(p/PEAK_FILE).write_text('{}')
            def launch(command,**kwargs):
                if command[2].endswith('train.py'):
                    for name in MODEL_NAMES:
                        stem=checkpoint_stem(name,'ema');(p/(stem+'.pt')).touch()
                        report=p/(stem+'_validation');report.mkdir()
                        (report/'run.json').write_text(json.dumps(dict(num_workers=0,torch_version=str(torch.__version__),device='cpu',averaging=averaging_settings(name,8))))
            with patch('sys.argv',['run','--cache-dir',tmp,'--output-dir',tmp]), \
                 patch.object(run_study.subprocess,'check_output',return_value='test'), \
                 patch.object(run_study.subprocess,'run',side_effect=launch) as run, \
                 patch.object(run_study,'validate_run'),patch.object(torch.cuda,'is_available',return_value=False):
                run_study.main('ema')
                commands=[call.args[0] for call in run.call_args_list]
                self.assertEqual(sum(c[2].endswith('train.py') for c in commands),1)
                self.assertEqual(sum(c[2].endswith('check.py') for c in commands),2)
                (p/(checkpoint_stem(MODEL_NAMES[1],'ema')+'.pt')).unlink()
                with self.assertRaisesRegex(ValueError,'Incomplete paired'):run_study.main('ema')


if __name__=='__main__':unittest.main()
