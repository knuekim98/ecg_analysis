"""Fold separation, simultaneous EMA isolation and independently selected exports."""
import copy
import json
from pathlib import Path
import tempfile
import subprocess
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import numpy as np
import pandas as pd
from torch.optim.swa_utils import AveragedModel
from torch.utils.data import DataLoader
from ecg.beat import train,run_study
from ecg.beat.cache import PEAK_FILE, CLASSES
from ecg.beat.preprocessing import collate_records
from ecg.beat.summarize_study import validate_run,checkpoint_stem
from experiments.active.weight_averaging import followup
from experiments.active.weight_averaging.model import AverageModel,MODEL_NAMES,DECAY_MODEL_NAMES,DECAYS,WEIGHTS,make_average,averaging_settings
from tests.test_beat_system import records
from tools import start_vast


class EmaFollowupChecks(unittest.TestCase):
    def test_vast_followup_dispatch_and_mixed_fold_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'tools').mkdir();(root/'tools/run_vast.sh').write_text('#!/bin/bash\n')
            output='ECG_RUN_DIR=/workspace/ecg_checkpoints/active/weight_averaging/20261201T000000Z\n'
            args=['start','--port','2222','--study','ema-followup','--remote-data-dir','/workspace/ecg_data/existing']
            with patch.object(start_vast,'ROOT',root),patch('sys.argv',args), \
                 patch.object(start_vast.subprocess,'check_output',return_value='a'*40), \
                 patch.object(start_vast.subprocess,'run',return_value=subprocess.CompletedProcess([],0,output,'')) as launch:
                start_vast.main()
            self.assertTrue(launch.call_args.args[0][-1].endswith(' ema-followup /workspace/ecg_data/existing 8'))
            self.assertIsNone(json.loads((root/'outputs/_transfer/vast_last_run.json').read_text())['validation_fold'])

    def test_three_shadows_preserve_online_rng_and_reference_ema(self):
        batch=collate_records(records());batch['beats2']=batch['beats']*.9
        outcomes=[]
        for decays in ((.99,),(.99,.9,.999)):
            torch.manual_seed(42)
            model=AverageModel(MODEL_NAMES[0]);shadows=tuple(make_average(model,d) for d in decays)
            optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4);criterion=torch.nn.BCEWithLogitsLoss()
            for _ in range(2):
                train.epoch_loss(model,[batch],torch.device('cpu'),criterion,optimizer,
                                 consistency_weight=1.,averaged_model=shadows)
                for shadow in shadows:
                    with torch.random.fork_rng(devices=[]):
                        train.epoch_loss(shadow,DataLoader(records(),batch_size=10,collate_fn=collate_records),torch.device('cpu'),criterion)
            outcomes.append((copy.deepcopy(model.state_dict()),copy.deepcopy(shadows[0].state_dict()),torch.random.get_rng_state()))
            self.assertTrue(all(int(s.n_averaged)==2 for s in shadows))
        for j in (0,1):
            for k,v in outcomes[0][j].items():torch.testing.assert_close(v,outcomes[1][j][k],rtol=0,atol=0)
        self.assertTrue(torch.equal(outcomes[0][2],outcomes[1][2]))

    def test_fold9_and_three_decay_exports_own_best_under_online_budget(self):
        for fold,decay_study in ((9,False),(8,True)):
            with self.subTest(fold=fold),tempfile.TemporaryDirectory() as tmp:
                p=Path(tmp);(p/PEAK_FILE).write_text('{}')
                class Loader(list):
                    dataset=SimpleNamespace(normalization=dict(method='train_rms_v1',scale_mv=.2,fit_split=f'labeled_train_folds_1_to_{fold-1}'))
                epoch_number=[0];selected={};best={.99:3,.9:1,.999:4}
                def epoch(model,loader,device,criterion,optimizer=None,components=None,averaged_model=None,**kwargs):
                    if optimizer is not None:
                        epoch_number[0]+=1
                        with torch.no_grad():next(model.parameters()).fill_(epoch_number[0])
                        for s in averaged_model if isinstance(averaged_model,tuple) else (averaged_model,):
                            s.update_parameters(model)
                        components.update(train_bce=.4,train_js=.01)
                        return .41
                    if isinstance(model,AveragedModel):
                        decay=model.avg_fn.keywords['decay']
                        if epoch_number[0]==best[decay]:selected[decay]=copy.deepcopy(model.module.state_dict());return .2
                        return .4
                    return .3 if epoch_number[0]==2 else .5
                def evaluate(model,loader,device,folder,**kwargs):
                    self.assertEqual(kwargs['split'],f'fold{fold}');folder.mkdir(parents=True)
                    return {'overall':{'macro_auroc':.5}}
                args=['train','--cache-dir',tmp,'--output-dir',tmp,'--validation-fold',str(fold)]+(['--decay-study'] if decay_study else [])
                # Positional progress arguments are irrelevant to this controlled selection test.
                def loss(model,loader,device,criterion,optimizer=None,*a,**kw):
                    if optimizer is not None:kw['components']=a[4]
                    return epoch(model,loader,device,criterion,optimizer,**kw)
                with patch('sys.argv',args),patch.object(train,'build_dataloaders',return_value=(dict(train=Loader([None]),val=Loader([None])),['CD'],{})) as load, \
                     patch.object(train,'epoch_loss',side_effect=loss),patch.object(train,'evaluate_model',side_effect=evaluate), \
                     patch.object(train,'tqdm'),patch.object(torch,'get_num_threads',return_value=4),patch.object(torch.cuda,'is_available',return_value=False):
                    train.main(AverageModel,MODEL_NAMES,'ema',WEIGHTS)
                self.assertEqual(load.call_args.kwargs['validation_fold'],fold)
                self.assertEqual(epoch_number[0],7)
                names=DECAY_MODEL_NAMES if decay_study else MODEL_NAMES
                for name in names:
                    stem=checkpoint_stem(name,'ema');state=torch.load(p/(stem+'.pt'))
                    run=json.loads((p/(stem+'_validation')/'run.json').read_text());validate_run(run,name,'ema')
                    self.assertEqual(run['ema_updates'],7)
                    if name in DECAYS:
                        self.assertEqual(run['best_epoch'],best[DECAYS[name]])
                        for k,v in selected[DECAYS[name]].items():torch.testing.assert_close(v,state['model'][k])
                with self.assertRaises(ValueError):averaging_settings(DECAY_MODEL_NAMES[2],9,True)

    def test_followup_dispatch_keeps_confirmation_separate_from_decay_grid(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch('sys.argv',['followup','--output-dir',tmp]),patch.object(followup.subprocess,'run') as run,patch.object(followup,'analyze'):
                followup.main()
            commands=[c.args[0] for c in run.call_args_list]
            self.assertEqual(len(commands),4)
            self.assertEqual([c[c.index('--validation-fold')+1] for c in commands],['9','8','8','8'])
            self.assertEqual([c[c.index('--seed')+1] for c in commands],['42','42','43','44'])
            self.assertNotIn('--decay-study',commands[0])
            self.assertTrue(all('--decay-study' in c for c in commands[1:]))
            self.assertFalse(json.loads((Path(tmp)/'followup.json').read_text())['fold10_used'])

    def test_followup_analysis_shared_cost_and_reference_comparisons(self):
        rng=np.random.default_rng(8);y=np.tile(np.eye(5),(4,1));ids=pd.Index(range(20),name='ecg_id')
        metadata=pd.DataFrame({'patient_id':np.repeat(range(10),2)},index=ids)
        inputs={}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for fold,seed,part in [(9,42,root/'confirmation')]+[(8,s,root/'decay'/f'seed{s}') for s in (42,43,44)]:
                part.mkdir(parents=True);frames={};runs={};rows=[]
                arms=followup.ARMS if fold==8 else dict(zip(('control','ema'),MODEL_NAMES))
                for key,name in arms.items():
                    p=.3*rng.uniform(0,1,y.shape)+.6*y
                    frame=pd.DataFrame({'true_'+c:y[:,k] for k,c in enumerate(CLASSES)},index=ids)
                    for k,c in enumerate(CLASSES):frame['p_'+c]=p[:,k]
                    frame['n_beats']=2;frames[key]=frame
                    runs[key]=dict(normalization={},qrs_cache_sha256='cache',qrs_manifest={},num_workers=2,cpu_threads=4,device='cpu',torch_version='test',
                        initial_state_sha256=str(seed),online_final_state_sha256=str(seed),training_seconds=seed,ema_updates=2,steps_per_epoch=2,best_epoch=1,
                        history=[dict(epoch=1,train_loss=.5,train_bce=.4,train_js=.1,online_val_loss=.4,ema_val_loss=.3,decay_val_losses={})],
                        averaging=averaging_settings(name,fold,fold==8))
                    alignment=part/(checkpoint_stem(name,'ema',seed)+'_alignment');alignment.mkdir()
                    for offset in followup.OFFSETS:frame.to_csv(alignment/f'offset_{offset:+d}ms.csv')
                    rows.append(dict(model=key,training_seconds=seed,macro_auroc=.9,macro_ap=.8,validation_bce=.3,worst_offset_auroc=.88,fmax=.7,best_epoch=1,epochs_run=1))
                pd.DataFrame(rows).to_csv(part/'comparison.csv',index=False)
                pd.DataFrame([dict(model='ema',**{'class':'CD'},auroc=.9)]).to_csv(part/'per_class.csv',index=False)
                pd.DataFrame([dict(metric=m,delta=.01,ci95_low=.001,ci95_high=.02) for m in ['macro_auroc','macro_ap']+[c+'_auroc' for c in CLASSES]]).to_csv(part/'paired_deltas.csv',index=False)
                inputs[str(part)]=(metadata,None,None,frames,runs)
            bootstrap=followup.seed_patient_bootstrap;robust=followup.robustness_bootstrap
            with patch.object(followup,'load_exports',side_effect=lambda p,*a,**kw:inputs[str(p)]),patch.object(followup,'validate_run'), \
                 patch.object(followup,'seed_patient_bootstrap',side_effect=lambda *a:bootstrap(*a,repetitions=4)), \
                 patch.object(followup,'robustness_bootstrap',side_effect=lambda *a:robust(*a,repetitions=4)):
                followup.analyze(root,root)
                decision=json.loads((root/'followup_decision.json').read_text())
                self.assertEqual(decision['shared_training_seconds'],42+42+43+44)
                self.assertEqual(decision['selected_decay'],.99)
                self.assertFalse(decision['decay_selection_on_fold9'])
                self.assertEqual(len(pd.read_csv(root/'decay_per_seed.csv')),12)
                self.assertEqual(set(pd.read_csv(root/'decay_bootstrap.csv').contrast),{'ema09 minus ema','ema0999 minus ema'})
                broken=root/'decay/seed42'/(checkpoint_stem(MODEL_NAMES[0],'ema')+'_alignment')/'offset_+20ms.csv'
                f=pd.read_csv(broken);f['n_beats']=3;f.to_csv(broken,index=False)
                with self.assertRaisesRegex(ValueError,'token mismatch'):followup.analyze(root,root)


if __name__=='__main__':unittest.main()
