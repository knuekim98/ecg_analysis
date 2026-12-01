import copy
from pathlib import Path
import tempfile
import unittest
import torch
from ecg.beat.run_study import training_commands
from ecg.beat.repeat_fresh import bridge,BRIDGE_FIELDS,SEEDS,study_spec


class NoiseRepetitionChecks(unittest.TestCase):
    def test_bridge_checks_tensors_history_and_prediction_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);a=root/'old';b=root/'new';a.mkdir();b.mkdir()
            state={k:0 for k in BRIDGE_FIELDS};state.update(model_name='control',history=[dict(epoch=1,val_loss=.4)],model={'weight':torch.ones(2)})
            for part in (a,b):
                torch.save(state,part/'model.pt');(part/'model_validation').mkdir();(part/'model_validation/validation_predictions.csv').write_text('same')
            self.assertTrue(bridge(a/'model.pt',b/'model.pt')['state_equal'])
            changed=copy.deepcopy(state);changed['model']['weight'][0]=2;torch.save(changed,b/'model.pt')
            with self.assertRaises(ValueError):bridge(a/'model.pt',b/'model.pt')
            changed=copy.deepcopy(state);changed['history'][0]['val_loss']=.5;torch.save(changed,b/'model.pt')
            with self.assertRaises(ValueError):bridge(a/'model.pt',b/'model.pt')
            torch.save(state,b/'model.pt');(b/'model_validation/validation_predictions.csv').write_text('changed')
            with self.assertRaises(ValueError):bridge(a/'model.pt',b/'model.pt')

    def test_each_seed_dispatch_keeps_fixed_cohort_and_settings(self):
        for study in ('noise','pool'):
            for seed in SEEDS:
                commands=training_commands('data','cache','out',2,study,8,seed)
                self.assertEqual(len(commands),2)
                for cmd in commands:
                    self.assertEqual(cmd[cmd.index('--seed')+1],str(seed));self.assertEqual(cmd[-2:],['--validation-fold','8'])
                    self.assertEqual(cmd[cmd.index('--lr')+1],'0.0003')

    def test_pool_bridge_rejects_changed_pooling_recipe(self):
        self.assertEqual(study_spec('pool')[2],'pooling')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);a=root/'old';b=root/'new';a.mkdir();b.mkdir()
            state={k:0 for k in BRIDGE_FIELDS if k!='signal_noise'}
            state.update(pooling={'mean_fraction':.5},model={'weight':torch.ones(2)})
            for part in (a,b):
                torch.save(state,part/'model.pt');(part/'model_validation').mkdir();(part/'model_validation/validation_predictions.csv').write_text('same')
            self.assertTrue(bridge(a/'model.pt',b/'model.pt','pool')['state_equal'])
            state['pooling']['mean_fraction']=.2;torch.save(state,b/'model.pt')
            with self.assertRaises(ValueError):bridge(a/'model.pt',b/'model.pt','pool')


if __name__=='__main__':unittest.main()
