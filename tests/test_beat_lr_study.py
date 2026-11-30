"""Schedule/analysis checks; training-loop tests mock every batch and optimizer."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch, MagicMock

import numpy as np
import torch

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ecg.beat.cache import CLASSES, PEAK_FILE
from experiments.archive.lr_schedule.study import epoch_lr, checkpoint_stem
from ecg.beat.analysis import binary_scores, overlap_counts, paired_deltas
from ecg.beat import train
from experiments.archive.lr_schedule import study as lr_study


class StudyChecks(unittest.TestCase):
    def test_schedule_prefix_monotonicity_and_endpoints(self):
        a = [epoch_lr("constant", e, 40, 3e-4) for e in range(1,41)]
        b = [epoch_lr("cosine", e, 40, 3e-4) for e in range(1,41)]
        self.assertEqual(a[:10], b[:10])
        self.assertTrue(np.all(np.diff(b[9:]) < 0))
        self.assertAlmostEqual(b[-1], 3e-6)
        self.assertEqual(a, [3e-4]*40)
        for args in [("cosine", 1, 10, 3e-4), ("other",1,40,3e-4), ("cosine",0,40,3e-4)]:
            with self.assertRaises(ValueError):
                epoch_lr(*args)

    def test_error_counts_and_empty_or_one_class_slices(self):
        y = np.array([1,0,1,0])
        self.assertEqual(overlap_counts(y, np.array([.9,.2,.1,.8]), np.array([.8,.9,.7,.6])),
                         dict(both_correct=1, mean_only_correct=1, attention_only_correct=1, both_wrong=1))
        self.assertTrue(np.isnan(binary_scores(np.ones(3), np.ones(3)*.9)["auroc"]))
        self.assertTrue(np.isnan(binary_scores(np.array([]), np.array([]))["bce"]))

    def test_paired_identical_predictions_have_zero_delta(self):
        y = np.tile(np.eye(5, dtype=int), (6,1))
        p = .2 + .5*y
        result = paired_deltas(y, {"a": p, "b": p.copy()}, np.repeat(np.arange(15), 2),
                               repetitions=10, contrasts=[("a","b")])
        self.assertTrue(np.all(result[["delta","ci95_low","ci95_high"]].to_numpy() == 0))

    def test_export_validation_rejects_wrong_labels_and_duplicate_ids(self):
        import pandas as pd
        from ecg.beat.analysis import load_exports
        from ecg.beat.evaluate import score_predictions
        y = np.tile(np.eye(5), (2,1))
        frame = pd.DataFrame({'strat_fold':[9]*10}, index=np.arange(10))
        p = .1+.8*y
        pred = pd.DataFrame({'ecg_id':frame.index,'source':'consensus','n_beats':10})
        for k,c in enumerate(CLASSES):
            pred['true_'+c], pred['p_'+c] = y[:,k], p[:,k]
        run = dict(model_name='example', seed=42, classes=CLASSES, normalization={},
                   qrs_manifest={}, qrs_cache_sha256='x', augmentation={}, validation=score_predictions(y,p))
        stem='a_example_qrs-v1_seed42'
        with tempfile.TemporaryDirectory() as temp, \
             patch('ecg.beat.analysis.read_metadata',return_value=(frame,frame,y)):
            folder=Path(temp)/(stem+'_validation')
            folder.mkdir()
            (folder/'run.json').write_text(json.dumps(run))
            csv=folder/'validation_predictions.csv'
            pred.to_csv(csv,index=False)
            load_exports(temp,temp,{'a':stem})
            changed=pred.copy()
            changed.loc[0,'true_CD']=0
            changed.to_csv(csv,index=False)
            with self.assertRaisesRegex(ValueError,'Label mismatch'):
                load_exports(temp,temp,{'a':stem})
            changed=pred.copy()
            changed.loc[0,'ecg_id']=1
            changed.to_csv(csv,index=False)
            with self.assertRaisesRegex(ValueError,'complete labeled fold 9'):
                load_exports(temp,temp,{'a':stem})

    def test_fixed_budget_selection_naming_and_legacy_early_stop_without_training(self):
        class Loader(list):
            dataset = SimpleNamespace(normalization={"method":"train_rms_v1", "scale_mv": .2})
        loader = Loader([None])
        for policy in (None, "constant", "cosine"):
            with self.subTest(policy=policy), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                (root / PEAK_FILE).write_text("{}")
                args = ["train", "--model", "beat-class-attention-jitter", "--cache-dir", temp,
                        "--output-dir", temp]
                if policy:
                    args += ["--lr-study", policy]
                optimizer = MagicMock(param_groups=[{"lr":3e-4}])
                optimizer.step.side_effect = AssertionError("No optimizer steps permitted")
                def evaluation(model, loader, device, output, **kwargs):
                    Path(output).mkdir(parents=True, exist_ok=True)
                    return {"overall": {"macro_auroc": .5}}
                with patch("sys.argv", args), patch.object(train, "build_dataloaders", return_value=(
                        {"train":loader,"val":loader}, CLASSES, {})), \
                     patch.object(train, "epoch_loss", return_value=.4) as batch, \
                     patch.object(train, "evaluate_model", side_effect=evaluation), \
                     patch.object(train, "tqdm") as bar, patch.object(torch.optim, "AdamW", return_value=optimizer):
                    train.main()
                stem = (checkpoint_stem("beat-class-attention-jitter", policy,42) if policy else
                        "a_beat-class-attention-jitter_qrs-v1_seed42")
                run = json.loads((root / (stem+"_validation") / "run.json").read_text())
                expected = 40 if policy else 6
                self.assertEqual(batch.call_count, expected*2)
                self.assertEqual(len(run["history"]), expected)
                self.assertEqual(run["best_epoch"], 1)
                self.assertEqual(run["patience"], None if policy else 5)
                self.assertEqual(run["max_epochs"], 40 if policy else 20)
                progress=bar.return_value.__enter__.return_value
                self.assertEqual(progress.reset.call_count,expected)
                self.assertEqual(progress.write.call_count,expected)
                self.assertIn('train_loss=0.4000 val_loss=0.4000',progress.write.call_args.args[0])
                self.assertEqual(bar.call_args.kwargs['total'],2)
                optimizer.step.assert_not_called()
                if policy:
                    self.assertAlmostEqual(run["history"][-1]["lr"], epoch_lr(policy,40,40,3e-4))

    def test_summary_checks_controls_and_writes_reports(self):
        import pandas as pd
        y = np.tile(np.eye(5), (6,1))
        frame = pd.DataFrame({"true_"+c:y[:,k] for k,c in enumerate(CLASSES)})
        for k,c in enumerate(CLASSES):
            frame["p_"+c] = .2+.6*y[:,k]
        meta = pd.DataFrame({"patient_id": np.repeat(np.arange(15),2)})
        frames, runs = {}, {}
        for model in lr_study.MODELS:
            for policy in lr_study.POLICIES:
                key = f"{model}/{policy}"
                frames[key] = frame
                runs[key] = dict(model_name=model, lr_study={"policy":policy}, patience=None,
                    batch_size=128, num_workers=2, lr=3e-4, weight_decay=.01, max_epochs=40,
                    torch_version="test", seed=42, best_epoch=1, parameters=1, initial_state_sha256=model,
                    training_seconds=0, validation={"macro_auroc":1.0},
                    history=[dict(epoch=e, train_loss=.4, val_loss=.5,
                                  lr=epoch_lr(policy,e,40,3e-4)) for e in range(1,41)])
        def quick_bootstrap(*args, **kwargs):
            return paired_deltas(*args, repetitions=10, **kwargs)
        with tempfile.TemporaryDirectory() as temp, \
             patch('ecg.beat.analysis.load_exports', return_value=(meta,None,None,frames,runs)), \
             patch('ecg.beat.analysis.paired_deltas', side_effect=quick_bootstrap):
            lr_study.summarize(temp,temp)
            self.assertEqual(len(pd.read_csv(Path(temp)/'comparison.csv')),4)
            self.assertTrue((Path(temp)/'learning_curves.png').exists())
            runs[f'{lr_study.MODELS[0]}/cosine']['history'][0]['train_loss'] += .01
            with self.assertRaisesRegex(ValueError,'Checkpoint selection|first-10'):
                lr_study.summarize(temp,temp)

    def test_notebook_compiles_and_dispatches_four_commands_without_execution(self):
        notebook=json.loads((Path(__file__).resolve().parents[1]/'experiments/archive/lr_schedule/colab.ipynb').read_text(encoding='utf-8'))
        for cell in notebook['cells']:
            if cell['cell_type']=='code':
                source=''.join(cell['source'])
                compile('\n'.join(line for line in source.splitlines() if not line.startswith('%')), '<cell>', 'exec')
                self.assertEqual(cell['outputs'],[])
        commands=[]
        fake_torch=SimpleNamespace(__version__='test',version=SimpleNamespace(cuda='test'),
                                   cuda=SimpleNamespace(get_device_name=lambda i:'fake GPU'))
        with tempfile.TemporaryDirectory() as temp:
            scope=dict(torch=fake_torch, OUTPUT_DIR=temp, DRIVE_DATA='data',CACHE_DIR='cache',LOCAL_CACHE_DIR='local',
                       subprocess=SimpleNamespace(check_output=lambda *a,**kw:'testcommit',
                                                  run=lambda cmd,**kw:commands.append(cmd)))
            exec(''.join(notebook['cells'][3]['source']), scope)
        self.assertEqual(len(commands),4)
        self.assertEqual({cmd[cmd.index('--lr-study')+1] for cmd in commands},set(lr_study.POLICIES))
        self.assertTrue(all(cmd[cmd.index('--epochs')+1]=='40' for cmd in commands))


if __name__ == "__main__":
    unittest.main()
