"""Identity initialization, temporal support, and fixed study dispatch."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from ecg.beat import train, run_study
from ecg.beat.cache import CLASSES, PEAK_FILE
from ecg.beat.consistency import ConsistencyModel
from ecg.beat.preprocessing import collate_records
from ecg.beat.summarize_study import validate_run
from experiments.active.encoder_depth.model import DepthModel, ResidualRefinement, MODEL_NAMES, PARAMETERS, WEIGHTS, RESIDUAL_PREFIX
from tests.test_beat_system import records


class DepthChecks(unittest.TestCase):
    def test_same_initial_function_base_rng_mask_and_gradients(self):
        batch = collate_records(records())
        torch.manual_seed(42)
        base = ConsistencyModel('beat-two-view-js').eval()
        rng = torch.random.get_rng_state()
        for name in MODEL_NAMES:
            torch.manual_seed(42)
            model = DepthModel(name).eval()
            self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
            self.assertEqual(sum(p.numel() for p in model.parameters()), PARAMETERS[name])
            for key, value in model.state_dict().items():
                if not key.startswith(RESIDUAL_PREFIX):
                    torch.testing.assert_close(value, base.state_dict()[key], rtol=0, atol=0)
            y = model(batch)
            torch.testing.assert_close(y, base(batch), rtol=0, atol=0)
            y.sum().backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
            if name != MODEL_NAMES[0]:
                branch = model.local.encoder.features[8][1]
                self.assertGreater(branch.layers[-1].weight.grad.abs().sum().item(), 0)
            corrupted = {**batch, 'beats': batch['beats'].clone()}
            corrupted['beats'][~batch['beat_mask']] = 1e8
            torch.testing.assert_close(model(corrupted), y, rtol=0, atol=0)

    def test_equal_parameters_different_temporal_support(self):
        point = ResidualRefinement(192, 1)
        temporal = ResidualRefinement(64, 3)
        self.assertEqual(sum(p.numel() for p in point.parameters()), sum(p.numel() for p in temporal.parameters()))
        x = torch.zeros(1, 64, 20)
        x[..., 10] = 1
        for model in (point, temporal):
            with torch.no_grad():
                for parameter in model.parameters(): parameter.fill_(.01)
        self.assertEqual(torch.count_nonzero(point(x)[0, 0]).item(), 1)
        self.assertEqual(torch.count_nonzero(temporal(x)[0, 0]).item(), 5)

    def test_training_metadata_precision_and_dispatch(self):
        class Loader(list):
            dataset = SimpleNamespace(normalization=dict(method='train_rms_v1', scale_mv=.2, fit_split='labeled_train_folds_1_to_7'))
        def epoch(model, loader, device, criterion, optimizer=None, progress=None, postfix=None, metric_name='val', consistency_weight=None, components=None):
            if optimizer is not None:
                components.update(train_bce=.4, train_js=.01)
                return .41
            return .3
        def evaluate(model, loader, device, folder, **kwargs):
            self.assertEqual(kwargs['split'], 'fold8')
            folder.mkdir(parents=True)
            return {'overall': {'macro_auroc': .5}}
        old = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
        try:
            with tempfile.TemporaryDirectory() as tmp:
                (Path(tmp)/PEAK_FILE).write_text('{}')
                with patch('sys.argv', ['train', '--model', MODEL_NAMES[2], '--cache-dir', tmp, '--output-dir', tmp]), \
                     patch.object(train, 'build_dataloaders', return_value=(dict(train=Loader([None]), val=Loader([None])), CLASSES, {})), \
                     patch.object(train, 'epoch_loss', side_effect=epoch), patch.object(train, 'evaluate_model', side_effect=evaluate), \
                     patch.object(train, 'tqdm'), patch.object(torch, 'get_num_threads', return_value=4), patch.object(torch.cuda, 'is_available', return_value=False):
                    train.main(DepthModel, MODEL_NAMES, 'depth', WEIGHTS)
                run = json.loads(next(Path(tmp).glob('*_validation/run.json')).read_text())
                validate_run(run, MODEL_NAMES[2], 'depth')
                self.assertFalse(torch.backends.cudnn.allow_tf32)
                bad = copy.deepcopy(run)
                bad['encoder_depth']['precision']['cudnn_allow_tf32'] = True
                with self.assertRaises(ValueError): validate_run(bad, MODEL_NAMES[2], 'depth')
            commands = run_study.training_commands('data', 'cache', 'out', 2, 'depth')
            self.assertEqual(len(commands), 3)
            self.assertTrue(all(c[-2:] == ['--validation-fold', '8'] for c in commands))
            with patch('sys.argv', ['run', '--validation-fold', '9']), self.assertRaises(SystemExit): run_study.main('depth')
        finally:
            torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = old


if __name__ == '__main__': unittest.main()
