"""Small synthetic checks; no PTB-XL cache generation or model training."""
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ecg.baseline.cache_utils import LEADS, cache_manifest, cache_name, load_signal_cache, prepare_signal_cache
from ecg.baseline.normalization import normalize_signal


def waveform():
    time = np.arange(1000, dtype=np.float32) / 100
    i, ii = np.sin(time), 2 * np.cos(time)
    return np.stack([i, ii, ii - i, -(i + ii) / 2, i - ii / 2, ii - i / 2,
                     i, ii, i, ii, i, ii])


class PreprocessingChecks(unittest.TestCase):
    def test_scaling_preserves_voltage_ratios_and_limb_equations(self):
        x = waveform()
        config = {"method": "train_rms_v1", "scale_mv": 0.4}
        a = normalize_signal(x, config)
        np.testing.assert_allclose(normalize_signal(3 * x, config), 3 * a, atol=2e-6)
        np.testing.assert_allclose(a[2], a[1] - a[0], atol=1e-6)
        np.testing.assert_allclose(a[3], -(a[0] + a[1]) / 2, atol=1e-6)

    def test_builder_preserves_physical_values_and_rejects_bad_units(self):
        frame = pd.DataFrame({"filename_lr": ["record"]}, index=pd.Index([11], name="ecg_id"))
        x = waveform().T
        fields = {"sig_name": LEADS, "units": ["mV"] * 12, "fs": 100}
        fake_wfdb = types.SimpleNamespace(rdsamp=lambda _: (x, fields))
        with tempfile.TemporaryDirectory() as folder, patch.dict(sys.modules, {"wfdb": fake_wfdb}):
            path = prepare_signal_cache(frame, Path(folder), 100, Path(folder))
            np.testing.assert_array_equal(np.load(path)[0], x.T)
            self.assertEqual(json.loads(path.with_suffix(".json").read_text())["units"], "mV")
        with tempfile.TemporaryDirectory() as folder, patch.dict(sys.modules, {"wfdb": fake_wfdb}):
            fields["units"] = ["uV"] * 12
            with self.assertRaisesRegex(ValueError, "Unexpected"):
                prepare_signal_cache(frame, Path(folder), 100, Path(folder))
            self.assertFalse((Path(folder) / cache_name(100)).exists())

    def test_loader_rejects_record_order_mismatch_and_old_cache(self):
        frame = pd.DataFrame({"filename_lr": ["a", "b"]}, index=[11, 13])
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            np.save(directory / "ptbxl_100hz_f32.npy", np.zeros((2, 12, 1000), dtype=np.float32))
            with self.assertRaisesRegex(ValueError, "Missing/incompatible"):
                load_signal_cache(frame, 100, directory)
            path = directory / cache_name(100)
            np.save(path, np.stack([waveform(), waveform() * 2]))
            path.with_suffix(".json").write_text(json.dumps(cache_manifest(frame, 100)))
            copied = load_signal_cache(frame, 100, directory, directory / "local")
            np.testing.assert_array_equal(copied[1], waveform() * 2)
            del copied
            with self.assertRaisesRegex(ValueError, "Missing/incompatible"):
                load_signal_cache(frame.iloc[::-1], 100, directory)

    def test_train_only_fit_and_checkpoint_scaler_reuse(self):
        from ecg.baseline.preprocessing import build_dataloaders

        frame = pd.DataFrame({"strat_fold": [1, 9, 10, 8], "scp_codes": ["{'NORM': 100}"] * 4,
                              "filename_lr": ["a", "b", "c", "d"]},
                             index=pd.Index([11, 13, 17, 19], name="ecg_id"))
        raw = np.stack([waveform() * v for v in [1, 50, 1000, 3]])
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            frame.to_csv(directory / "ptbxl_database.csv")
            pd.DataFrame({"diagnostic": [1], "diagnostic_class": ["NORM"]},
                         index=["NORM"]).to_csv(directory / "scp_statements.csv")
            path = directory / cache_name(100)
            np.save(path, raw)
            path.with_suffix(".json").write_text(json.dumps(cache_manifest(frame, 100)))
            loaders, _ = build_dataloaders(directory, cache_dir=directory)
            config = loaders["train"].dataset.normalization
            expected = np.sqrt(np.mean(raw[[0, 3]].astype(np.float64) ** 2))
            self.assertAlmostEqual(config["scale_mv"], expected)
            self.assertEqual(len(loaders["val"].dataset), 1)
            np.testing.assert_allclose(loaders["val"].dataset[0][0].numpy(), raw[1] / expected)
            with patch("ecg.baseline.preprocessing.fit_train_rms", side_effect=AssertionError("Refitted saved scale")):
                fixed, _ = build_dataloaders(directory, cache_dir=directory, normalization=config)
            self.assertEqual(fixed["val"].dataset.normalization, config)
            del loaders, fixed  # Release Windows memory maps before the temporary folder is removed.


if __name__ == "__main__":
    unittest.main()
