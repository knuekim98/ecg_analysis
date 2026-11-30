# PTB-XL baselines

For the next local/global beat-context experiments, see [Approach A](../beat_models/README.md). Its models, runner and QRS cache are separate from the archived baselines.

Install dependencies:

```bash
pip install torch wfdb pandas numpy scikit-learn tqdm matplotlib
```

Prepare the new physical-unit cache **locally** before training:

```bash
python ecg/baseline/prepare_cache.py --output-dir data/cache
```

This writes `ptbxl_100hz_raw_mv_v1.npy` (float32, mV) and its `.json` manifest. The manifest checks the record order, sampling rate, units and lead order. Existing record-wise z-scored caches cannot recover the original voltages and are not accepted as raw input. Training only loads an existing raw cache; it never starts reading thousands of WFDB files from Drive.

Then run from the repository root:

```bash
python ecg/baseline/train.py --model cnn
python ecg/baseline/train.py --model ae-transformer
```

Optional arguments cover the data/checkpoint/cache folders, 100 or 500 Hz sampling, batch size, workers, epochs, patience, learning rate, seed, and AE-Transformer MixUp strength. Defaults use seed 42, 100 Hz, 20 epochs, patience 5, and learning rate `3e-4`.

## Voltage-preserving preprocessing

The raw cache stores physical signals without record-wise centering or scaling. Training computes one scalar `sqrt(mean(x**2))` over all leads and samples of labeled train records (folds 1–8). Every train/validation recording is divided by that same value. No validation/test samples contribute to this statistic. This preserves relative voltages across records/leads and the homogeneous limb-lead equations. This experiment changes preprocessing; model architectures, BCE/MSE objectives, early stopping and MixUp remain as before.

The scaler is stored in the checkpoint under `normalization` along with the seed and training settings. `report.py` reuses it without fitting a new scale. For historical checkpoints without this field, reporting retains record-wise z-score processing of the raw cache. The historical error analysis in `research/` continues to use its original z-scored cache/checkpoints.

## Evaluation protocol

The task uses the five PTB-XL diagnostic superclasses (`CD`, `HYP`, `MI`, `NORM`, `STTC`). Records without any of these labels are excluded. The official patient-safe folds are used: folds 1–8 for training and fold 9 for validation. Training selects weights by validation loss and reports validation macro-AUROC plus sample-centric Fmax. Fmax uses one global probability threshold selected on validation; samples with no predicted labels are omitted from precision, following the PTB-XL benchmark definition. Training does not load or evaluate fold 10. Keep the existing baseline test results as the historical final test report; use validation for subsequent comparisons.

## Google Colab

Keep the PTB-XL metadata in `MyDrive/ecg_data` (nested `1.0.3` or `ptb-xl/1.0.3` folders are also supported). Upload the new `.npy` **and** `.json` cache files into `MyDrive/ecg_data/cache/`.

Open `colab_train.ipynb` in a GPU runtime. It pulls the code, copies the single packed array to local storage with progress, fits the train-only RMS, and trains both baselines (20 epochs maximum, batch size 128, patience 5, learning rate `3e-4`, seed 42; Transformer MixUp 0.2).

New checkpoints in `MyDrive/ecg_checkpoints`:

- `cnn_superdiag5_100hz_train-rms-v1.pt`
- `ae_tf_superdiag5_100hz_mixup0.2_train-rms-v1.pt`

Copy these two files back into the local `checkpoints/` folder for the next analysis. Historical checkpoints have different names and remain available for comparison.

### Confirm preprocessing over three seeds

`colab_preprocessing_seeds.ipynb` runs the same CNN with both `--normalization record_zscore` and `--normalization train_rms_v1`, each at seeds 42, 43 and 44. Both read the new raw cache; all other settings match. Six checkpoints are saved under `MyDrive/ecg_checkpoints/preprocessing_seeds_v1/` so the previous experiment stays separate. Seed 43/44 filenames append `_seed43`/`_seed44`; seed 42 retains its current naming convention. Share all six files from that folder after training. This notebook has been prepared without executing training.

## Report artifact

After training, generate a training ECG plot, model architecture text, and validation metrics:

```bash
python ecg/baseline/report.py --model cnn --checkpoint checkpoints/reference/baselines/train_rms/cnn_superdiag5_100hz_train-rms-v1.pt
python ecg/baseline/report.py --model ae-transformer --checkpoint checkpoints/reference/baselines/train_rms/ae_tf_superdiag5_100hz_mixup0.2_train-rms-v1.pt
```

The script saves a 12-lead ECG figure and an architecture `.txt` under `outputs/reference/baselines/report/`, and prints validation macro-AUROC/Fmax. It uses the training split for the ECG sample and the validation split for metrics.

## Files

- `cache_utils.py` / `prepare_cache.py`: versioned physical-unit cache construction and safe local copying.
- `normalization.py` / `preprocessing.py`: train-only RMS scaling and official patient-fold loaders.
- `cnn_model.py`: CNN classifier.
- `ae_tf_model.py`: normal-only convolutional autoencoder and the best CNN-stem Transformer classifier.
- `metrics.py`: macro-AUROC and sample-centric Fmax.
- `train.py`: seeded training, validation-loss early stopping, and checkpoints.
- `report.py`: ECG, architecture, and validation report output.

The autoencoder is trained using normal records only. Its Transformer is trained on all labeled records, including NORM. For the benchmark metrics, the Transformer’s five-class probabilities are evaluated directly; the anomaly gate is not applied. This keeps the score definition aligned with the multi-label PTB-XL benchmark. GPU kernels can still vary slightly across PyTorch/CUDA versions despite fixed seeds and deterministic settings.

Synthetic preprocessing checks (no real cache generation or model training):

```bash
python tests/test_baseline_preprocessing.py
```
