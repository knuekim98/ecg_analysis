# PTB-XL baselines

Install dependencies:

```bash
pip install torch wfdb pandas numpy scikit-learn tqdm
```

Run from the repository root:

```bash
python baseline/train.py --model cnn
python baseline/train.py --model ae-transformer --transformer-arch cnn-stem
python baseline/train.py --model ae-transformer --transformer-arch legacy
```

Options include `--transformer-arch cnn-stem|legacy`, `--mixup-alpha` (default `0.2`, set `0` to disable for AE-TF), `--sampling-rate 500`, `--epochs`, `--patience`, `--batch-size`, `--num-workers`, `--seed`, `--lr`, `--data-dir`, `--cache-dir`, `--local-cache-dir`, and `--output-dir`. CNN-stem is the default. AE-TF checkpoints include architecture and MixUp strength, for example `ae-transformer-cnn-stem-mixup0.4_100hz.pt`. The default learning rate is `3e-4`; default input is `data/ptb-xl/1.0.3`.

## Google Colab

Before using Colab, create the packed array locally and upload `data/cache/ptbxl_100hz_f32.npy` to `MyDrive/ecg_data/cache/`. Generate it with `pip install numpy pandas wfdb tqdm` followed by `python baseline/prepare_cache.py --sampling-rate 100 --output-dir data/cache`. The Colab notebook then clones or pulls code into `/content/ecg_analysis`, copies this single cache file to Colab local disk, and saves checkpoints to Drive. The initial local conversion shows per-record progress. Set `EVAL_ONLY = True` in the notebook to compare an ungated Transformer against gate thresholds using a saved AE-Transformer checkpoint without retraining; class cutoffs are recalibrated on validation to maximize micro-F1.

## Files and data setup

- `preprocessing.py`: lazy WFDB dataset, normalization, diagnostic-superclass labels, and PyTorch loaders.
- `models.py`: CNN, convolutional autoencoder, CNN-stem Transformer, and the previous patch-based Transformer retained as `legacy` (`d_model=128`, two layers, dropout 0.25).
- `train.py`: training, validation, early stopping, threshold selection, and test metrics.

Splits use the patient-safe `strat_fold`: folds 1-8 train, 9 validation, and 10 test (approximately 80:10:10). The CNN uses multi-label BCE and validation-tuned class thresholds. The AE learns from `NORM` records with a compressed latent representation. The CNN-stem Transformer learns from all records; normal records have all-zero diagnosis targets, helping it reject false positives passed by the AE gate. The gate and class thresholds are tuned on validation. Test output reports the ungated classifier and gate ablations, classifier micro-F1 on true non-NORM records, and anomaly precision, recall, and F1.

All random generators use seed 42 by default. PyTorch deterministic settings are enabled, though reproducibility can depend on the installed PyTorch/CUDA stack and hardware.
