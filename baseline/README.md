# PTB-XL baselines

Install dependencies in your Python environment:

```bash
pip install torch wfdb pandas numpy scikit-learn tqdm
```

Run from the repository root:

```bash
python baseline/train.py --model cnn
python baseline/train.py --model ae-transformer
```

Options include `--sampling-rate 500`, `--epochs`, `--patience`, `--batch-size`, `--num-workers`, `--seed`, `--lr`, `--data-dir`, and `--output-dir`. Default learning rate is now `3e-4`; default input is the downloaded `data/ptb-xl/1.0.3`; checkpoints are written under `checkpoints/`.

For Google Colab, upload the `ecg_analysis` project folder to Drive, open `colab_train.ipynb` in Colab, select a GPU runtime, update `PROJECT_DIR`, then run the notebook cells. Waveform files are read directly from mounted Drive to avoid copying tens of thousands of files into the temporary Colab VM; checkpoints are also saved to Drive. Drive's many-small-file access may be slower than local disk.

## Files

- `preprocessing.py`: lazy WFDB dataset, per-record normalization, multi-label diagnostic-superclass targets, and PyTorch loaders.
- `models.py`: 1D CNN, convolutional autoencoder, and Transformer classifier.
- `train.py`: training, validation checkpoint selection for CNN, anomaly threshold selection, and test metrics.

Splits follow the official patient-safe `strat_fold`: folds 1–8 train, 9 validation, 10 test (approximately 80:10:10). Signals are loaded lazily from the 100 Hz files by default. The CNN is trained with multi-label BCE, early stopping, and per-class decision thresholds tuned on validation F1. The AE learns only from records annotated `NORM` and uses a compressed latent representation. The Transformer is trained on non-NORM training records with validation-loss early stopping and validation-tuned class thresholds. The AE gate threshold is selected to maximize end-to-end validation micro-F1. Reported classification metrics are for the gated pipeline; anomaly precision, recall and F1 are also reported.

All random generators are seeded (default 42), and deterministic PyTorch settings are enabled. Determinism can still depend on the installed PyTorch/CUDA stack and hardware.
