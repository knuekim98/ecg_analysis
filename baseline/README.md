# PTB-XL baselines

Install dependencies:

```bash
pip install torch wfdb pandas numpy scikit-learn tqdm
```

Run from the repository root:

```bash
python baseline/train.py --model cnn
python baseline/train.py --model ae-transformer
```

Options include `--sampling-rate 500`, `--epochs`, `--patience`, `--batch-size`, `--num-workers`, `--seed`, `--lr`, `--data-dir`, `--cache-dir`, `--local-cache-dir`, and `--output-dir`. The default learning rate is `3e-4`; default input is `data/ptb-xl/1.0.3`, and checkpoints go to `checkpoints/`.

## Google Colab

Open `baseline/colab_train.ipynb` from this GitHub repository, select a GPU runtime, and run the cells. The notebook clones or pulls code into `/content/ecg_analysis`, caches normalized ECGs as one reusable float32 array in Drive, copies that single array to Colab local disk, and saves checkpoints to Drive. The first run reads every WFDB record from Drive and shows per-record progress; later runs only transfer the packed array. Change `DRIVE_DATA` if the PTB-XL folder is stored elsewhere.

## Files and data setup

- `preprocessing.py`: lazy WFDB dataset, normalization, diagnostic-superclass labels, and PyTorch loaders.
- `models.py`: CNN, convolutional autoencoder, and a compact Transformer classifier (`d_model=64`, one layer, dropout 0.25).
- `train.py`: training, validation, early stopping, threshold selection, and test metrics.

Splits use the patient-safe `strat_fold`: folds 1-8 train, 9 validation, and 10 test (approximately 80:10:10). The CNN uses multi-label BCE and validation-tuned class thresholds. The AE learns from `NORM` records with a compressed latent representation. The Transformer learns from non-NORM records. The AE gate threshold is selected to maximize end-to-end validation micro-F1. Test output reports both the full gated pipeline and classifier micro-F1 on true non-NORM records, alongside anomaly precision, recall, and F1.

All random generators use seed 42 by default. PyTorch deterministic settings are enabled, though reproducibility can depend on the installed PyTorch/CUDA stack and hardware.
