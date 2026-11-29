# PTB-XL baselines

Install dependencies:

```bash
pip install torch wfdb pandas numpy scikit-learn tqdm matplotlib
```

Run from the repository root:

```bash
python baseline/train.py --model cnn
python baseline/train.py --model ae-transformer
```

Optional arguments cover the data/checkpoint/cache folders, 100 or 500 Hz sampling, batch size, workers, epochs, patience, learning rate, seed, and AE-Transformer MixUp strength. Defaults use seed 42, 100 Hz, 20 epochs, patience 5, and learning rate `3e-4`.

## Evaluation protocol

The task uses the five PTB-XL diagnostic superclasses (`CD`, `HYP`, `MI`, `NORM`, `STTC`). Records without any of these labels are excluded. The official patient-safe folds are used: folds 1–8 for training and fold 9 for validation. Training selects weights by validation loss and reports validation macro-AUROC plus sample-centric Fmax. Fmax uses one global probability threshold selected on validation; samples with no predicted labels are omitted from precision, following the PTB-XL benchmark definition. Training does not load or evaluate fold 10. Keep the existing baseline test results as the historical final test report; use validation for subsequent comparisons.

## Google Colab

Keep the PTB-XL files in `MyDrive/ecg_data` and the packed cache in `MyDrive/ecg_data/cache/ptbxl_100hz_f32.npy`. Open `colab_train.ipynb`; it clones the code, copies the cache to local Colab storage, and writes new checkpoints to `MyDrive/ecg_checkpoints`. The 5-label checkpoints use new names (`cnn_superdiag5_100hz.pt` and `ae_tf_superdiag5_100hz_mixup0.2.pt`) so the previous baseline checkpoints are preserved.

## Report artifact

After training, generate a training ECG plot, model architecture text, and validation metrics:

```bash
python baseline/report.py --model cnn --checkpoint checkpoints/cnn_superdiag5_100hz.pt
python baseline/report.py --model ae-transformer --checkpoint checkpoints/ae_tf_superdiag5_100hz_mixup0.2.pt
```

The script saves a 12-lead ECG figure and an architecture `.txt` under `baseline/report/`, and prints validation macro-AUROC/Fmax. It uses the training split for the ECG sample and the validation split for metrics.

## Files

- `preprocessing.py`: normalized WFDB/cache loading and official patient-fold loaders.
- `cnn_model.py`: CNN classifier.
- `ae_tf_model.py`: normal-only convolutional autoencoder and the best CNN-stem Transformer classifier.
- `metrics.py`: macro-AUROC and sample-centric Fmax.
- `train.py`: seeded training, validation-loss early stopping, and checkpoints.
- `report.py`: ECG, architecture, and validation report output.

The autoencoder is trained using normal records only. Its Transformer is trained on all labeled records, including NORM. For the benchmark metrics, the Transformer’s five-class probabilities are evaluated directly; the anomaly gate is not applied. This keeps the score definition aligned with the multi-label PTB-XL benchmark. GPU kernels can still vary slightly across PyTorch/CUDA versions despite fixed seeds and deterministic settings.
