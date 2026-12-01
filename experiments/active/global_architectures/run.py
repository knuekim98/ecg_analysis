"""Eight predeclared fits: four QRS-free architectures times two learning rates."""
import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from ecg.beat.cache import CLASSES
from ecg.beat.analysis import binary_scores
from ecg.beat.evaluate import score_predictions
from experiments.active.baseline_wander.data import BaselineWander
from experiments.active.signal_noise.data import RecordNoise
from experiments.active.global_architectures.model import MODELS, LEARNING_RATES, arm_name, make_model
from experiments.active.global_architectures.data import prepare, loaders, Waveforms
from experiments.active.global_architectures.train import fit, predict, export_predictions
from ecg.baseline.preprocessing import seed_everything
from experiments.active.encoder_depth.model import configure_precision


def gpu_preflight():
    checks = []
    configure_precision()
    for name in MODELS:
        repeated = []
        for _ in range(2):
            seed_everything(42)
            torch.use_deterministic_algorithms(True)
            model = make_model(name).cuda().train()
            logits = model(torch.randn(2, 12, 1000, device='cuda'))
            logits.square().mean().backward()
            if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()):
                raise ValueError('GPU backward failed: '+name)
            repeated.append(logits.detach().cpu())
            del model
        torch.testing.assert_close(*repeated, rtol=0, atol=0)
        checks.append(dict(model=name, finite_backward=True, repeated_logits_equal=True))
    torch.cuda.empty_cache()
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--cache-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--num-workers', type=int, default=2)
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'environment.json').exists():
        raise FileExistsError('Use a new output directory')
    if not torch.cuda.is_available():
        raise RuntimeError('Run the predeclared full study on the research GPU')
    torch.set_num_threads(4)
    checks = gpu_preflight()
    datasets, frame, y, cohort = prepare(args.data_dir, args.cache_dir)
    environment = dict(git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                       python=platform.python_version(), torch=str(torch.__version__), cuda=torch.version.cuda,
                       device=torch.cuda.get_device_name(0), workers=args.num_workers, threads=4,
                       gpu_preflight=checks, **cohort)
    (out / 'environment.json').write_text(json.dumps(environment, indent=2), encoding='utf-8')
    frame[['patient_id', 'strat_fold']].to_csv(out / 'validation_cohort.csv')
    rows, class_rows, stress_rows = [], [], []
    for name in MODELS:
        for lr in LEARNING_RATES:
            model, info, probabilities = fit(name, lr, loaders(datasets, args.num_workers), cohort,
                                              frame, out, torch.device('cuda'))
            arm = arm_name(name, lr)
            rows.append(dict(arm=arm, model=name, lr=lr, parameters=info['parameters'],
                             best_epoch=info['best_epoch'], epochs=len(info['history']),
                             training_seconds=info['training_seconds'], validation_seconds=info['validation_seconds'],
                             best_val_bce=min(h['val_loss'] for h in info['history']), **info['validation']))
            for c, label in enumerate(CLASSES):
                class_rows.append(dict(arm=arm, diagnostic=label, **binary_scores(y[:, c], probabilities[:, c])))
            val = datasets['val']
            for stress, transform in (('gaussian_0.02mv', RecordNoise(.02, 2026)),
                                       ('wander_0.05mv', BaselineWander(.05, 2026))):
                corrupted = Waveforms(val.signals, val.indices, val.labels, val.ids, val.normalization, transform)
                loader = DataLoader(corrupted, batch_size=128, num_workers=args.num_workers, pin_memory=True)
                truth, pred, _ = predict(model, loader, torch.device('cuda'), stress)
                np.testing.assert_array_equal(truth, y)
                export_predictions(out / (arm + '_' + stress + '.csv'), frame, truth, pred)
                stress_rows.append(dict(arm=arm, stress=stress, **score_predictions(truth, pred)))
            pd.DataFrame(rows).to_csv(out / 'comparison.csv', index=False)
            pd.DataFrame(class_rows).to_csv(out / 'class_metrics.csv', index=False)
            pd.DataFrame(stress_rows).to_csv(out / 'stress_metrics.csv', index=False)
            del model
            torch.cuda.empty_cache()
    # Pick LR by the predeclared BCE rule, never by AUROC or ensemble contribution.
    table = pd.DataFrame(rows)
    selected = table.loc[table.groupby('model', sort=False).best_val_bce.idxmin()]
    selected.to_csv(out / 'selected_by_bce.csv', index=False)
    print(selected[['model', 'lr', 'macro_auroc', 'macro_ap', 'fmax']].to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
