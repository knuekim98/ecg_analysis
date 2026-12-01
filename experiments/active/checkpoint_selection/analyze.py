"""Verify frozen selectors, replay locally, and compare paired fold8 predictions."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ecg.beat.analysis import OFFSETS, paired_deltas, robustness_bootstrap, binary_scores
from ecg.beat.cache import CLASSES, PEAK_FILE, ROOT, read_metadata
from ecg.beat.check_alignment import predict
from ecg.beat.consistency import ConsistencyModel
from ecg.beat.evaluate import score_predictions
from ecg.beat.preprocessing import build_dataloaders
from experiments.active.checkpoint_selection.run import (
    SELECTORS, PROTOCOL, PRECISION, chosen_epoch, split_evidence, assessment_loader, configure_precision)


def verify_history(state):
    assert state['protocol'] == PROTOCOL and state['precision'] == PRECISION
    assert state['classes'] == CLASSES and state['train_folds'] == list(range(1,7))
    assert state['selection_fold'] == 7 and state['assessment_fold'] == 8
    assert not any(state[k] for k in ('ema', 'extra_residual', 'crop_average'))
    assert state['parameters'] == 215461 and state['consistency_weight'] == 1.
    assert (state['batch_size'], state['lr'], state['weight_decay']) == (128, 3e-4, .01)
    history = state['history']
    assert [h['epoch'] for h in history] == list(range(1, len(history)+1))
    assert state['best_epoch'] == chosen_epoch(history, state['selector'])
    last_improvement, best = 0, float('inf')
    for row in history:
        assert all(np.isfinite(row[k]) for k in ('selection_bce','selection_auroc','selection_ap','train_loss'))
        assert row['epoch'] <= 40 and row['epoch'] - last_improvement <= 5
        if row['selection_bce'] < best:
            best, last_improvement = row['selection_bce'], row['epoch']
    assert len(history) == 40 or len(history) - last_improvement == 5


def analyze(folder, output, seed=42):
    configure_precision()
    torch.set_num_threads(4)
    data, cache = ROOT/'data/ptb-xl/1.0.3', ROOT/'data/cache'
    metadata, _, _ = read_metadata(data)
    # Refit from folds1-6 to verify the saved train-only value independently.
    loaders, _, manifest = build_dataloaders(data, cache, validation_fold=7, seed=seed)
    assessment = assessment_loader(data, loaders['train'].dataset)
    splits = split_evidence(loaders['train'].dataset.frame, loaders['val'].dataset.frame, assessment.dataset.frame)
    expected = assessment.dataset.frame.index.tolist()
    y = assessment.dataset.labels
    patients = metadata.loc[expected].patient_id.to_numpy()
    output.mkdir(parents=True, exist_ok=True)
    predictions, shifted, rows, replay, class_rows, reference = {}, {}, [], [], [], None
    for selector in SELECTORS:
        path = folder/f'selection_{selector}_seed{seed}.pt'
        state = torch.load(path, map_location='cpu')
        verify_history(state)
        assert state['seed'] == seed and state['selector'] == selector
        assert state['splits'] == splits and state['qrs_manifest'] == manifest
        assert state['qrs_cache_sha256'] == hashlib.sha256((cache/PEAK_FILE).read_bytes()).hexdigest()
        assert state['normalization'] == loaders['train'].dataset.normalization
        common = {k:v for k,v in state.items() if k not in ('model','selector','best_epoch')}
        if reference is not None: assert common == reference
        reference = common
        run = json.loads((folder/(path.stem+'_validation')/'run.json').read_text())
        assert {k:v for k,v in state.items() if k != 'model'} == {k:v for k,v in run.items() if k != 'validation'}
        frame = pd.read_csv(folder/(path.stem+'_validation')/'validation_predictions.csv')
        assert frame.ecg_id.tolist() == expected and np.array_equal(frame[['true_'+c for c in CLASSES]], y)
        p = frame[['p_'+c for c in CLASSES]].to_numpy()
        assert np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all()
        scores = score_predictions(y, p)
        assert all(np.isclose(scores[k], run['validation'][k], atol=1e-7, rtol=0) for k in scores)
        model = ConsistencyModel('beat-two-view-js').eval()
        model.load_state_dict(state['model'], strict=True)
        actual, actual_y, ids, counts = predict(model, assessment, torch.device('cpu'), f'CPU replay {selector}')
        assert ids == expected and np.array_equal(actual_y, y) and counts == frame.n_beats.tolist()
        error = float(np.abs(actual-p).max())
        assert error < 2e-5, error
        replay.append(dict(selector=selector, checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                           max_probability_error=error))
        predictions[selector] = p
        rows.append(dict(selector=selector, selected_epoch=state['best_epoch'], **scores))
        for k, c in enumerate(CLASSES):
            class_rows.append(dict(selector=selector, superclass=c, **binary_scores(y[:, k], p[:, k])))
        shifted[selector] = {}
        reference_counts = None
        for offset in OFFSETS:
            f = pd.read_csv(folder/(path.stem+'_alignment')/f'offset_{offset:+d}ms.csv')
            assert f.ecg_id.tolist() == expected and np.array_equal(f[['true_'+c for c in CLASSES]], y)
            if reference_counts is not None: assert f.n_beats.tolist() == reference_counts
            reference_counts = f.n_beats.tolist()
            shifted[selector][offset] = f[['p_'+c for c in CLASSES]].to_numpy()
        if selector != 'bce':
            base = pd.read_csv(folder/f'selection_bce_seed{seed}_alignment/offset_+0ms.csv')
            assert reference_counts == base.n_beats.tolist()
    deltas = paired_deltas(y, predictions, patients, contrasts=[('auroc','bce'), ('ap','bce')])
    robust = []
    for selector in SELECTORS[1:]:
        result = robustness_bootstrap(y, {'control':shifted['bce'], 'multi':shifted[selector]}, patients)
        result.insert(0, 'contrast', selector+' minus bce')
        robust.append(result)
    pd.DataFrame(rows).to_csv(output/'comparison.csv', index=False)
    pd.DataFrame(class_rows).to_csv(output/'per_class.csv', index=False)
    deltas.to_csv(output/'paired_deltas.csv', index=False)
    pd.concat(robust).to_csv(output/'robustness_paired_deltas.csv', index=False)
    (output/'verification.json').write_text(json.dumps(dict(protocol=PROTOCOL, checks=replay,
        shared_trajectory=True, training_seconds=reference['training_seconds'],
        records={k:len(v['ecg_ids']) for k,v in splits.items()},
        patients={k:len(v['patient_ids']) for k,v in splits.items()},
        train_only_rms=reference['normalization'], history=reference['history']), indent=2))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    history = pd.DataFrame(reference['history'])
    axes[0].plot(history.epoch, history.selection_bce, label='selection fold7 BCE')
    for row in rows:
        epoch = row['selected_epoch']
        axes[0].scatter(epoch, history.loc[history.epoch.eq(epoch), 'selection_bce'], label=row['selector']+' checkpoint')
    for selector in SELECTORS:
        from sklearn.metrics import roc_auc_score
        axes[1].plot(OFFSETS, [roc_auc_score(y,shifted[selector][o],average='macro') for o in OFFSETS], 'o-', label=selector)
    axes[0].set(xlabel='Epoch', ylabel='BCE', title='Shared trajectory / selection fold7')
    axes[1].set(xlabel='Crop offset (ms)', ylabel='Macro-AUROC', title='Frozen checkpoint / assessment fold8')
    for ax in axes: ax.legend(); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(output/'selection.png', dpi=180); plt.close(fig)
    print(pd.DataFrame(rows).to_string(index=False))
    print(deltas.to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    analyze(args.checkpoint_dir, args.output_dir, args.seed)
