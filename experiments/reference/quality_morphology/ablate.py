"""Post-hoc diagnostic beat removal with fixed JS weights, never training."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from ecg.beat.consistency import ConsistencyModel
from ecg.beat.preprocessing import build_dataloaders
from experiments.reference.quality_morphology.analyze import OUTPUT, STEM, sha
from experiments.reference.quality_morphology.features import beat_residuals
from matplotlib import pyplot as plt


def removal_masks(beats, valid, ecg_ids):
    """Remove equal counts; random selection depends on ID, never batch order/labels."""
    residual_mask, random_mask = valid.clone(), valid.clone()
    medians = []
    for i, ecg_id in enumerate(ecg_ids):
        indices = torch.where(valid[i])[0].numpy()
        residual = beat_residuals(beats[i, indices].numpy())
        medians.append(np.median(residual) if np.isfinite(residual).all() and len(residual) else np.nan)
        if len(indices) < 4 or not np.isfinite(residual).all():
            continue
        count = len(indices) // 4
        largest = np.argsort(-residual, kind='stable')[:count]
        rng = np.random.default_rng(np.random.SeedSequence([42, int(ecg_id)]))
        random = rng.choice(len(indices), count, replace=False)
        residual_mask[i, indices[largest]] = False
        random_mask[i, indices[random]] = False
    return residual_mask, random_mask, np.asarray(medians)


def paired_bce_interval(difference, patients, repetitions=500):
    """Resample entire patients; retain record weighting within each replicate."""
    _, inverse = np.unique(patients, return_inverse=True)
    totals = np.bincount(inverse, weights=difference)
    counts = np.bincount(inverse)
    rng = np.random.default_rng(42)
    values = []
    for _ in range(repetitions):
        sample = rng.integers(len(counts), size=len(counts))
        values.append(totals[sample].sum() / counts[sample].sum())
    low, high = np.quantile(values, [.025, .975])
    return dict(delta_bce=float(np.mean(difference)), ci95_low=float(low), ci95_high=float(high))


def plot_effects(effects):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharex=True)
    for ax, group, title in zip(axes, ('all', 'high_residual'), ('All 2,146 ECGs', 'High residual: 608 ECGs')):
        rows = [row for row in effects if row['group'] == group]
        effect = np.array([row['delta_bce'] for row in rows])
        low = np.array([row['ci95_low'] for row in rows])
        high = np.array([row['ci95_high'] for row in rows])
        ax.errorbar(effect, np.arange(3), xerr=[effect-low, high-effect], fmt='o', capsize=3)
        ax.set_yticks(np.arange(3), ['Residual - original', 'Random - original', 'Residual - random'])
        ax.axvline(0, color='grey', linewidth=1)
        ax.set(title=title, xlabel='Change in mean BCE (positive = worse)')
        ax.grid(alpha=.2, axis='x')
    fig.suptitle('Remove floor(25%) of beats; fixed JS weights; paired-patient 95% intervals')
    fig.tight_layout()
    fig.savefig(OUTPUT/'ablation_effects.png', dpi=180)
    plt.close(fig)


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    folder = ROOT / 'checkpoints/reference/crop_consistency'
    checkpoint = folder / (STEM + '.pt')
    info = json.loads((OUTPUT / 'provenance.json').read_text())
    record = pd.read_csv(OUTPUT / 'validation_records.csv').set_index('ecg_id')
    if sha(OUTPUT/'validation_records.csv') != info['validation_records_sha256']:
        raise ValueError('Analysis records differ; rerun analyze.py')
    if sha(checkpoint) != info['checkpoint_sha256']:
        raise ValueError('Use the audited fixed checkpoint')
    state = torch.load(checkpoint, map_location='cpu')
    if sha(ROOT / 'data/cache/ptbxl_qrs500_consensus_v1.json') != state['qrs_cache_sha256']:
        raise ValueError('Different QRS cache')
    loaders, classes, manifest = build_dataloaders(batch_size=64, seed=42, normalization=state['normalization'])
    if manifest != state['qrs_manifest'] or classes != state['classes']:
        raise ValueError('Checkpoint input configuration differs')
    model = ConsistencyModel(state['model_name']).eval()
    model.load_state_dict(state['model'])
    captured = {}
    hook = model.attention.register_forward_hook(lambda module, inputs, output: captured.update(weights=output[1]))
    predictions = {name: [] for name in ('original', 'drop_residual', 'drop_random')}
    attention_rows, ids, labels, medians = [], [], [], []
    for batch in tqdm(loaders['val'], desc='Fixed JS: original / residual / random removal', mininterval=1):
        valid = batch['beat_mask']
        residual, random, values = removal_masks(batch['beats'], valid, batch['ecg_id'])
        for name, mask in zip(predictions, (valid, residual, random)):
            predictions[name].append(model({**batch, 'beat_mask': mask}).sigmoid().numpy())
            if name == 'original':
                weights = captured['weights'].numpy().copy()
        removed = (valid & ~residual).numpy()
        counts = valid.sum(1).numpy()
        mass = (weights * removed[:, :, None]).sum(1)
        for i, ecg_id in enumerate(batch['ecg_id']):
            attention_rows.append(dict(ecg_id=ecg_id, n_beats=int(counts[i]), n_removed=int(removed[i].sum()),
                removed_fraction=float(removed[i].sum() / counts[i]) if counts[i] else 0.,
                **{'removed_attention_' + c: float(mass[i, k]) for k, c in enumerate(classes)}))
        ids.extend(batch['ecg_id']); labels.append(batch['labels'].numpy()); medians.extend(values)
    hook.remove()
    p = {name: np.concatenate(parts) for name, parts in predictions.items()}
    y = np.concatenate(labels)
    if ids != record.index.tolist() or not np.array_equal(y, record[['true_' + c for c in classes]]):
        raise ValueError('Validation cohort or labels differ')
    np.testing.assert_allclose(medians, record.beat_residual_ratio, rtol=2e-5, atol=1e-7, equal_nan=True)
    error = float(np.max(np.abs(p['original'] - record[['p_' + c for c in classes]].to_numpy())))
    if error > 2e-5:
        raise ValueError(f'Baseline replay differs: {error}')
    losses = {}
    for name, probability in p.items():
        clipped = probability.astype(float).clip(1e-7, 1-1e-7)
        losses[name] = -(y*np.log(clipped) + (1-y)*np.log1p(-clipped)).mean(1)
    metrics, effects = [], []
    cutoff = info['train_quartiles']['beat_residual_ratio'][1]
    for group, select in [('all', np.ones(len(y), dtype=bool)), ('high_residual', record.beat_residual_ratio.ge(cutoff).to_numpy())]:
        for name, probability in p.items():
            metrics.append(dict(group=group, condition=name, n=int(select.sum()),
                macro_auroc=roc_auc_score(y[select], probability[select], average='macro'),
                macro_ap=average_precision_score(y[select], probability[select], average='macro'),
                mean_bce=float(losses[name][select].mean())))
        for first, second in [('drop_residual', 'original'), ('drop_random', 'original'), ('drop_residual', 'drop_random')]:
            effects.append(dict(group=group, contrast=first+' - '+second,
                **paired_bce_interval((losses[first]-losses[second])[select], record.patient_id.to_numpy()[select])))
    export = record[['true_' + c for c in classes]].copy()
    for name, probability in p.items():
        for k, c in enumerate(classes):
            export[name+'_'+c] = probability[:, k]
    export.to_csv(OUTPUT / 'ablation_predictions.csv')
    pd.DataFrame(attention_rows).to_csv(OUTPUT / 'ablation_attention.csv', index=False)
    pd.DataFrame(metrics).to_csv(OUTPUT / 'ablation_metrics.csv', index=False)
    pd.DataFrame(effects).to_csv(OUTPUT / 'ablation_effects.csv', index=False)
    plot_effects(effects)
    provenance = dict(checkpoint_sha256=sha(checkpoint), association_provenance_sha256=sha(OUTPUT/'provenance.json'),
        code_sha256=sha(__file__), feature_code_sha256=sha(Path(__file__).with_name('features.py')),
        records=len(ids), patients=record.patient_id.nunique(), replay_max_abs_error=error,
        eligible=sum(row['n_removed'] > 0 for row in attention_rows), high_residual_cutoff=cutoff,
        rule='floor(25% of valid beats), N>=4 and finite residuals; stable largest-first ties',
        random_seed='SeedSequence([42, ecg_id]); one deterministic random comparator',
        inference='500 paired patient-bootstrap BCE intervals; exploratory, no multiplicity correction',
        scope='post-hoc fixed-weight diagnostic ablation, not trained intervention; fold9 only',
        versions=dict(torch=torch.__version__, numpy=np.__version__), cpu_threads=4)
    (OUTPUT/'ablation_provenance.json').write_text(json.dumps(provenance, indent=2))
    print(pd.DataFrame(metrics).to_string(index=False))
    print(pd.DataFrame(effects).to_string(index=False))


if __name__ == '__main__':
    main()
