"""Publish the completed factorial replication tables and paired-effect figure."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ecg.beat.cache import ROOT
from ecg.beat.repeat_study import file_hashes
from ecg.beat.reproduce_study import METRICS
from ecg.beat.summarize_study import checkpoint_stem
from experiments.active.residual_ema.model import KEYS, MODEL_NAMES
from experiments.active.residual_ema.repro import CONTRASTS


def publish(folder):
    if (folder/'exit_code.txt').read_text().strip() != '0':
        raise ValueError('Publish only the completed study')
    provenance = json.loads((folder/'reproduction.json').read_text())
    assert file_hashes(folder/'seed42') == provenance['reference_files']
    revision = (folder/'source_commit.txt').read_text().strip()
    for name, digest in provenance['unchanged_training_source_sha256'].items():
        source = subprocess.check_output(['git', '-C', str(ROOT), 'show', f'{revision}:{name}']).decode('utf-8').replace('\r\n', '\n')
        assert hashlib.sha256(source.encode('utf-8')).hexdigest() == digest, name
    table = pd.read_csv(folder/'per_seed.csv')
    assert len(table) == 18 and not table.duplicated(['seed', 'model']).any()
    assert set(zip(table.seed, table.model)) == {(s, k) for s in (42, 43, 44) for k in KEYS}
    intervals = pd.read_csv(folder/'bootstrap.csv')
    joint = intervals[intervals.uncertainty == 'patients_and_seeds']
    deltas = pd.read_csv(folder/'delta_per_seed.csv')
    paired, classes, robust, checks = [], [], [], {}
    for seed in (42, 43, 44):
        part = folder/f'seed{seed}'
        paired.append(pd.read_csv(part/'paired_deltas.csv').assign(seed=seed))
        classes.append(pd.read_csv(part/'per_class.csv').assign(seed=seed))
        audit_root = ROOT/'outputs/active/residual_ema'
        audit = audit_root/'20261201T020031Z' if seed == 42 else audit_root/folder.name/f'seed{seed}'
        replay = json.loads((audit/'replay.json').read_text())
        assert replay['split'] == 'fold8' and replay['records'] == 2129
        assert {r['model'] for r in replay['checks']} == set(KEYS)
        names = dict(zip(KEYS, MODEL_NAMES))
        for row in replay['checks']:
            path = part/(checkpoint_stem(names[row['model']], 'combo', seed)+'.pt')
            assert hashlib.sha256(path.read_bytes()).hexdigest() == row['checkpoint_sha256']
            assert row['max_probability_error'] < 2e-5
        robust.append(pd.read_csv(audit/'robustness_paired_deltas.csv').assign(seed=seed))
        checks[str(seed)] = replay
    summary = []
    for contrast, rows in deltas.groupby('contrast', sort=False):
        for metric in METRICS:
            values = rows[metric]
            row = dict(contrast=contrast, metric=metric, mean_delta=values.mean(),
                       seed_sd=values.std(ddof=1), positive_seeds=int((values > 0).sum()),
                       new_seeds_mean_delta=rows.loc[rows.seed != 42, metric].mean())
            if metric in ('macro_auroc', 'macro_ap'):
                interval = joint[(joint.contrast == contrast) & (joint.metric == metric)].iloc[0]
                assert np.isclose(interval.delta, values.mean(), rtol=0, atol=1e-12)
            summary.append(row)
    destination = Path(__file__).parent/'tables'
    destination.mkdir(exist_ok=True)
    for name in ('per_seed.csv', 'model_summary.csv', 'delta_per_seed.csv', 'bootstrap.csv', 'cost.json'):
        shutil.copyfile(folder/name, destination/('repro_'+name))
    pd.DataFrame(summary).to_csv(destination/'repro_delta_summary.csv', index=False)
    pd.concat(classes).to_csv(destination/'repro_per_class.csv', index=False)
    pd.concat(robust).to_csv(destination/'repro_robustness.csv', index=False)
    (destination/'repro_replay.json').write_text(json.dumps(checks, indent=2))
    original = ROOT/'checkpoints/active/weight_averaging/20261130T231605Z/decay'
    previous = {}
    for seed in (43, 44):
        for key, role, old_role in (('control', 'linear-online', 'online'), ('ema', 'linear-ema', 'ema')):
            old = torch.load(original/f'seed{seed}'/f'ema_beat-avg-{old_role}_qrs-v1_seed{seed}.pt', map_location='cpu')
            new = torch.load(folder/f'seed{seed}'/f'combo_beat-combo-{role}_qrs-v1_seed{seed}.pt', map_location='cpu')
            equal = old['model'].keys() == new['model'].keys() and all(torch.equal(v, new['model'][k]) for k, v in old['model'].items())
            previous[f'{seed}_{key}'] = dict(weights_equal=equal,
                old_best_epoch=old['best_epoch'], new_best_epoch=new['best_epoch'])
    (destination/'repro_previous_controls.json').write_text(json.dumps(previous, indent=2))
    paired = pd.concat(paired)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7), sharey=True)
    colors = ('#5a6a78', '#5a6a78', '#5a6a78', '#236a9f')
    for ax, (candidate, control) in zip(axes.flat, CONTRASTS):
        contrast = f'{candidate} minus {control}'
        for j, metric in enumerate(('macro_auroc', 'macro_ap')):
            selected = paired[(paired.contrast == contrast) & (paired.metric == metric)].sort_values('seed')
            pooled = joint[(joint.contrast == contrast) & (joint.metric == metric)]
            rows = pd.concat([selected, pooled], ignore_index=True)
            assert len(rows) == 4
            for i, row in rows.iterrows():
                y = i + (j-.5)*.2
                color = colors[i] if j == 0 else '#c37d2d'
                ax.hlines(y, row.ci95_low, row.ci95_high, color=color, linewidth=1.5)
                ax.plot(row.delta, y, 'o' if j == 0 else 's', color=color, markersize=4)
        ax.axvline(0, color='black', linewidth=.8, linestyle='--')
        ax.set(yticks=range(4), yticklabels=['seed 42 (reused)', 'seed 43', 'seed 44', 'seed + patient mean'],
               title=contrast.replace('_', '+'), xlabel='Paired difference (95% exploratory interval)')
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.grid(axis='x', alpha=.2)
    axes[0, 0].invert_yaxis()
    axes[0, 0].plot([], [], 'o', color='#5a6a78', label='Macro-AUROC')
    axes[0, 0].plot([], [], 's', color='#c37d2d', label='Macro-AP')
    fig.legend(*axes[0, 0].get_legend_handles_labels(), fontsize=9, loc='lower center', ncol=2, frameon=False)
    fig.suptitle('Residual heads: standalone vs. above EMA .99 | internal fold 8')
    fig.tight_layout(rect=(0, .045, 1, 1))
    fig.savefig(ROOT/'reports/figures/residual_ema_repro.png', dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(pd.DataFrame(summary).to_string(index=False))
    print(json.dumps(previous, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint-dir', type=Path, required=True)
    publish(parser.parse_args().checkpoint_dir.resolve())
