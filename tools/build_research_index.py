"""Index saved evidence and draw a report overview; no inference or training."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def build_index():
    ensemble_entries = {}
    for name in ('study.json', 'ensemble.json'):
        for path in (ROOT/'checkpoints/active/ensemble_selection').glob('*/'+name):
            manifest = read_json(path)
            if manifest['test_used']:
                raise ValueError(f'Unexpected test use: {path}')
            for entry in manifest['entries']:
                train, evaluation = entry['train_folds'], entry['evaluation_folds']
                if not set(train+evaluation)<=set(range(1,10)) or set(train)&set(evaluation):
                    raise ValueError(f'Invalid ensemble cohort: {path}')
                if name == 'ensemble.json':
                    if train != list(range(1,10)) or evaluation:
                        raise ValueError(f'Wrong final training population: {path}')
                    split = 'train1-9 / no heldout score'
                else:
                    split = entry['stage']+' fold'+','.join(map(str,evaluation))
                ensemble_entries[path.parent/entry['checkpoint']] = (entry, path, split)
    candidate_audits = {}
    for path in (ROOT/'checkpoints/active/candidate_finalization').glob('*/study.json'):
        study = read_json(path)
        if study.get('completed_new_fits') != 21 or len(study['entries']) != 33:
            raise ValueError(f'Incomplete candidate study: {path}')
        for entry in study['entries']:
            audit_path = path.parent/entry['audit']/'audit.json'
            audit = read_json(audit_path)
            if audit['checkpoint_sha256'] != entry['checkpoint_sha256'] or audit['seed'] != entry['seed'] or audit['arm'] != entry['arm']:
                raise ValueError(f'Candidate audit mismatch: {audit_path}')
            candidate_audits[path.parent/entry['checkpoint']] = (audit, audit_path)
    baseline = {}
    for cohort in ('record_zscore', 'train_rms'):
        path = ROOT / 'outputs/reference/baselines' / cohort / 'summary.json'
        summary = read_json(path)
        for model, info in summary['checkpoint_provenance'].items():
            baseline[info['file']] = (model, info, summary['metrics'][model], path)
    rows = []
    for path in sorted((ROOT / 'checkpoints').rglob('*.pt')):
        row = dict(checkpoint=path.relative_to(ROOT).as_posix(),
                   status=path.relative_to(ROOT / 'checkpoints').parts[0],
                   model=path.stem, seed='', split='', macro_auroc='', macro_ap='',
                   fmax='', worst_offset_auroc='', evidence='',
                   sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        run_path = path.with_name(path.stem + '_validation') / 'run.json'
        if path in ensemble_entries:
            entry, manifest_path, split = ensemble_entries[path]
            if entry['checkpoint_sha256'] != row['sha256']:
                raise ValueError(f'Ensemble checkpoint differs: {path}')
            row.update(model='ensemble component / '+entry['arm'],seed=entry['seed'],split=split,
                       evidence=manifest_path.relative_to(ROOT).as_posix())
            # A combined-model score is not a score of any individual component.
        elif path in candidate_audits:
            audit, audit_path = candidate_audits[path]
            if audit['checkpoint_sha256'] != row['sha256']:
                raise ValueError(f'Candidate checkpoint differs: {path}')
            clean = next(r for r in audit['metrics'] if r['condition'] == 'clean')
            shifted = [r for r in audit['metrics'] if r['condition'].startswith('offset')]
            row.update(model='candidate / '+audit['arm'],seed=audit['seed'],split='fold8',
                       evidence=audit_path.relative_to(ROOT).as_posix(),
                       **{k:clean[k] for k in ('macro_auroc','macro_ap','fmax')})
            if shifted:
                if {r['condition'] for r in shifted} != {'offset-40ms','offset-20ms','offset+0ms','offset+20ms','offset+40ms'}:
                    raise ValueError(f'Incomplete candidate offset audit: {path}')
                row['worst_offset_auroc'] = min(r['macro_auroc'] for r in shifted)
        elif run_path.exists():
            run = read_json(run_path)
            row.update(model=run['model_name'], seed=run['seed'], split=run.get('validation_split','fold9'),
                       evidence=run_path.relative_to(ROOT).as_posix())
            if run.get('family')=='selection':
                row.update(model=run['model_name']+' / '+run['selector']+' selection',split='fold8 (selection7)')
            row.update({k: run['validation'][k] for k in ('macro_auroc', 'macro_ap', 'fmax')})
            alignment = path.with_name(path.stem + '_alignment')
            if alignment.exists() and run.get('family')=='selection':
                audit_dir=ROOT/'experiments/active/checkpoint_selection/tables'
                if run['seed']!=42:audit_dir=audit_dir/f'seed{run["seed"]}'
                verification=audit_dir/'verification.json'
                # Selection exports have a separate CPU replay audit, rather than alignment/summary.json.
                if verification.exists():
                    checks={r['selector']:r for r in read_json(verification)['checks']}
                    if checks[run['selector']]['checkpoint_sha256']!=row['sha256']:
                        raise ValueError(f'Selection audit refers to different weights: {path}')
                    with (alignment/'comparison.csv').open(encoding='utf-8',newline='') as f:
                        row['worst_offset_auroc']=min(float(r['macro_auroc']) for r in csv.DictReader(f))
            elif alignment.exists():
                summary = read_json(alignment / 'summary.json')
                if summary['checkpoint_sha256'] != row['sha256']:
                    raise ValueError(f'Alignment refers to different weights: {path}')
                with (alignment / 'comparison.csv').open(encoding='utf-8', newline='') as f:
                    matched = [r for r in csv.DictReader(f) if r['condition'] == 'matched_tokens']
                row['worst_offset_auroc'] = min(float(r['macro_auroc']) for r in matched)
            elif run.get('family') == 'normalization_context':
                if run['checkpoint_sha256'] != row['sha256']:
                    raise ValueError(f'Normalization run refers to different weights: {path}')
                if (path.parent / 'alignment.csv').exists():
                    with (path.parent / 'alignment.csv').open(encoding='utf-8', newline='') as f:
                        matched = [r for r in csv.DictReader(f) if r['model'] == run['model_name']]
                    if {int(r['offset_ms']) for r in matched} != {-40, -20, 0, 20, 40}:
                        raise ValueError(f'Incomplete offset audit: {path}')
                    row['worst_offset_auroc'] = min(float(r['macro_auroc']) for r in matched)
        elif path.parent.parent.name=='external_adaptation' and (path.parent/'run.json').exists():
            run=read_json(path.parent/'run.json')
            check=next(r for r in run['checks'] if r['model']==path.stem)
            if check['checkpoint_sha256']!=row['sha256']:raise ValueError('Adaptation checkpoint hash differs')
            with (path.parent/'comparison.csv').open(newline='') as f:
                result=next(r for r in csv.DictReader(f) if r['model']==path.stem)
            row.update(model='STMEM '+path.stem,seed=run['settings']['seed'],split=run['split'],
                       evidence=(path.parent/'run.json').relative_to(ROOT).as_posix())
            row.update({k:float(result[k]) for k in ('macro_auroc','macro_ap','fmax')})
        elif path.name in baseline:
            model, info, metrics, source = baseline[path.name]
            if info['sha256'] != row['sha256']:
                raise ValueError(f'Baseline evidence refers to different weights: {path}')
            row.update(model=model, seed=info['seed'], split='fold9',
                       macro_auroc=metrics['macro_auroc'], macro_ap=metrics['macro_auprc_ap'],
                       fmax=metrics['fmax'], evidence=source.relative_to(ROOT).as_posix())
        rows.append(row)
    # External probes store five affine heads in NPZ; the pinned base encoder is shared.
    for path in sorted((ROOT/'checkpoints/active/external_pretraining').glob('*/*_head.npz')):
        run=read_json(path.parent/'run.json');name=path.stem.removesuffix('_head')
        check=next(r for r in run['checks'] if r['model']==name);digest=hashlib.sha256(path.read_bytes()).hexdigest()
        if check['head_sha256']!=digest:raise ValueError('External head hash differs')
        with (path.parent/'comparison.csv').open(newline='') as f:
            result=next(r for r in csv.DictReader(f) if r['model']==name)
        rows.append(dict(checkpoint=path.relative_to(ROOT).as_posix(),status='active',model='STMEM frozen '+name,
                         seed=run['seed'],split=run['split'],macro_auroc=float(result['macro_auroc']),
                         macro_ap=float(result['macro_ap']),fmax=float(result['fmax']),worst_offset_auroc='',
                         evidence=(path.parent/'run.json').relative_to(ROOT).as_posix(),sha256=digest))
    out = ROOT / 'reports'
    with (out / 'checkpoints.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    lines = ['# Checkpoint catalog', '',
             'Generated by `python tools/build_research_index.py`. Paths are relative to the repository.',
             'Metrics use the indicated validation fold and seed. Fold 8 is internal development; do not rank it against fold 9. Fmax is sample-centric and validation-tuned. Reused seed42 bundles have the same weight hashes and do not represent new training.',
             'Blank metrics mean no comparable evidence was indexed. Archive controls remain useful evidence.', '',
             'External ST-MEM heads/adapted blocks require the pinned original encoder; their NPZ/PT files are not standalone full encoders. Their centered nine-second evaluation has no QRS-offset metric.', '',
             'Full-record CNN/BiGRU and STFT models do not use QRS tokens. Their blank offset score means not applicable, not zero degradation or a robustness win.', '',
             'Candidate-finalization entries include reused references and exact A-control repetitions. They are audit records, not 33 independent improvements or 33 selected candidates; the frozen shortlist defines their roles.', '',
             'Ensemble OOF/confirmation/final entries identify component weights and training provenance. Combined scores belong to the frozen ensemble, not individual components. All1-9 final weights have no heldout score; fold9 confirmation scores apply only to the earlier train1-8 weights and combiner.', '',
             '| Checkpoint | Split | Seed | AUROC | AP | Fmax | Worst offset AUROC | Evidence |',
             '| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |']
    for row in rows:
        values = [f'{row[k]:.6f}' if row[k] != '' else '—'
                  for k in ('macro_auroc', 'macro_ap', 'fmax', 'worst_offset_auroc')]
        label = row['checkpoint'].removeprefix('checkpoints/').removesuffix('.pt')
        evidence = f"[metrics](../{row['evidence']})" if row['evidence'] else 'No classifier metrics indexed'
        lines.append(f"| [{label}](../{row['checkpoint']}) | {row['split']} | {row['seed']} | " + ' | '.join(values) + f' | {evidence} |')
    (out / 'CHECKPOINTS.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    plot_overview(rows, out)
    print(f'Indexed {len(rows)} checkpoint files; no inference or training performed.')


def plot_overview(rows, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    selections = [
        ('reference/baselines/record_zscore/cnn_superdiag5_100hz.pt', 'CNN / record z-score'),
        ('reference/baselines/train_rms/cnn_superdiag5_100hz_train-rms-v1.pt', 'CNN / train RMS'),
        ('reference/baselines/train_rms/ae_tf_superdiag5_100hz_mixup0.2_train-rms-v1.pt', 'Transformer / train RMS'),
        ('reference/beat_models/a_beat-mean-jitter_qrs-v1_seed42.pt', 'Beat mean + jitter'),
        ('reference/beat_models/a_beat-class-attention-jitter_qrs-v1_seed42.pt', 'Class attention + jitter'),
        ('reference/crop_consistency/consistency_beat-two-view-control_qrs-v1_seed42.pt', 'Two-view control'),
        ('reference/crop_consistency/consistency_beat-two-view-js_qrs-v1_seed42.pt', 'Two-view + JS'),
    ]
    index = {r['checkpoint']: r for r in rows}
    chosen = [index['checkpoints/' + path] for path, _ in selections]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={'width_ratios': [1.3, 1]})
    for i, (row, (_, label)) in enumerate(zip(chosen, selections)):
        axes[0].plot(row['macro_auroc'], i, 'o', color='#245c86')
        axes[0].annotate(f"{row['macro_auroc']:.4f}", (row['macro_auroc'], i), xytext=(5, 0),
                         textcoords='offset points', va='center', fontsize=8)
        if row['worst_offset_auroc'] != '':
            axes[1].plot([row['worst_offset_auroc'], row['macro_auroc']], [i, i], color='#b2bdc5')
            axes[1].plot(row['macro_auroc'], i, 'o', color='#245c86')
            axes[1].plot(row['worst_offset_auroc'], i, 's', color='#c56734')
    axes[0].set_yticks(range(len(selections)), [label for _, label in selections])
    axes[1].set_yticks(range(len(selections)), [''] * len(selections))
    axes[0].set_title('Original crop: macro-AUROC')
    axes[0].set_xlim(.89, .939)
    axes[1].set_title('Original crop vs. worst matched shift')
    axes[1].set_xlim(.905, .937)
    for ax in axes:
        ax.set_ylim(len(selections) - .5, -.5)
        ax.grid(axis='x', alpha=.2)
        ax.set_xlabel('Validation macro-AUROC')
    axes[1].plot([], [], 'o', color='#245c86', label='Original crop')
    axes[1].plot([], [], 's', color='#c56734', label='Worst: 0 / +/-20 / +/-40 ms')
    axes[1].legend(loc='upper left', fontsize=8)
    fig.suptitle('PTB-XL: saved fold-9 evidence, seed 42 (not a test-set ranking)', fontsize=11)
    fig.tight_layout()
    (out / 'figures').mkdir(exist_ok=True)
    fig.savefig(out / 'figures/research_overview.png', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    build_index()
