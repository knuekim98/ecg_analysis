"""Evaluate the two frozen 8/1/1 candidates on PTB-XL fold 10."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from ecg.beat.cache import CLASSES, PEAK_FILE, ROOT, peak_manifest, read_metadata

DATA = ROOT / 'data/ptb-xl/1.0.3'
CACHE = ROOT / 'data/cache'
SOURCE = ROOT / 'checkpoints/active/ensemble_selection/20261201T150024Z'
OUT = ROOT / 'outputs/active/ensemble_selection/fold10'
TEST_QRS = OUT / 'qrs500_fold10.json'
TRAIN = list(range(1, 9))
SEEDS = [42, 43, 44]
EPOCHS = {'ema': 23, 'bigru': 9, 'grid': 19}
RECIPES = {'ema_bigru_grid': list(EPOCHS), 'ema_only': ['ema']}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def id_sha(frame):
    return hashlib.sha256(frame.index.to_numpy(dtype='<i8').tobytes()).hexdigest()


def prepare_qrs():
    from tools.prepare_qrs_cache import process_record, save_partial, wfdb

    OUT.mkdir(parents=True, exist_ok=True)
    metadata, frame, _ = read_metadata(DATA, folds=[10])
    reference = json.loads((CACHE / PEAK_FILE).read_bytes())
    if wfdb.__version__ != reference['wfdb_version']:
        raise ValueError('Use the same WFDB version as the development QRS cache')
    jobs = [(i, str(DATA / name)) for i, name in frame.filename_hr.items()]
    with ProcessPoolExecutor(max_workers=4) as pool:
        records = dict(tqdm(pool.map(process_record, jobs, chunksize=8),
                            total=len(jobs), desc='Fold 10 QRS from 500 Hz'))
    missing = [key for key, value in records.items() if value['source'] == 'detector_error']
    if missing:
        raise ValueError(f'Check detector failures for ECG IDs: {missing[:10]}')
    save_partial(TEST_QRS, dict(manifest=peak_manifest(metadata, frame),
                               wfdb_version=wfdb.__version__, records=records))


def average_candidates(arrays):
    return {name: np.mean([np.stack([arrays[arm, seed] for arm in arms], axis=1)
                            .mean(axis=1, dtype=np.float64) for seed in SEEDS], axis=0)
            for name, arms in RECIPES.items()}


def benchmark():
    import torch
    from torch.utils.data import DataLoader
    from ecg.baseline.cache_utils import load_signal_cache
    from ecg.baseline.normalization import fit_train_rms
    from ecg.beat.cache import load_peak_cache
    from ecg.beat.preprocessing import BeatDataset, collate_records
    from experiments.active.candidate_finalization.specs import make_model
    from experiments.active.encoder_depth.model import PRECISION, configure_precision
    from experiments.active.ensemble_selection.metrics import sample_fmax, threshold_metrics, thresholds
    from experiments.active.ensemble_selection.screen import metrics
    from experiments.active.ensemble_selection.train import predict
    from experiments.active.global_architectures.analyze import load_checkpoint, read_prediction
    from experiments.active.global_architectures.data import Waveforms
    from experiments.active.sampling_grid.data import GridDataset

    torch.set_num_threads(4)
    configure_precision()
    torch.use_deterministic_algorithms(True)
    if (OUT / 'summary.json').exists():
        raise FileExistsError('Fold 10 summary already exists')
    study = json.loads((SOURCE / 'study.json').read_bytes())
    if (SOURCE / 'exit_code.txt').read_text().strip() != '0' or study['test_used']:
        raise ValueError('Use completed development-only source weights')
    metadata, development, labels = read_metadata(DATA)
    train = development.loc[development.strat_fold.isin(TRAIN)]
    val_mask = development.strat_fold.eq(9).to_numpy()
    val, y_val = development.loc[val_mask], labels[val_mask]
    signals = load_signal_cache(metadata, 100, CACHE)
    norm = fit_train_rms(signals, metadata.index.get_indexer(train.index),
                         'ensemble_train_folds_1,2,3,4,5,6,7,8')
    entries = {(entry['arm'], entry['seed']): entry for entry in study['entries']
               if entry['stage'] == 'confirmation' and entry['arm'] in EPOCHS}
    audits = {(entry['arm'], entry['seed']): entry for entry in json.loads(
        (Path(__file__).parent / 'tables/confirmation_audit.json').read_bytes())}
    expected = {(arm, seed) for arm in EPOCHS for seed in SEEDS}
    if set(entries) != expected:
        raise ValueError('Missing frozen train 1–8 weights')
    states, val_arrays, hashes = {}, {}, {}
    qrs_sha = sha(CACHE / PEAK_FILE)
    for (arm, seed), entry in entries.items():
        path = SOURCE / entry['checkpoint']
        digest = sha(path)
        if digest != entry['checkpoint_sha256'] or digest != audits[arm, seed]['sha256']:
            raise ValueError(f'Wrong checkpoint bytes: {path}')
        state = load_checkpoint(path)
        expected_fields = dict(arm=arm, seed=seed, classes=CLASSES, epochs=EPOCHS[arm],
                               train_folds=TRAIN, evaluation_folds=[9], precision=PRECISION,
                               train_ids_sha256=id_sha(train), evaluation_ids_sha256=id_sha(val),
                               qrs_cache_sha256=qrs_sha, n_train=len(train), n_evaluation=len(val))
        if any(state[key] != value for key, value in expected_fields.items()):
            raise ValueError(f'Wrong training provenance: {path}')
        for key in ('method', 'fit_split'):
            if state['normalization'][key] != norm[key]:
                raise ValueError('Wrong normalization scope')
        np.testing.assert_allclose(state['normalization']['scale_mv'], norm['scale_mv'], rtol=1e-12, atol=0)
        states[arm, seed] = state
        val_arrays[arm, seed] = read_prediction(path.with_name(arm + '_predictions.csv'), val, y_val)
        hashes[entry['checkpoint']] = digest

    # Freeze thresholds on fold 9 before opening fold 10 labels or making test predictions.
    val_predictions = average_candidates(val_arrays)
    cuts = {name: thresholds(y_val, p) for name, p in val_predictions.items()}
    (OUT / 'fold9_thresholds.json').write_text(json.dumps(cuts, indent=2), encoding='utf-8')
    _, test, y = read_metadata(DATA, folds=[10])
    if any(set(a.patient_id) & set(b.patient_id) for a, b in ((train, val), (train, test), (val, test))):
        raise ValueError('Patient overlap between training, validation and test')
    indices = metadata.index.get_indexer(test.index)
    if not test.index.is_unique or (indices < 0).any() or not test.strat_fold.eq(10).all():
        raise ValueError('Wrong test cohort')
    peaks = load_peak_cache(TEST_QRS, metadata, test)
    arrays = {}
    for arm in EPOCHS:
        scale = states[arm, SEEDS[0]]['normalization']
        if arm == 'bigru':
            dataset = Waveforms(signals, indices, y, test.index.to_numpy(), scale)
        else:
            cls = GridDataset if arm == 'grid' else BeatDataset
            dataset = cls(test, y, indices, signals.filename, peaks['records'], scale)
            if arm == 'grid':
                dataset.arm = 'interpolated'
        loader = DataLoader(dataset, batch_size=128, shuffle=False,
                            collate_fn=None if arm == 'bigru' else collate_records)
        for seed in SEEDS:
            state = states[arm, seed]
            if state['normalization'] != scale:
                raise ValueError('RMS differs across seeds')
            model = make_model(arm).eval()
            model.load_state_dict(state['model'])
            arrays[arm, seed], _ = predict(model, arm, loader, test, y, torch.device('cpu'),
                                           f'Fold 10 {arm} seed {seed}')

    predictions = average_candidates(arrays)
    rows = [dict(candidate=name, forwards=len(RECIPES[name]) * len(SEEDS),
                 **metrics(y, p), **sample_fmax(y, p), **threshold_metrics(y, p, cuts[name]))
            for name, p in predictions.items()]
    np.savez_compressed(OUT / 'predictions.npz', ecg_id=test.index.to_numpy(),
                        patient_id=test.patient_id.to_numpy(), y=y, **predictions,
                        **{f'{arm}_{seed}': p for (arm, seed), p in arrays.items()})
    summary = dict(source_bundle=SOURCE.relative_to(ROOT).as_posix(), source_commit=study['git_commit'],
                   checkpoints=hashes, train_folds=TRAIN, validation_fold=9, test_fold=10,
                   seeds=SEEDS, recipes=RECIPES, epochs=EPOCHS, classes=CLASSES,
                   n_train=len(train), n_validation=len(val), n_test=len(test), test_patients=test.patient_id.nunique(),
                   test_support=dict(zip(CLASSES, y.sum(axis=0).astype(int).tolist())), test_ids_sha256=id_sha(test),
                   train_rms=norm, qrs_version=peaks['wfdb_version'], test_qrs_sha256=sha(TEST_QRS),
                   qrs_sources=dict(Counter(r['source'] for r in peaks['records'].values())),
                   no_complete_beats=sum(r['n_complete'] == 0 for r in peaks['records'].values()),
                   torch=str(torch.__version__), validation_thresholds=cuts, metrics=rows)
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(pd.DataFrame(rows)[['candidate', 'macro_auroc', 'macro_ap', 'fmax', 'micro_f1', 'macro_f1']].to_string(index=False))


def intervals():
    from sklearn.metrics import average_precision_score, roc_auc_score
    from experiments.active.ensemble_selection.metrics import sample_fmax

    summary = json.loads((OUT / 'summary.json').read_bytes())
    with np.load(OUT / 'predictions.npz') as data:
        y, patients = data['y'], data['patient_id']
        ensemble, ema = (data[name] for name in RECIPES)
    _, groups = np.unique(patients, return_inverse=True)
    members = [np.flatnonzero(groups == group) for group in range(groups.max() + 1)]
    metric_names = ('macro_auroc', 'macro_ap', 'fmax')

    def scores(truth, p):
        return [roc_auc_score(truth, p, average='macro'),
                average_precision_score(truth, p, average='macro'), sample_fmax(truth, p)['fmax']]

    rng = np.random.default_rng(42)
    samples = []
    for _ in tqdm(range(1000), desc='Fold 10 paired patient bootstrap'):
        ix = np.concatenate([members[group] for group in rng.integers(0, len(members), len(members))])
        if ((y[ix].sum(axis=0) == 0) | (y[ix].sum(axis=0) == len(ix))).any():
            continue
        samples.append([scores(y[ix], p[ix]) for p in (ensemble, ema)])
    if len(samples) != 1000:
        raise ValueError('Unexpected degenerate bootstrap draw for the five-superclass cohort')
    samples = np.asarray(samples)
    draws = [samples[:, 0], samples[:, 1], samples[:, 0] - samples[:, 1]]
    point = [np.array([row[key] for key in metric_names]) for row in summary['metrics']]
    rows = []
    for name, draw, estimate in zip([*RECIPES, 'ensemble_minus_ema'], draws, [*point, point[0] - point[1]]):
        lower, upper = np.quantile(draw, [.025, .975], axis=0)
        rows.extend(dict(candidate=name, metric=key, estimate=value, ci95_low=low, ci95_high=high)
                    for key, value, low, high in zip(metric_names, estimate, lower, upper))
    result = pd.DataFrame(rows)
    result.to_csv(OUT / 'patient_bootstrap.csv', index=False)
    print(result.to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    stages = {'prepare-qrs': prepare_qrs, 'evaluate': benchmark, 'intervals': intervals}
    parser.add_argument('stage', choices=stages)
    stages[parser.parse_args().stage]()
