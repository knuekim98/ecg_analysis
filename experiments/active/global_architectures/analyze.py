"""Replay every standalone model and compare predeclared, BCE-selected arms."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import numpy as np
import pandas as pd
import torch
from ecg.beat.cache import ROOT, CLASSES
from ecg.beat.analysis import paired_deltas
from ecg.beat.evaluate import score_predictions
from experiments.active.encoder_depth.model import configure_precision
from experiments.active.global_architectures.data import prepare, loaders
from experiments.active.global_architectures.model import MODELS, LEARNING_RATES, make_model, arm_name, PROTOCOL
from experiments.active.global_architectures.train import TRAINING, predict

ANCHOR = ROOT / 'checkpoints/active/pooling_shrinkage/20261201T062423Z/pool_beat-pool-control_qrs-v1_seed42_validation'


def load_checkpoint(path):
    """Own fetched/hash-verified checkpoints; also support the local PyTorch 1.12 CPU env."""
    options = {'weights_only':True} if 'weights_only' in inspect.signature(torch.load).parameters else {}
    return torch.load(path, map_location='cpu', **options)


def read_prediction(path, frame, y):
    pred = pd.read_csv(path).set_index('ecg_id')
    if not pred.index.is_unique or set(pred.index) != set(frame.index):
        raise ValueError('Prediction IDs differ from complete labeled fold8')
    pred = pred.loc[frame.index]
    np.testing.assert_array_equal(pred[['true_' + c for c in CLASSES]], y)
    if 'patient_id' in pred:
        np.testing.assert_array_equal(pred.patient_id, frame.patient_id)
    p = pred[['p_' + c for c in CLASSES]].to_numpy()
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError('Invalid probabilities')
    return p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint-dir', type=Path, required=True)
    args = parser.parse_args()
    folder = args.checkpoint_dir.resolve()
    environment = json.loads((folder/'environment.json').read_text())
    datasets, frame, y, cohort = prepare(ROOT/'data/ptb-xl/1.0.3', ROOT/'data/cache', environment['normalization'])
    out = ROOT/'outputs/active/global_architectures'/folder.name
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    configure_precision()
    loader = loaders(datasets, 0)['val']
    exported, checks, rows, runs = {}, [], [], {}
    for name in MODELS:
        for lr in LEARNING_RATES:
            arm = arm_name(name, lr)
            checkpoint = folder/(arm+'.pt')
            run = json.loads((folder/(arm+'_validation')/'run.json').read_text())
            digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            if run['checkpoint_sha256'] != digest:
                raise ValueError('Checkpoint digest differs')
            state = load_checkpoint(checkpoint)
            if state['protocol'] != PROTOCOL or state['training'] != TRAINING or state['model_name'] != name or state['learning_rate'] != lr:
                raise ValueError('Unexpected architecture/training recipe')
            for key, value in cohort.items():
                if state[key] != value or run[key] != value:
                    raise ValueError('Cohort/preprocessing mismatch: '+key)
            losses = np.array([h['val_loss'] for h in state['history']])
            if state['best_epoch'] != int(losses.argmin())+1:
                raise ValueError('Checkpoint was not selected by minimum BCE')
            model = make_model(name).eval()
            model.load_state_dict(state['model'], strict=True)
            p = read_prediction(folder/(arm+'_validation')/'validation_predictions.csv', frame, y)
            truth, replay, loss = predict(model, loader, torch.device('cpu'), arm+' CPU replay')
            np.testing.assert_array_equal(truth, y)
            np.testing.assert_allclose(replay, p, rtol=0, atol=2e-5)
            np.testing.assert_allclose(loss, losses.min(), rtol=0, atol=2e-6)
            scores = score_predictions(y, p)
            for key, value in scores.items():
                np.testing.assert_allclose(value, run['validation'][key], rtol=0, atol=1e-7)
            exported[arm], runs[arm] = p, run
            checks.append(dict(arm=arm, checkpoint_sha256=digest, cpu_max_probability_error=float(np.abs(replay-p).max())))
            rows.append(dict(arm=arm, model=name, lr=lr, best_val_bce=float(losses.min()),
                             parameters=state['parameters'], best_epoch=state['best_epoch'],
                             epochs=len(losses), training_seconds=state['training_seconds'], **scores))
    for lr in LEARNING_RATES:
        a, b = (runs[arm_name(name, lr)] for name in ('cnn', 'bigru'))
        for field in ('initial_stem_sha256', 'initial_head_sha256'):
            if a[field] != b[field]:
                raise ValueError('CNN/GRU shared initialization differs')
    table = pd.DataFrame(rows)
    selected = table.loc[table.groupby('model', sort=False).best_val_bce.idxmin()].copy()
    recorded = pd.read_csv(folder/'selected_by_bce.csv')
    if selected.arm.tolist() != recorded.arm.tolist():
        raise ValueError('LR selector mismatch')
    predictions = {r.model: exported[r.arm] for r in selected.itertuples()}
    anchor_run = json.loads((ANCHOR/'run.json').read_text())
    if anchor_run['validation_split'] != 'fold8' or anchor_run['normalization'] != cohort['normalization']:
        raise ValueError('A reference split/scaling differs')
    predictions['A_JS'] = read_prediction(ANCHOR/'validation_predictions.csv', frame, y)
    contrasts = [('bigru', 'cnn'), ('stft-power', 'cnn'), ('stft-complex', 'cnn'),
                 ('stft-complex', 'stft-power'), *[(n, 'A_JS') for n in MODELS]]
    paired = paired_deltas(y, predictions, frame.patient_id.to_numpy(), repetitions=500, contrasts=contrasts)
    # Fixed-LR recurrent contrasts remain visible despite the BCE-based LR selection.
    lr_pairs = [(arm_name('bigru', lr), arm_name('cnn', lr)) for lr in LEARNING_RATES]
    fixed = paired_deltas(y, {k: v for k, v in exported.items() if any(k in pair for pair in lr_pairs)},
                          frame.patient_id.to_numpy(), repetitions=500, contrasts=lr_pairs)
    overlap = []
    anchor = predictions['A_JS']
    for name, p in predictions.items():
        if name == 'A_JS':
            continue
        for c, label in enumerate(CLASSES):
            right_a, right_b = (anchor[:, c]>=.5)==y[:, c], (p[:, c]>=.5)==y[:, c]
            overlap.append(dict(model=name, diagnostic=label,
                                residual_correlation=np.corrcoef(anchor[:, c]-y[:, c], p[:, c]-y[:, c])[0, 1],
                                A_only_correct=int((right_a & ~right_b).sum()),
                                candidate_only_correct=int((~right_a & right_b).sum()),
                                both_wrong=int((~right_a & ~right_b).sum())))
    for name, data in (('comparison.csv', table), ('selected_by_bce.csv', selected),
                       ('paired_deltas.csv', paired), ('fixed_lr_deltas.csv', fixed),
                       ('error_overlap_with_A.csv', pd.DataFrame(overlap))):
        data.to_csv(out/name, index=False)
    for filename in ('class_metrics.csv', 'stress_metrics.csv'):
        (out/filename).write_bytes((folder/filename).read_bytes())
    verification = dict(protocol=PROTOCOL, checks=checks, cohort=cohort,
                        reference=str(ANCHOR.relative_to(ROOT)), ensemble_computed=False)
    (out/'verification.json').write_text(json.dumps(verification, indent=2), encoding='utf-8')
    tables = Path(__file__).parent/'tables'
    tables.mkdir(exist_ok=True)
    for path in out.iterdir():
        if path.is_file():
            (tables/path.name).write_bytes(path.read_bytes())
    print(selected[['model', 'lr', 'macro_auroc', 'macro_ap', 'fmax']].to_string(index=False))
    print(paired.loc[paired.metric.isin(['macro_auroc', 'macro_ap'])].to_string(index=False))
    print('Verified:', out)


if __name__ == '__main__':
    main()
