"""Audit the two independent normalization questions, never their combination."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import numpy as np
import pandas as pd
import torch
from ecg.beat.cache import ROOT, CLASSES, PEAK_FILE
from ecg.beat.preprocessing import build_dataloaders
from ecg.beat.check_alignment import predict
from ecg.beat.analysis import paired_deltas, robustness_bootstrap
from ecg.beat.evaluate import score_predictions
from experiments.active.encoder_depth.model import configure_precision
from experiments.active.global_architectures.analyze import read_prediction, ANCHOR, load_checkpoint
from experiments.active.global_architectures.data import verify_normalization
from experiments.active.normalization_context.model import MODELS, PROTOCOL, NormalizationModel, InputTransform
from experiments.active.normalization_context.run import TRAINING


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint-dir', type=Path, required=True)
    args = parser.parse_args()
    folder = args.checkpoint_dir.resolve()
    out = ROOT/'outputs/active/normalization_context'/folder.name
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    configure_precision()
    loaders, classes, manifest = build_dataloaders(ROOT/'data/ptb-xl/1.0.3', ROOT/'data/cache', validation_fold=8)
    normalization = json.loads((folder/'native_validation/run.json').read_text())['normalization']
    verify_normalization(loaders['train'].dataset.normalization, normalization)
    for loader in loaders.values():
        loader.dataset.normalization = normalization
    dataset = loaders['val'].dataset
    frame, y = dataset.frame, dataset.labels
    predictions, shifted, checks, states = {}, {}, [], {}
    rows = []
    for name in MODELS:
        path = folder/(name+'.pt')
        run = json.loads((folder/(name+'_validation')/'run.json').read_text())
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if run['checkpoint_sha256'] != digest:
            raise ValueError('Checkpoint digest differs')
        state = load_checkpoint(path)
        if state['protocol'] != PROTOCOL or state['training'] != TRAINING or state['classes'] != CLASSES or state['model_name'] != name:
            raise ValueError('Wrong normalization protocol')
        if state['normalization'] != dataset.normalization or state['qrs_manifest'] != manifest:
            raise ValueError('Wrong preprocessing or QRS')
        if hashlib.sha256((ROOT/'data/cache'/PEAK_FILE).read_bytes()).hexdigest() != state['qrs_cache_sha256']:
            raise ValueError('QRS hash differs')
        if state['best_epoch'] != int(np.argmin([h['val_loss'] for h in state['history']]))+1:
            raise ValueError('Wrong checkpoint selection')
        model = NormalizationModel(name).eval()
        model.load_state_dict(state['model'])
        dataset.raw_transform = InputTransform(name) if name == 'detrend' else None
        p, truth, ids, _ = predict(model, loaders['val'], 'cpu', name+' CPU replay')
        np.testing.assert_array_equal(ids, frame.index)
        np.testing.assert_array_equal(truth, y)
        saved = read_prediction(folder/(name+'_validation')/'validation_predictions.csv', frame, y)
        np.testing.assert_allclose(p, saved, rtol=0, atol=2e-5)
        for key, value in score_predictions(y, saved).items():
            np.testing.assert_allclose(value, run['validation'][key], rtol=0, atol=1e-7)
        checks.append(dict(model=name, checkpoint_sha256=digest, cpu_max_probability_error=float(np.abs(p-saved).max())))
        predictions[name], states[name] = saved, state
        shifted[name] = {o: read_prediction(folder/f'{name}_offset{o:+d}ms.csv', frame, y) for o in (-40, -20, 0, 20, 40)}
        rows.append(dict(model=name, parameters=state['parameters'], best_epoch=state['best_epoch'], epochs=len(state['history']),
                         training_seconds=state['training_seconds'], **score_predictions(y, saved)))
    if len({s['initial_state_sha256'] for s in states.values()}) != 1:
        raise ValueError('Unmatched initial tensors')
    anchor = load_checkpoint(ANCHOR.with_name(ANCHOR.name.removesuffix('_validation')+'.pt'))
    if anchor['initial_state_sha256'] != states['native']['initial_state_sha256']:
        raise ValueError('Native initialization differs from original A')
    anchor_info = dict(history_equal=anchor['history'] == states['native']['history'],
                       tensors_equal=all(torch.equal(v, states['native']['model'][k]) for k, v in anchor['model'].items()),
                       prediction_max_error=float(np.abs(read_prediction(ANCHOR/'validation_predictions.csv', frame, y)-predictions['native']).max()))
    contrasts = [('record', 'uniform'), ('detrend', 'native'), ('uniform', 'native'), ('record', 'native')]
    paired = paired_deltas(y, predictions, frame.patient_id.to_numpy(), repetitions=500, contrasts=contrasts)
    robust = []
    for candidate, reference in contrasts[:2]:
        result = robustness_bootstrap(y, dict(control=shifted[reference], multi=shifted[candidate]), frame.patient_id.to_numpy())
        result.insert(0, 'contrast', candidate+' minus '+reference)
        robust.append(result)
    stress_predictions = dict(predictions)
    stress_contrasts, interactions = [], {}
    for stress in ('gaussian_0.02mv', 'wander_0.05mv'):
        for name in MODELS:
            stress_predictions[name+'_'+stress] = read_prediction(folder/(name+'_'+stress+'.csv'), frame, y)
        for candidate, reference in contrasts[:2]:
            c, r = candidate+'_'+stress, reference+'_'+stress
            stress_contrasts.append((c, r))
            # Candidate drop minus reference drop; negative means less degradation.
            interactions[f'{candidate} minus {reference}: clean-to-{stress} drop'] = {candidate:1., c:-1., reference:-1., r:1.}
    stresses = paired_deltas(y, stress_predictions, frame.patient_id.to_numpy(), repetitions=500,
                            contrasts=stress_contrasts, interactions=interactions)
    outputs = {'comparison.csv':pd.DataFrame(rows), 'paired_deltas.csv':paired,
               'robustness_paired_deltas.csv':pd.concat(robust), 'stress_paired_deltas.csv':stresses}
    for filename, table in outputs.items():
        table.to_csv(out/filename, index=False)
    for filename in ('class_metrics.csv', 'stress_metrics.csv', 'alignment.csv'):
        (out/filename).write_bytes((folder/filename).read_bytes())
    (out/'verification.json').write_text(json.dumps(dict(checks=checks, anchor=anchor_info,
        protocol=PROTOCOL, ensemble_computed=False), indent=2), encoding='utf-8')
    tables = Path(__file__).parent/'tables'
    tables.mkdir(exist_ok=True)
    for path in out.iterdir():
        if path.is_file():
            (tables/path.name).write_bytes(path.read_bytes())
    print(pd.DataFrame(rows).to_string(index=False))
    print(paired.loc[paired.metric.isin(['macro_auroc', 'macro_ap'])].to_string(index=False))
    print('Original A control:', anchor_info)


if __name__ == '__main__':
    main()
