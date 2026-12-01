"""Common clean, fixed-offset and fixed-noise exports for one standalone model."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from ecg.beat.cache import CLASSES, PEAK_FILE
from ecg.beat.preprocessing import build_dataloaders, collate_records
from ecg.beat.check_alignment import predict as predict_beats
from ecg.beat.evaluate import score_predictions
from experiments.active.global_architectures.analyze import load_checkpoint, read_prediction
from experiments.active.global_architectures.data import prepare, loaders as global_loaders, Waveforms
from experiments.active.global_architectures.train import predict as predict_global, export_predictions
from experiments.active.normalization_context.model import InputTransform
from experiments.active.normalization_context.run import CorrectedShiftedValidation
from experiments.active.sampling_grid.data import build_grid_loaders, ShiftedGrid
from experiments.active.candidate_finalization.specs import make_model, PRECISION, PROTOCOL, NAMES, SEEDS


def evaluate_checkpoint(arm, checkpoint, output, data_dir, cache_dir, workers, device, include_stress=True):
    state = load_checkpoint(checkpoint)
    expected_name = 'bigru' if arm.startswith('bigru') else 'detrend' if arm == 'detrend' else NAMES[arm]
    if state['model_name'] != expected_name or state['seed'] not in SEEDS:
        raise ValueError('Checkpoint is not the requested candidate')
    if arm.startswith('bigru') and state['training']['dropout'] != (.4 if arm == 'bigru_dropout' else .2):
        raise ValueError('Wrong recurrent dropout version')
    if state['validation_split'] != 'fold8' or state['classes'] != CLASSES:
        raise ValueError('Only five-superclass development8 is allowed')
    if state['normalization']['fit_split'] != 'labeled_train_folds_1_to_7':
        raise ValueError('Wrong normalization fit population')
    model = make_model(arm).to(device).eval()
    model.load_state_dict(state['model'], strict=True)
    global_input = arm.startswith('bigru')
    if global_input:
        datasets, frame, y, cohort = prepare(data_dir, cache_dir, state['normalization'])
        for key, value in cohort.items():
            if state[key] != value:
                raise ValueError('Global cohort mismatch: '+key)
        base = datasets['val']
        clean_loader = global_loaders(datasets, workers, state['seed'])['val']
    else:
        builder = build_grid_loaders if arm == 'grid' else build_dataloaders
        options = dict(arm='interpolated') if arm == 'grid' else {}
        loaders, classes, manifest = builder(data_dir, cache_dir, batch_size=128, seed=state['seed'],
            num_workers=workers, validation_fold=8, normalization=state['normalization'], **options)
        if classes != state['classes'] or manifest != state['qrs_manifest'] or hashlib.sha256((Path(cache_dir)/PEAK_FILE).read_bytes()).hexdigest() != state['qrs_cache_sha256']:
            raise ValueError('Beat/QRS configuration mismatch')
        clean_loader, base = loaders['val'], loaders['val'].dataset
        if arm == 'detrend':
            base.raw_transform = InputTransform('detrend')
        frame, y = base.frame, base.labels
    def predict(loader, label):
        if global_input:
            truth, p, _ = predict_global(model, loader, device, label)
        else:
            p, truth, ids, _ = predict_beats(model, loader, device, label)
            np.testing.assert_array_equal(ids, frame.index)
        np.testing.assert_array_equal(truth, y)
        if not np.isfinite(p).all():
            raise ValueError('Non-finite validation output')
        return p
    p = predict(clean_loader, arm+' clean')
    saved = read_prediction(checkpoint.with_name(checkpoint.stem+'_validation')/'validation_predictions.csv', frame, y)
    np.testing.assert_allclose(p, saved, rtol=0, atol=2e-5)
    if not include_stress:
        return p, frame, y, state, float(np.abs(p-saved).max())
    output.mkdir(parents=True, exist_ok=True)
    export_predictions(output/'clean.csv', frame, y, p)
    rows = [dict(condition='clean', **score_predictions(y,p))]
    if not global_input:
        for offset in (-4,-2,0,2,4):
            ds = ShiftedGrid(base,offset) if arm == 'grid' else CorrectedShiftedValidation(base,offset)
            loader = DataLoader(ds,batch_size=128,num_workers=workers,collate_fn=collate_records,pin_memory=True)
            shifted = predict(loader, f'{arm} offset{offset*10:+d}ms')
            name = f'offset{offset*10:+d}ms'
            export_predictions(output/(name+'.csv'), frame, y, shifted)
            rows.append(dict(condition=name, **score_predictions(y,shifted)))
    for stress in ('gaussian_0.02mv','wander_0.05mv'):
        transform = InputTransform(arm, stress)
        if global_input:
            ds = Waveforms(base.signals,base.indices,base.labels,base.ids,base.normalization,transform)
            loader = DataLoader(ds,batch_size=128,num_workers=workers,pin_memory=True)
        else:
            base.raw_transform = transform
            loader = DataLoader(base,batch_size=128,num_workers=workers,collate_fn=collate_records,pin_memory=True)
        stressed = predict(loader,arm+' '+stress)
        export_predictions(output/(stress+'.csv'),frame,y,stressed)
        rows.append(dict(condition=stress, **score_predictions(y,stressed)))
    info = dict(arm=arm,seed=state['seed'],protocol=PROTOCOL,precision=PRECISION,
                checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                clean_replay_max_error=float(np.abs(p-saved).max()),normalization=state['normalization'],
                metrics=rows,parameters=sum(v.numel() for v in model.parameters()))
    (output/'audit.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    return info
