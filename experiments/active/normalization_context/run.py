"""Four independent arms sharing A's original JS training budget."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from ecg.beat.cache import CLASSES, PEAK_FILE
from ecg.beat.preprocessing import build_dataloaders, collate_records
from ecg.beat.train import epoch_loss
from ecg.beat.check_alignment import ShiftedValidation, shifted_windows, predict
from ecg.beat.evaluate import score_predictions
from ecg.beat.analysis import binary_scores
from experiments.active.encoder_depth.model import configure_precision, PRECISION
from experiments.active.global_architectures.train import state_hash, export_predictions
from experiments.active.normalization_context.model import MODELS, PROTOCOL, NormalizationModel, InputTransform

TRAINING = dict(lr=3e-4, weight_decay=.01, batch_size=128, seed=42, max_epochs=40, patience=5,
                consistency_weight=1., validation_fold=8, train_folds=list(range(1, 8)),
                precision=PRECISION, selection='minimum_unweighted_validation_BCE')


class CorrectedShiftedValidation(ShiftedValidation):
    def __getitem__(self, index):
        row = self.base[index]
        raw = self.base.signals[self.base.signal_indices[index]]
        if self.base.raw_transform is not None:
            raw = self.base.raw_transform(raw, row['ecg_id'])
        peaks = self.base.records[str(row['ecg_id'])]['qrs500']
        beats, timing = shifted_windows(raw, peaks, self.base.normalization['scale_mv'], self.offset)
        return {**row, 'beats': torch.from_numpy(beats), 'timing': torch.from_numpy(timing)}


def fit(name, args, seed=42):
    configure_precision()
    loaders, classes, manifest = build_dataloaders(args.data_dir, args.cache_dir, batch_size=128,
        seed=seed, num_workers=args.num_workers, paired_train=True, validation_fold=8)
    if name == 'detrend':
        for loader in loaders.values():
            loader.dataset.raw_transform = InputTransform(name)
    model = NormalizationModel(name).cuda()
    initial = state_hash(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=.01)
    criterion = torch.nn.BCEWithLogitsLoss()
    best, stale, history = float('inf'), 0, []
    started = time.perf_counter()
    for epoch in range(1, 41):
        components = {}
        with tqdm(total=len(loaders['train'])+len(loaders['val']), desc=f'{name} {epoch}/40', mininterval=1, leave=False) as progress:
            train_loss = epoch_loss(model, loaders['train'], 'cuda', criterion, optimizer, progress,
                                    metric_name='train', consistency_weight=1., components=components)
            val_loss = epoch_loss(model, loaders['val'], 'cuda', criterion, progress=progress)
        history.append(dict(epoch=epoch, train_loss=train_loss, val_loss=val_loss, **components))
        if val_loss < best:
            best, best_epoch, stale = val_loss, epoch, 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
        print(f'{name} epoch {epoch:02d}/40 train={train_loss:.4f} val={val_loss:.4f} best={best:.4f}@{best_epoch}', flush=True)
        if stale >= 5:
            break
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-started
    model.load_state_dict(best_state)
    model.eval()
    info = dict(protocol=PROTOCOL, family='normalization_context', model_name=name, seed=seed,
                classes=classes, validation_split='fold8', normalization=loaders['train'].dataset.normalization,
                qrs_manifest=manifest, qrs_cache_sha256=hashlib.sha256((args.cache_dir/PEAK_FILE).read_bytes()).hexdigest(),
                training=dict(TRAINING, seed=seed), initial_state_sha256=initial, parameters=sum(p.numel() for p in model.parameters()),
                best_epoch=best_epoch, training_seconds=elapsed, history=history)
    path = args.output_dir/(name+'.pt')
    torch.save(dict(model=best_state, **info), path)
    folder = args.output_dir/(name+'_validation')
    folder.mkdir()
    p, y, ids, _ = predict(model, loaders['val'], 'cuda', name+' clean')
    frame = loaders['val'].dataset.frame
    np.testing.assert_array_equal(ids, frame.index)
    export_predictions(folder/'validation_predictions.csv', frame, y, p)
    info.update(validation=score_predictions(y, p), checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (folder/'run.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
    offsets, stresses = [], []
    for offset in (-4, -2, 0, 2, 4):
        loader = DataLoader(CorrectedShiftedValidation(loaders['val'].dataset, offset), batch_size=128,
                            num_workers=args.num_workers, collate_fn=collate_records, pin_memory=True)
        prediction, truth, ids, counts = predict(model, loader, 'cuda', f'{name} offset{offset*10:+d}ms')
        np.testing.assert_array_equal(truth, y)
        export_predictions(args.output_dir/f'{name}_offset{offset*10:+d}ms.csv', frame, truth, prediction)
        offsets.append(dict(model=name, offset_ms=offset*10, tokens=sum(counts), **score_predictions(truth, prediction)))
    # Fresh iterators/workers observe the fixed stress transform, then optional correction.
    base = loaders['val'].dataset
    for stress in ('gaussian_0.02mv', 'wander_0.05mv'):
        base.raw_transform = InputTransform(name, stress)
        loader = DataLoader(base, batch_size=128, num_workers=args.num_workers, collate_fn=collate_records, pin_memory=True)
        prediction, truth, ids, _ = predict(model, loader, 'cuda', name+' '+stress)
        export_predictions(args.output_dir/(name+'_'+stress+'.csv'), frame, truth, prediction)
        stresses.append(dict(model=name, stress=stress, **score_predictions(truth, prediction)))
    return info, offsets, stresses, y, p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--cache-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--num-workers', type=int, default=2)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any(args.output_dir.glob('*.pt')):
        raise FileExistsError('Use a new result folder')
    if not torch.cuda.is_available():
        raise RuntimeError('Run on the research GPU')
    torch.set_num_threads(4)
    env = dict(git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
               python=platform.python_version(), torch=str(torch.__version__), cuda=torch.version.cuda,
               device=torch.cuda.get_device_name(0), num_workers=args.num_workers, training=TRAINING)
    (args.output_dir/'environment.json').write_text(json.dumps(env, indent=2), encoding='utf-8')
    rows, offsets, stresses, classes = [], [], [], []
    for name in MODELS:
        info, aligned, stress, y, p = fit(name, args)
        rows.append(dict(model=name, parameters=info['parameters'], best_epoch=info['best_epoch'], epochs=len(info['history']),
                         training_seconds=info['training_seconds'], **info['validation']))
        offsets.extend(aligned)
        stresses.extend(stress)
        for c, label in enumerate(CLASSES):
            classes.append(dict(model=name, diagnostic=label, **binary_scores(y[:, c], p[:, c])))
        for filename, data in (('comparison.csv', rows), ('alignment.csv', offsets), ('stress_metrics.csv', stresses), ('class_metrics.csv', classes)):
            pd.DataFrame(data).to_csv(args.output_dir/filename, index=False)
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
