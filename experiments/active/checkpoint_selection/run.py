"""One online JS trajectory: fold7 selects, fold8 assesses frozen checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ecg.beat.cache import CLASSES, PEAK_FILE, ROOT, read_metadata
from ecg.beat.check_alignment import ShiftedValidation, predict
from ecg.beat.consistency import ConsistencyModel
from ecg.beat.evaluate import evaluate_model, move_batch, score_predictions
from ecg.beat.preprocessing import BeatDataset, build_dataloaders, collate_records
from ecg.beat.train import epoch_loss

SELECTORS = ('bce', 'auroc', 'ap')
PROTOCOL = 'online_selection_train1to6_select7_assess8_v1'
PRECISION = dict(dtype='float32', amp=False, cudnn_allow_tf32=False, matmul_allow_tf32=False)


def configure_precision():
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def state_hash(state):
    digest = hashlib.sha256()
    for key, value in state.items():
        digest.update(key.encode())
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def split_evidence(train, selection, assessment):
    frames = dict(train=train, selection=selection, assessment=assessment)
    expected = dict(train=set(range(1, 7)), selection={7}, assessment={8})
    evidence = {}
    for name, frame in frames.items():
        if frame.empty or set(frame.strat_fold) != expected[name] or not frame.index.is_unique:
            raise ValueError(f'Unexpected {name} folds or record IDs')
        evidence[name] = dict(ecg_ids=frame.index.astype(int).tolist(),
                              patient_ids=sorted(frame.patient_id.astype(int).unique().tolist()),
                              folds=sorted(expected[name]))
    for a, b in (('train', 'selection'), ('train', 'assessment'), ('selection', 'assessment')):
        for field in ('ecg_ids', 'patient_ids'):
            if set(evidence[a][field]) & set(evidence[b][field]):
                raise ValueError(f'{a}/{b} share {field}')
    return evidence


def assessment_loader(data_dir, train_dataset, batch_size=128, num_workers=0):
    metadata, frame, labels = read_metadata(data_dir)
    keep = frame.strat_fold.eq(8).to_numpy()
    dataset = BeatDataset(frame.loc[keep], labels[keep], metadata.index.get_indexer(frame.index[keep]),
                          train_dataset.signal_path, train_dataset.records, train_dataset.normalization)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                      collate_fn=collate_records, pin_memory=torch.cuda.is_available())


@torch.inference_mode()
def selection_scores(model, loader, device, progress=None):
    model.eval()
    total, count, labels, probabilities = 0., 0, [], []
    for batch in loader:
        batch = move_batch(batch, device)
        logits = model(batch)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, batch['labels'])
        total += loss.item() * len(logits)
        count += len(logits)
        labels.append(batch['labels'].cpu().numpy())
        probabilities.append(logits.sigmoid().cpu().numpy())
        if progress is not None:
            progress.update(1)
    y, p = np.concatenate(labels), np.concatenate(probabilities)
    scores = dict(bce=total/count, auroc=float(roc_auc_score(y, p, average='macro')),
                  ap=float(average_precision_score(y, p, average='macro')))
    if not all(np.isfinite(v) for v in scores.values()):
        raise ValueError('Non-finite selection metric')
    return scores


def improved(selector, score, best):
    if selector not in SELECTORS or not np.isfinite(score):
        raise ValueError('Invalid selector or score')
    return best is None or (score < best if selector == 'bce' else score > best)


def chosen_epoch(history, selector):
    values = [row['selection_'+selector] for row in history]
    index = np.argmin(values) if selector == 'bce' else np.argmax(values)
    return history[int(index)]['epoch']


def export_alignment(model, loader, device, folder):
    folder.mkdir(parents=True, exist_ok=True)
    rows, reference = [], None
    for offset in (-4, -2, 0, 2, 4):
        shifted = DataLoader(ShiftedValidation(loader.dataset, offset), batch_size=128,
                             collate_fn=collate_records)
        p, y, ids, counts = predict(model, shifted, device, f'Fold8 offset {offset*10:+d} ms')
        current = (ids, counts)
        if reference is not None and current != reference:
            raise ValueError('Shift changed record IDs or token counts')
        reference = current
        frame = pd.DataFrame(dict(ecg_id=ids, n_beats=counts))
        for k, c in enumerate(CLASSES):
            frame['true_'+c], frame['p_'+c] = y[:, k], p[:, k]
        frame.to_csv(folder/f'offset_{offset*10:+d}ms.csv', index=False)
        rows.append(dict(offset_ms=offset*10, **score_predictions(y, p)))
    pd.DataFrame(rows).to_csv(folder/'comparison.csv', index=False)


def train_seed(args, seed):
    configure_precision()
    torch.set_num_threads(4)
    paths = {key: args.output_dir/f'selection_{key}_seed{seed}.pt' for key in SELECTORS}
    if any(p.exists() for p in paths.values()):
        raise FileExistsError('Refusing to replace a selection checkpoint')
    loaders, classes, manifest = build_dataloaders(args.data_dir, args.cache_dir,
        batch_size=128, seed=seed, num_workers=args.num_workers, paired_train=True, validation_fold=7)
    train, selection = loaders['train'], loaders['val']
    assessment = assessment_loader(args.data_dir, train.dataset, num_workers=args.num_workers)
    splits = split_evidence(train.dataset.frame, selection.dataset.frame, assessment.dataset.frame)
    if train.dataset.normalization['fit_split'] != 'labeled_train_folds_1_to_6':
        raise ValueError('Scaling must be fit only on training folds1-6')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir/f'splits_seed{seed}.json').write_text(json.dumps(splits, indent=2))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = ConsistencyModel('beat-two-view-js').to(device)
    initial = state_hash(model.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=.01)
    criterion = torch.nn.BCEWithLogitsLoss()
    best, epochs, states, history, stale = dict.fromkeys(SELECTORS), {}, {}, [], 0
    started = time.perf_counter()
    with tqdm(total=len(train)+len(selection), mininterval=1, dynamic_ncols=True, file=sys.stdout) as progress:
        for epoch in range(1, 41):
            progress.reset(total=len(train)+len(selection))
            progress.set_description(f'Selection seed{seed} {epoch}/40 train', refresh=False)
            components = {}
            loss = epoch_loss(model, train, device, criterion, optimizer, progress, metric_name='train',
                              consistency_weight=1., components=components)
            progress.set_description(f'Selection seed{seed} {epoch}/40 fold7', refresh=False)
            scores = selection_scores(model, selection, device, progress)
            history.append(dict(epoch=epoch, train_loss=loss, **components,
                                **{'selection_'+k: v for k, v in scores.items()}))
            bce_improved = improved('bce', scores['bce'], best['bce'])
            for selector in SELECTORS:
                if improved(selector, scores[selector], best[selector]):
                    best[selector], epochs[selector] = scores[selector], epoch
                    states[selector] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0 if bce_improved else stale+1
            progress.write(f'epoch {epoch:02d}/40 train={loss:.5f} fold7 BCE={scores["bce"]:.5f} '
                           f'AUROC={scores["auroc"]:.6f} AP={scores["ap"]:.6f} selected={epochs}', file=sys.stdout)
            if stale >= 5:
                break
    settings = dict(protocol=PROTOCOL, family='selection', model_name='beat-two-view-js', classes=classes,
        seed=seed, normalization=train.dataset.normalization, splits=splits,
        qrs_manifest=manifest, qrs_cache_sha256=hashlib.sha256((args.cache_dir/PEAK_FILE).read_bytes()).hexdigest(),
        precision=PRECISION, initial_state_sha256=initial, final_state_sha256=state_hash(model.state_dict()),
        batch_size=128, lr=3e-4, weight_decay=.01, max_epochs=40, patience=5,
        stopping='fold7_minimum_bce', train_folds=list(range(1,7)), selection_fold=7, assessment_fold=8,
        consistency_weight=1., ema=False, extra_residual=False, crop_average=False,
        num_workers=args.num_workers, parameters=sum(p.numel() for p in model.parameters()),
        training_seconds=time.perf_counter()-started, history=history, device=str(device),
        torch_version=str(torch.__version__))
    # Freeze every choice before the first fold8 prediction; no selection uses fold8.
    for selector, path in paths.items():
        assert epochs[selector] == chosen_epoch(history, selector)
        torch.save(dict(model=states[selector], selector=selector, best_epoch=epochs[selector], **settings), path)
    for selector, path in paths.items():
        model.load_state_dict(states[selector])
        folder = args.output_dir/(path.stem+'_validation')
        metrics = evaluate_model(model, assessment, device, folder, split='fold8')
        record = dict(selector=selector, best_epoch=epochs[selector], validation=metrics['overall'], **settings)
        (folder/'run.json').write_text(json.dumps(record, indent=2))
        export_alignment(model, assessment, device, args.output_dir/(path.stem+'_alignment'))
    print(f'Completed selection seed{seed}; shared {len(history)}-epoch trajectory', flush=True)


def main(default_seeds=(42,)):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT/'data/ptb-xl/1.0.3')
    parser.add_argument('--cache-dir', type=Path, default=ROOT/'data/cache')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--num-workers', type=int, default=2)
    parser.add_argument('--seed', type=int)
    args = parser.parse_args()
    if args.num_workers < 0: parser.error('num-workers must be non-negative')
    for seed in default_seeds if args.seed is None else (args.seed,):
        train_seed(args, seed)


if __name__ == '__main__': main()
