"""Fixed-budget BCE training and auditable, single-model prediction export."""
import hashlib
import json
import time
import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm
from ecg.beat.cache import CLASSES
from ecg.beat.evaluate import score_predictions
from ecg.baseline.preprocessing import seed_everything
from experiments.active.encoder_depth.model import configure_precision, PRECISION
from experiments.active.global_architectures.model import make_model, PROTOCOL, STFT, arm_name

TRAINING = dict(seed=42, batch_size=128, max_epochs=40, patience=8, weight_decay=.01,
                optimizer='AdamW', lr_schedule='constant', loss='BCE', gradient_clip=1.,
                dropout=.2, selection='minimum_unweighted_validation_BCE',
                augmentation=None, consistency=None, averaging=None, precision=PRECISION,
                deterministic_algorithms=True, cublas_workspace_config=':4096:8')


def state_hash(model, prefix=None):
    digest = hashlib.sha256()
    for key, value in model.state_dict().items():
        if prefix is None or key.startswith(prefix):
            digest.update(key.encode())
            digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


@torch.inference_mode()
def predict(model, loader, device, description='Validation'):
    model.eval()
    labels, probabilities, total_loss = [], [], 0.
    for x, y in tqdm(loader, desc=description, leave=False, mininterval=1):
        logits = model(x.to(device, non_blocking=True))
        total_loss += torch.nn.functional.binary_cross_entropy_with_logits(
            logits, y.to(device), reduction='sum').item()
        labels.append(y.numpy())
        probabilities.append(logits.sigmoid().cpu().numpy())
    y, p = np.concatenate(labels), np.concatenate(probabilities)
    if not np.isfinite(p).all():
        raise ValueError('Non-finite predictions')
    return y, p, total_loss / y.size


def export_predictions(path, frame, y, p):
    result = frame[['patient_id', 'strat_fold']].copy()
    for c, label in enumerate(CLASSES):
        result['true_' + label] = y[:, c]
        result['p_' + label] = p[:, c]
    result.to_csv(path, index_label='ecg_id')


def fit(name, lr, loaders, cohort, frame, output, device, seed=42, dropout=.2):
    seed_everything(seed)
    configure_precision()
    torch.use_deterministic_algorithms(True)
    model = make_model(name, dropout)
    initial = state_hash(model)
    stem_hash = state_hash(model, 'stem.') if name in ('cnn', 'bigru') else None
    head_hash = state_hash(model, 'head.') if name in ('cnn', 'bigru') else None
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=TRAINING['weight_decay'])
    stem = arm_name(name, lr, seed, dropout)
    checkpoint = output / (stem + '.pt')
    if checkpoint.exists():
        raise FileExistsError(checkpoint)
    best, stale, history = float('inf'), 0, []
    started = time.perf_counter()
    for epoch in range(1, TRAINING['max_epochs'] + 1):
        model.train()
        total, n = 0., 0
        progress = tqdm(loaders['train'], desc=f'{name} lr={lr:g} {epoch}/40', mininterval=1, leave=False)
        for x, y in progress:
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                model(x.to(device, non_blocking=True)), y.to(device, non_blocking=True))
            if not torch.isfinite(loss):
                raise ValueError('Non-finite training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            total += loss.item() * len(y)
            n += len(y)
            progress.set_postfix(loss=f'{total/n:.4f}', refresh=False)
        _, _, val_loss = predict(model, loaders['val'], device)
        history.append(dict(epoch=epoch, train_loss=total/n, val_loss=val_loss, lr=lr))
        if val_loss < best:
            best, best_epoch, stale = val_loss, epoch, 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
        print(f'{stem} epoch {epoch:02d}/40: train_loss={total/n:.4f} val_loss={val_loss:.4f} best={best:.4f}@{best_epoch}', flush=True)
        if stale >= TRAINING['patience']:
            break
    if device.type == 'cuda':
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    model.load_state_dict(best_state)
    info = dict(protocol=PROTOCOL, family='global_architectures', model_name=name, seed=seed,
                classes=CLASSES, validation_split='fold8', **cohort, training={**TRAINING, 'seed':seed, 'dropout':dropout}, learning_rate=lr,
                stft=STFT if name.startswith('stft') else None,
                history=history, best_epoch=best_epoch, training_seconds=elapsed,
                parameters=sum(p.numel() for p in model.parameters()), initial_state_sha256=initial,
                initial_stem_sha256=stem_hash, initial_head_sha256=head_hash,
                qrs_offset_robustness='not_applicable_no_QRS_input')
    torch.save(dict(model=best_state, **info), checkpoint)
    folder = output / (stem + '_validation')
    folder.mkdir()
    started = time.perf_counter()
    y, p, loss = predict(model, loaders['val'], device, 'Best checkpoint')
    seconds = time.perf_counter() - started
    np.testing.assert_allclose(loss, best, rtol=0, atol=2e-6)
    export_predictions(folder / 'validation_predictions.csv', frame, y, p)
    info.update(validation=score_predictions(y, p), validation_seconds=seconds,
                checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    (folder / 'run.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
    print(name, 'validation:', info['validation'], flush=True)
    return model, info, p
