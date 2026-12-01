"""Train QRS-context/global classifiers; validation loss selects the checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import torch
from torch import nn
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ecg.beat.cache import PEAK_FILE, ROOT
from ecg.beat.evaluate import evaluate_model, move_batch
from ecg.beat.models import ApproachAModel, MODEL_NAMES
from ecg.beat.preprocessing import build_dataloaders
from ecg.beat.consistency import WEIGHTS, paired_loss
from ecg.paths import checkpoint_dir


def epoch_loss(model, loader, device, criterion, optimizer=None, progress=None,
               postfix=None, metric_name="val", consistency_weight=None, components=None,
               ranking_weight=None, averaged_model=None):
    model.train(optimizer is not None)
    total, count = 0.0, 0
    bce_total, js_total, rank_total = 0.0, 0.0, 0.0
    plain_bce_total=0.
    supervised_kind=getattr(criterion,'loss_kind','bce')
    if postfix is None:
        postfix = {}
    with torch.set_grad_enabled(optimizer is not None):
        for batch in loader:
            batch = move_batch(batch, device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            if consistency_weight is None:
                loss = criterion(model(batch), batch["labels"])
            else:
                extra = {}
                loss, bce, js = paired_loss(model, batch, criterion, consistency_weight, ranking_weight, extra)
                bce_total += bce.item() * len(batch["labels"])
                js_total += js.item() * len(batch["labels"])
                if supervised_kind in ('asl','confidence','mixup'):plain_bce_total+=extra['plain_bce'].item()*len(batch['labels'])
                if ranking_weight is not None:
                    rank_total += extra['rank'].item() * len(batch['labels'])
            if not torch.isfinite(loss):
                raise ValueError("Non-finite loss")
            if optimizer is not None:
                loss.backward()
                optimizer.step()
                if averaged_model is not None:
                    for shadow in averaged_model if isinstance(averaged_model,tuple) else (averaged_model,):
                        shadow.update_parameters(model)
            n = len(batch["labels"])
            total += loss.item() * n
            count += n
            if progress is not None:
                postfix[metric_name] = f"{total / count:.4f}"
                if consistency_weight is not None:
                    postfix.update({supervised_kind:f"{bce_total/count:.4f}",'js':f"{js_total/count:.4f}"})
                if ranking_weight is not None:
                    postfix['rank'] = f'{rank_total/count:.4f}'
                progress.set_postfix(postfix, refresh=False)
                progress.update(1)
    if components is not None and consistency_weight is not None:
        components.update(train_bce=bce_total/count, train_js=js_total/count)
        if supervised_kind in ('asl','confidence','mixup'):
            components.update(train_supervised=bce_total/count,train_bce=plain_bce_total/count)
        if ranking_weight is not None:
            components['train_rank'] = rank_total/count
    return total / count


def main(model_class=ApproachAModel, model_names=MODEL_NAMES, family="a", pair_weights=None,
         loader_builder=None, training_epoch=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=model_names,
                        default="beat-mean" if family == "a" else model_names[0])
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/ptb-xl/1.0.3")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "data/cache")
    parser.add_argument("--local-cache-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=checkpoint_dir(family))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr-study", choices=("constant", "cosine"), default=None,
                        help="Matched fixed-budget study; disables early stopping (default 40 epochs)")
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    if family in ("pretrain","ssl"):
        parser.add_argument("--encoder-checkpoint", type=Path, default=None)
    if family in ("quant", "rank", "ema", "balance", "head", "context", "combo", "alias", "depth", "hz", "asl", "ssl", "noise", "wander", "sam", "curve", "confidence", "experts", "mix", "pool", "grid", "width"):
        parser.add_argument("--validation-fold", type=int, choices=(8,) if family in ('balance','head','context','combo','alias','depth','hz','asl','ssl','noise','wander','sam','curve','confidence','experts','mix','pool','grid','width') else (8,9), default=8)
    if family=='ema':
        parser.add_argument('--decay-study',action='store_true',help='Fixed 0.9/0.99/0.999 shadows; internal fold 8 only')
    args = parser.parse_args()
    if family == 'ssl':
        from experiments.active.latent_pretraining.model import configure_precision
        configure_precision()
    if family == 'experts':
        from experiments.active.morphology_experts.model import configure_precision
        configure_precision()
    if family == 'mix':
        from experiments.active.representation_mixup.model import configure_precision
        configure_precision()
    if family == 'pool':
        from experiments.active.pooling_shrinkage.model import configure_precision
        configure_precision()
    if family == 'confidence':
        from experiments.active.annotation_weighting.model import configure_precision
        configure_precision()
    if family == 'curve':
        from experiments.active.data_scaling.model import configure_precision
        configure_precision()
    if family == 'sam':
        from experiments.active.sharpness.model import configure_precision
        configure_precision()
    if family == 'wander':
        from experiments.active.baseline_wander.model import configure_precision
        configure_precision()
    if family == 'noise':
        from experiments.active.signal_noise.model import configure_precision
        configure_precision()
    if family == 'asl':
        from experiments.active.asymmetric_loss.model import configure_precision
        configure_precision()
    if family == 'hz':
        from experiments.active.input_resolution.model import configure_precision
        configure_precision()
    if family == 'width':
        from experiments.active.encoder_capacity.model import configure_precision
        configure_precision()
    if family == 'grid':
        from experiments.active.sampling_grid.model import configure_precision
        configure_precision()
    if family == 'depth':
        from experiments.active.encoder_depth.model import configure_precision
        configure_precision()
    if family == 'combo':
        from experiments.active.residual_ema.model import group, DECAYS
        if args.model in DECAYS:
            parser.error('Start the online member of a readout pair')
        model_names=group(args.model)
        args.decay_study=False
    if family == 'ema':
        if args.model != model_names[0] or (args.decay_study and args.validation_fold!=8):
            parser.error('Start the online arm; decay comparisons are restricted to fold 8')
        if args.decay_study:
            from experiments.active.weight_averaging.model import DECAY_MODEL_NAMES
            model_names=DECAY_MODEL_NAMES
    if args.lr_study:
        from experiments.archive.lr_schedule.study import MODELS as LR_MODELS, epoch_lr, checkpoint_stem
    if family == "consistency":
        pair_weights = WEIGHTS
    paired = pair_weights is not None
    args.epochs = args.epochs if args.epochs is not None else (40 if args.lr_study or paired else 20)
    if args.lr_study and (family != "a" or args.model not in LR_MODELS or args.epochs <= 10):
        parser.error("LR study requires an A mean/class-attention jitter model and epochs > 10")
    if min(args.epochs, args.patience, args.batch_size) < 1 or args.lr <= 0 or args.num_workers < 0:
        parser.error("epochs, patience, batch size and learning rate must be positive; num-workers must be non-negative")
    jitter = 4 if args.model.endswith("-jitter") else 0
    data_options = {'validation_fold':args.validation_fold} if family in ('quant', 'rank', 'ema', 'balance', 'head', 'context', 'combo', 'alias', 'depth', 'hz', 'asl', 'ssl', 'noise','wander','sam','curve','confidence','experts','mix','pool','grid','width') else {}
    loaders, classes, manifest = (loader_builder or build_dataloaders)(
        args.data_dir, args.cache_dir, args.local_cache_dir, args.batch_size, args.seed,
        args.num_workers, uniform=args.model == "fusion-uniform", train_jitter=jitter, paired_train=paired, **data_options)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model_class(args.model).to(device)
    if family in ("pretrain","ssl"):
        if family=="ssl":
            from experiments.active.latent_pretraining.model import initialize_encoder, ENCODER_PREFIX
        else:
            from experiments.active.masked_pretraining.model import initialize_encoder, ENCODER_PREFIX
        pretraining = initialize_encoder(model, args.model, args.encoder_checkpoint,
            loaders["train"].dataset, manifest, hashlib.sha256((args.cache_dir / PEAK_FILE).read_bytes()).hexdigest())
    initial_hash = hashlib.sha256()
    shared_hash = hashlib.sha256()
    if family == "readout":
        from experiments.archive.coarse_readout.model import PROJECTION_PREFIX, READOUT_CONFIGS
        shared_exclude = PROJECTION_PREFIX
    elif family in ("pretrain","ssl"):
        shared_exclude = ENCODER_PREFIX
    elif family == 'experts':
        shared_exclude = 'head.'
    elif family in ('head','combo'):
        shared_exclude = 'residual.'
    elif family == 'context':
        from experiments.active.extended_context.model import PROJECTION_PREFIX
        shared_exclude = PROJECTION_PREFIX
    elif family == 'alias':
        from experiments.active.anti_alias.model import FILTER_PREFIXES
        shared_exclude = FILTER_PREFIXES
    elif family == 'depth':
        from experiments.active.encoder_depth.model import RESIDUAL_PREFIX
        shared_exclude = RESIDUAL_PREFIX
    elif family == 'width':
        from experiments.active.encoder_capacity.model import PREFIXES
        shared_exclude = PREFIXES
    elif family == 'grid':
        from experiments.active.sampling_grid.model import PREFIXES
        shared_exclude = PREFIXES
    if args.lr_study or paired:
        for key, value in model.state_dict().items():
            initial_hash.update(key.encode())
            initial_hash.update(value.detach().cpu().numpy().tobytes())
            if family in ("readout", "pretrain", "head", "context", "combo", "alias", "depth", "ssl", "experts", "grid", "width") and not key.startswith(shared_exclude):
                shared_hash.update(key.encode())
                shared_hash.update(value.detach().cpu().numpy().tobytes())
    parameters = sum(p.numel() for p in model.parameters())
    normalization = loaders["train"].dataset.normalization
    print(f"{args.model}: device={device}, parameters={parameters:,}, normalization={normalization}", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
    criterion = nn.BCEWithLogitsLoss()
    train_criterion = criterion
    if family=='mix':
        from experiments.active.representation_mixup.model import InterpolationBCE
        train_criterion=InterpolationBCE(args.model,args.seed)
    if family=='confidence':
        from experiments.active.annotation_weighting.model import ConfidenceBCE
        train_criterion=ConfidenceBCE()
    if family=='asl':
        from experiments.active.asymmetric_loss.model import AsymmetricLoss,MODEL_NAMES as ASL_NAMES
        if args.model==ASL_NAMES[1]:train_criterion=AsymmetricLoss()
    if family == 'balance':
        from experiments.active.class_balance.model import fit_settings, CombinationBCE, MODEL_NAMES as BALANCE_NAMES
        dataset = loaders['train'].dataset
        balancing = fit_settings(dataset.labels, dataset.frame.index, args.model)
        if args.model == BALANCE_NAMES[1]:
            train_criterion = CombinationBCE(balancing).to(device)
    best_loss, best_state, best_epoch, stale = float("inf"), None, 0, 0
    history = []
    started = time.perf_counter()
    postfix = {}
    consistency_weight = pair_weights[args.model] if paired else None
    rank_options = {}
    averages, average_best, average_state, average_epoch = {}, {}, {}, {}
    if family in ('ema','combo'):
        if family=='ema':
            from experiments.active.weight_averaging.model import make_average, averaging_settings, DECAYS
        else:
            from experiments.active.residual_ema.model import make_average, averaging_settings, DECAYS
        averages={name:make_average(model,DECAYS[name]) for name in model_names[1:]}
        average_best={name:float('inf') for name in averages}
        average_epoch={name:0 for name in averages}
        rank_options['averaged_model'] = tuple(averages.values()) if args.decay_study else averages[model_names[1]]
    if family == 'rank':
        from experiments.active.ranking_loss.model import RANK_WEIGHTS, ranking_settings
        rank_options['ranking_weight'] = RANK_WEIGHTS[args.model]
    epoch_batches = len(loaders["train"]) + len(loaders["val"])
    epoch_batches += len(averages)*len(loaders['val'])
    with tqdm(total=epoch_batches, unit="batch", mininterval=1, dynamic_ncols=True, file=sys.stdout) as progress:
        for epoch in range(1, args.epochs + 1):
            postfix.clear()
            progress.reset(total=epoch_batches)
            if args.lr_study:
                applied_lr = epoch_lr(args.lr_study, epoch, args.epochs, args.lr)
                for group in optimizer.param_groups:
                    group["lr"] = applied_lr
                postfix["lr"] = f"{applied_lr:.2e}"
            progress.set_description(f"{args.model} {epoch}/{args.epochs} train", refresh=False)
            components = {}
            train_loss = (training_epoch or epoch_loss)(model, loaders["train"], device, train_criterion, optimizer,
                                    progress, postfix, "train", consistency_weight, components, **rank_options)
            if family in ('asl','confidence','mix'):components.setdefault('train_supervised',components['train_bce'])
            progress.set_description(f"{args.model} {epoch}/{args.epochs} val", refresh=False)
            val_loss = epoch_loss(model, loaders["val"], device, criterion,
                                  progress=progress, postfix=postfix)
            history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, **components})
            if averages:
                losses={}
                # An extra DataLoader iterator must not change the online dropout/worker RNG stream.
                devices = [torch.cuda.current_device()] if device.type == 'cuda' else []
                for name,average in averages.items():
                    progress.set_description(f'EMA {DECAYS[name]} {epoch}/{args.epochs} val', refresh=False)
                    with torch.random.fork_rng(devices=devices):
                        losses[name] = epoch_loss(average, loaders['val'], device, criterion,
                            progress=progress, postfix=postfix, metric_name=f'ema_{DECAYS[name]}')
                    if losses[name] < average_best[name]:
                        average_best[name], average_epoch[name] = losses[name], epoch
                        average_state[name] = {k:v.detach().cpu().clone() for k,v in average.module.state_dict().items()}
                history[-1].update(online_val_loss=val_loss, ema_val_loss=losses[model_names[1]])
                if args.decay_study:
                    history[-1]['decay_val_losses']=losses
            if args.lr_study:
                history[-1]["lr"] = applied_lr
            if val_loss < best_loss:
                best_loss, best_epoch, stale = val_loss, epoch, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
            postfix["best"] = f"{best_loss:.4f}@{best_epoch}"
            progress.set_postfix(postfix, refresh=False)
            detail = f"bce={components['train_bce']:.4f} js={components['train_js']:.4f} " if paired else ""
            if family in ('asl','confidence','mix'):detail+=f"supervised={components['train_supervised']:.4f} "
            if family == 'rank':
                detail += f"rank={components['train_rank']:.4f} "
            if averages:
                detail += ' '.join(f'ema{DECAYS[n]}={losses[n]:.4f} best={average_best[n]:.4f}@{average_epoch[n]}' for n in averages)+' '
            progress.write(f"epoch {epoch:02d}/{args.epochs}: train_loss={train_loss:.4f} {detail}"
                           f"val_loss={val_loss:.4f} lr={optimizer.param_groups[0]['lr']:.2e} "
                           f"best={best_loss:.4f}@{best_epoch}", file=sys.stdout)
            if not args.lr_study and stale >= args.patience:
                break
        progress.total = progress.n
        status = "early stop" if not args.lr_study and stale >= args.patience else "done"
        progress.set_description(f"{args.model} {status} {epoch}/{args.epochs}", refresh=False)
    if averages:
        trajectory_hash = hashlib.sha256()
        for key,value in model.state_dict().items():
            trajectory_hash.update(key.encode())
            trajectory_hash.update(value.detach().cpu().numpy().tobytes())
    model.load_state_dict(best_state)
    settings = {"family": family, "model_name": args.model, "classes": classes, "seed": args.seed,
                "augmentation": {"train_qrs_crop_jitter_samples_100hz": jitter,
                                 "validation_jitter_samples": 0},
                "normalization": normalization, "qrs_manifest": manifest,
                "qrs_cache_sha256": hashlib.sha256((args.cache_dir / PEAK_FILE).read_bytes()).hexdigest(),
                "batch_size": args.batch_size, "lr": args.lr, "weight_decay": .01,
                "max_epochs": args.epochs, "patience": args.patience, "best_epoch": best_epoch,
                "parameters": parameters, "training_seconds": time.perf_counter() - started,
                "history": history, "torch_version": str(torch.__version__)}
    if family == "scale" or paired:
        settings.update({"num_workers":args.num_workers,"cpu_threads":torch.get_num_threads(),
                         "device":str(device)})
    if paired:
        settings.update({"initial_state_sha256":initial_hash.hexdigest(),
                         "augmentation":{"train_record_crop_samples_100hz":4,"train_views":2,
                                         "validation_jitter_samples":0,"edge_policy":"clip_keep_tokens"},
                         "consistency":{"weight":consistency_weight,"divergence":"mean_bernoulli_js",
                                        "forward_order":"view1_then_view2","bn_updates_per_step":2}})
    if family == "readout":
        settings.update(readout=READOUT_CONFIGS[args.model],
                        shared_initial_state_sha256=shared_hash.hexdigest())
    if family in ("pretrain","ssl"):
        settings.update(pretraining=pretraining, shared_initial_state_sha256=shared_hash.hexdigest())
    if family == "ssl":
        settings.update(latent=dict(validation_fold=8,protocol="same_beat_vicreg_internal8_v1"),validation_split="fold8")
    if family == "template":
        from experiments.active.template_morphology.model import CONFIGS
        settings.update(template=CONFIGS[args.model], template_gate=model.template_gate.detach().cpu().tolist())
    if family == "quant":
        settings.update(quantitative=loaders['train'].dataset.settings, validation_split=f'fold{args.validation_fold}')
    if family == 'rank':
        settings.update(ranking=ranking_settings(args.model, args.validation_fold),
                        validation_split=f'fold{args.validation_fold}')
    if family == 'balance':
        settings.update(balancing=balancing, validation_split='fold8')
    if family == 'experts':
        from experiments.active.morphology_experts.model import expert_settings
        settings.update(morphology_experts=expert_settings(args.model), validation_split='fold8',
                        shared_initial_state_sha256=shared_hash.hexdigest())
    if family == 'head':
        from experiments.active.nonlinear_readout.model import readout_settings
        settings.update(head_readout=readout_settings(args.model), validation_split='fold8',
                        shared_initial_state_sha256=shared_hash.hexdigest())
    if family == 'context':
        from experiments.active.extended_context.model import context_settings
        settings.update(context=context_settings(args.model), validation_split='fold8',
                        shared_initial_state_sha256=shared_hash.hexdigest())
    if family == 'combo':
        from experiments.active.residual_ema.model import head_settings
        settings.update(head_readout=head_settings(args.model),
                        shared_initial_state_sha256=shared_hash.hexdigest())
    if family == 'alias':
        from experiments.active.anti_alias.model import alias_settings
        settings.update(anti_alias=alias_settings(args.model),validation_split='fold8',
                        shared_initial_state_sha256=shared_hash.hexdigest())
    if family == 'depth':
        from experiments.active.encoder_depth.model import depth_settings
        assert not torch.backends.cudnn.allow_tf32 and not torch.backends.cuda.matmul.allow_tf32
        settings.update(encoder_depth=depth_settings(args.model), validation_split='fold8',
                        shared_initial_state_sha256=shared_hash.hexdigest())
    if family == 'hz':
        from experiments.active.input_resolution.model import resolution_settings
        assert not torch.backends.cudnn.allow_tf32 and not torch.backends.cuda.matmul.allow_tf32
        settings.update(resolution=resolution_settings(args.model),validation_split='fold8',
                        resolution_cache=loaders['train'].dataset.resolution_cache)
    if family=='pool':
        from experiments.active.pooling_shrinkage.model import pooling_settings
        settings.update(pooling=pooling_settings(args.model),validation_split='fold8')
    if family=='width':
        from experiments.active.encoder_capacity.model import capacity_settings
        settings.update(encoder_capacity=capacity_settings(args.model),validation_split='fold8',shared_initial_state_sha256=shared_hash.hexdigest())
    if family=='grid':
        from experiments.active.sampling_grid.model import grid_settings
        settings.update(sampling_grid=grid_settings(args.model),validation_split='fold8',shared_initial_state_sha256=shared_hash.hexdigest())
    if family=='mix':
        from experiments.active.representation_mixup.model import mixup_settings
        settings.update(representation_mixup=mixup_settings(args.model,args.seed),validation_split='fold8')
    if family=='confidence':
        settings.update(confidence_weights=loaders['train'].dataset.confidence_weights,validation_split='fold8')
    if family=='curve':
        settings.update(data_scaling=loaders['train'].dataset.scaling,validation_split='fold8')
    if family=='sam':
        from experiments.active.sharpness.model import sharpness_settings
        settings.update(sharpness=sharpness_settings(args.model),validation_split='fold8')
    if family=='wander':
        from experiments.active.baseline_wander.model import wander_settings
        settings.update(baseline_wander=wander_settings(args.model),validation_split='fold8')
    if family=='noise':
        from experiments.active.signal_noise.model import noise_settings
        settings.update(signal_noise=noise_settings(args.model),validation_split='fold8')
    if family=='asl':
        from experiments.active.asymmetric_loss.model import loss_settings
        assert not torch.backends.cudnn.allow_tf32 and not torch.backends.cuda.matmul.allow_tf32
        settings.update(asymmetric_loss=loss_settings(args.model),validation_split='fold8')
    if averages:
        settings.update(averaging=averaging_settings(args.model,args.validation_fold,args.decay_study),validation_split=f'fold{args.validation_fold}',
                        online_final_state_sha256=trajectory_hash.hexdigest(),
                        ema_updates=int(averages[model_names[1]].n_averaged),steps_per_epoch=len(loaders['train']))
    if args.lr_study:
        settings.update({"patience": None, "num_workers": args.num_workers,
                         "initial_state_sha256": initial_hash.hexdigest(),
                         "lr_study": {"policy": args.lr_study, "hold_epochs": 10, "min_lr_ratio": .01,
                                      "selection": "minimum primary validation BCE", "early_stopping": False}})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = (checkpoint_stem(args.model, args.lr_study, args.seed) if args.lr_study else
            f"{family}_{args.model}_qrs-v1_seed{args.seed}")
    exports = [(stem, best_state, settings)]
    for name in averages:
        ema_settings = {**settings, 'model_name':name, 'best_epoch':average_epoch[name],
            'averaging':averaging_settings(name,args.validation_fold,args.decay_study),
            'history':[{**h,'val_loss':h['decay_val_losses'][name] if args.decay_study else h['ema_val_loss']} for h in history]}
        exports.append((f'{family}_{name}_qrs-v1_seed{args.seed}',average_state[name],ema_settings))
    for stem,state,record in exports:
        checkpoint = args.output_dir / (stem + '.pt')
        torch.save({'model':state, **record}, checkpoint)
        model.load_state_dict(state)
        report_dir = checkpoint.parent / (checkpoint.stem + '_validation')
        metrics = evaluate_model(model, loaders['val'], device, report_dir, show_progress=False,
                                 split=record.get('validation_split','fold9'))
        (report_dir/'run.json').write_text(json.dumps({**record,'validation':metrics['overall']},indent=2),encoding='utf-8')
        print(f'saved: {checkpoint}',flush=True)


if __name__ == "__main__":
    main()
