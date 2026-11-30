"""Fit a masked reconstruction encoder on folds 1-8 for a fixed 20 epochs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import torch
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ecg.beat.cache import ROOT, PEAK_FILE
from ecg.beat.preprocessing import build_dataloaders
from experiments.active.masked_pretraining.model import CONFIG, PRETRAIN_FILE, MaskedBeatAutoencoder, masked_loss, train_id_hash


def reconstruction_epoch(model, loader, device, optimizer, progress):
    model.train()
    total, count, empty = 0., 0, 0
    for batch in loader:
        optimizer.zero_grad(set_to_none=True)
        loss, n = masked_loss(model, batch['beats'].to(device), batch['beat_mask'].to(device))
        empty += len(batch['beats'])-n
        if n:
            if not torch.isfinite(loss):
                raise ValueError('Non-finite masked reconstruction loss')
            loss.backward()
            optimizer.step()
            total += loss.item()*n
            count += n
        progress.set_postfix(masked_mse=f'{total/count:.5f}' if count else 'n/a', empty=empty, refresh=False)
        progress.update(1)
    if not count:
        raise ValueError('No training records with beats')
    return dict(masked_mse=total/count, records_with_beats=count, records_without_beats=empty)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=ROOT/'data/ptb-xl/1.0.3')
    parser.add_argument('--cache-dir',type=Path,default=ROOT/'data/cache')
    parser.add_argument('--output-dir',type=Path,default=ROOT/'checkpoints/active/masked_pretraining')
    parser.add_argument('--num-workers',type=int,default=0)
    args=parser.parse_args()
    if args.num_workers < 0: parser.error('num-workers must be non-negative')
    torch.set_num_threads(4)
    loaders,_,manifest=build_dataloaders(args.data_dir,args.cache_dir,batch_size=CONFIG['batch_size'],
                                       seed=CONFIG['seed'],num_workers=args.num_workers)
    loader=loaders['train']
    fingerprint=train_id_hash(loader.dataset.frame)
    del loaders  # No validation iterator or validation-based pretraining selection.
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=MaskedBeatAutoencoder().to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=CONFIG['lr'],weight_decay=CONFIG['weight_decay'])
    history=[];started=time.perf_counter()
    print(f'Masked pretraining: {len(loader.dataset)} train ECGs, device={device}',flush=True)
    with tqdm(total=len(loader),unit='batch',mininterval=1,dynamic_ncols=True,file=sys.stdout) as progress:
        for epoch in range(1,CONFIG['epochs']+1):
            progress.reset(total=len(loader))
            progress.set_description(f'Masked pretrain {epoch}/{CONFIG["epochs"]}',refresh=False)
            values=reconstruction_epoch(model,loader,device,optimizer,progress)
            history.append(dict(epoch=epoch,**values))
            progress.write(f'pretrain epoch {epoch:02d}/{CONFIG["epochs"]}: masked_mse={values["masked_mse"]:.5f}',file=sys.stdout)
    metadata=dict(config=CONFIG,epochs_completed=CONFIG['epochs'],history=history,
        normalization=loader.dataset.normalization,qrs_manifest=manifest,
        qrs_cache_sha256=hashlib.sha256((args.cache_dir/PEAK_FILE).read_bytes()).hexdigest(),
        train_id_sha256=fingerprint,train_records=len(loader.dataset),
        training_seconds=time.perf_counter()-started,torch_version=str(torch.__version__),
        num_workers=args.num_workers,cpu_threads=torch.get_num_threads(),device=str(device),
        parameters=sum(p.numel() for p in model.parameters()))
    args.output_dir.mkdir(parents=True,exist_ok=True)
    checkpoint=args.output_dir/PRETRAIN_FILE
    torch.save(dict(encoder={k:v.detach().cpu().clone() for k,v in model.encoder.state_dict().items()},
                    decoder={k:v.detach().cpu().clone() for k,v in model.decoder.state_dict().items()},**metadata),checkpoint)
    (args.output_dir/'pretraining.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print(f'Saved final fixed-epoch encoder: {checkpoint}',flush=True)


if __name__=='__main__':
    main()
