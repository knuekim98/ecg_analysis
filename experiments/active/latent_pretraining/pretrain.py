"""Fixed train-only latent pretraining, no validation-based selection."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import torch
from tqdm.auto import tqdm

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from ecg.beat.cache import ROOT,PEAK_FILE
from ecg.beat.preprocessing import build_dataloaders
from experiments.active.latent_pretraining.model import (CONFIG,PRETRAIN_FILE,LatentEncoder,
    sample_pair,vicreg_loss,train_id_hash,configure_precision,validate_pretraining)


def latent_epoch(model,loader,device,optimizer,progress):
    model.train();totals=dict.fromkeys(('loss','invariance','variance','covariance','mean_std'),0.)
    count=empty=skipped=0
    for batch in loader:
        a,b=sample_pair(batch)
        empty+=len(batch['beats'])-len(a)
        if len(a)<2:
            skipped+=len(a);progress.update(1);continue
        optimizer.zero_grad(set_to_none=True)
        loss,values=vicreg_loss(model(a.to(device)),model(b.to(device)))
        if not torch.isfinite(loss):raise ValueError('Non-finite latent loss')
        loss.backward();optimizer.step()
        for key,value in dict(loss=loss,**values).items():totals[key]+=float(value.detach())*len(a)
        count+=len(a)
        progress.set_postfix(loss=f'{totals["loss"]/count:.3f}',std=f'{totals["mean_std"]/count:.3f}',refresh=False)
        progress.update(1)
    if not count:raise ValueError('No valid paired records for latent pretraining')
    return {**{k:v/count for k,v in totals.items()},'records':count,'empty_records':empty,'singleton_skipped':skipped}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=ROOT/'data/ptb-xl/1.0.3')
    parser.add_argument('--cache-dir',type=Path,default=ROOT/'data/cache')
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--num-workers',type=int,default=0)
    args=parser.parse_args()
    configure_precision();torch.set_num_threads(4)
    loaders,_,manifest=build_dataloaders(args.data_dir,args.cache_dir,batch_size=128,seed=42,
                                        num_workers=args.num_workers,paired_train=True,validation_fold=8)
    loader=loaders['train'];fingerprint=train_id_hash(loader.dataset.frame)
    del loaders
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=LatentEncoder().to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=CONFIG['lr'],weight_decay=CONFIG['weight_decay'])
    history=[];started=time.perf_counter()
    with tqdm(total=len(loader),unit='batch',mininterval=1,dynamic_ncols=True,file=sys.stdout) as progress:
        for epoch in range(1,21):
            progress.reset(total=len(loader));progress.set_description(f'VICReg {epoch}/20',refresh=False)
            values=latent_epoch(model,loader,device,optimizer,progress)
            history.append(dict(epoch=epoch,**values))
            progress.write(f'pretrain epoch {epoch:02d}/20: '+str(values),file=sys.stdout)
    metadata=dict(config=CONFIG,epochs_completed=20,history=history,
        normalization=loader.dataset.normalization,qrs_manifest=manifest,
        qrs_cache_sha256=hashlib.sha256((args.cache_dir/PEAK_FILE).read_bytes()).hexdigest(),
        train_id_sha256=fingerprint,train_records=len(loader.dataset),training_seconds=time.perf_counter()-started,
        torch_version=str(torch.__version__),num_workers=args.num_workers,cpu_threads=4,device=str(device),
        parameters=sum(p.numel() for p in model.parameters()))
    validate_pretraining(metadata)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    torch.save(dict(encoder={k:v.detach().cpu().clone() for k,v in model.encoder.state_dict().items()},
                    projector={k:v.detach().cpu().clone() for k,v in model.projector.state_dict().items()},**metadata),
               args.output_dir/PRETRAIN_FILE)
    (args.output_dir/'pretraining.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')


if __name__=='__main__':main()
