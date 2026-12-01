"""Bounded head-only versus last-block adaptation, internal validation only."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader,Subset
from tqdm.auto import tqdm
from ecg.beat.cache import CLASSES
from ecg.beat.evaluate import score_predictions
from ecg.beat.analysis import paired_deltas,binary_scores
from ecg.beat.preprocessing import seed_everything
from experiments.active.encoder_depth.model import configure_precision
from experiments.active.input_resolution.prepare import validate_cache,FILES,sha256
from experiments.active.external_pretraining.data import SignalDataset,TRANSFORM
from experiments.active.external_pretraining.run import cohort,ENCODER_SHA,state_hash
from experiments.active.external_pretraining.vendor.st_mem_vit import st_mem_vit_base
from experiments.active.external_pretraining.probe import predict,HEAD
from experiments.active.external_adaptation.model import AdaptedProbe,frozen_hash

SETTINGS=dict(seed=42,epochs=10,patience=3,batch_size=128,microbatch=16,
              head_lr=1e-4,encoder_lr=1e-5,weight_decay=.01,clip=1.,min_delta=1e-6)


@torch.inference_mode()
def evaluate(model,signal,features,indices,labels,workers,description):
    model.eval();parts=[];representations=[]
    if model.last_block:
        loader=DataLoader(Subset(signal,indices.tolist()),batch_size=16,num_workers=workers,pin_memory=True)
        for x in tqdm(loader,desc=description,mininterval=1,leave=False):
            h=model.encoder(x.cuda(non_blocking=True));representations.append(h.cpu().numpy())
            parts.append(model.logits(h).cpu())
    else:
        for start in tqdm(range(0,len(indices),256),desc=description,mininterval=1,leave=False):
            h=torch.as_tensor(np.array(features[indices[start:start+256]]),device='cuda')
            parts.append(model.logits(h).cpu());representations.append(h.cpu().numpy())
    logits=torch.cat(parts);bce=float(nn.functional.binary_cross_entropy_with_logits(logits,torch.as_tensor(labels[indices])))
    return bce,logits.sigmoid().numpy(),np.concatenate(representations)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('data-dir','cache-dir','output-dir','reference-dir'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--num-workers',type=int,default=2)
    parser.add_argument('--encoder',type=Path,default=Path('/workspace/ecg_transfer/external_stmem/encoder.pth'))
    args=parser.parse_args();out=args.output_dir;out.mkdir(parents=True,exist_ok=True)
    if any(out.glob('*.pt')):raise FileExistsError('Use a fresh adaptation folder')
    reference=args.reference_dir;prior=json.loads((reference/'run.json').read_text())
    if ((reference/'exit_code.txt').read_text().strip()!='0' or prior['protocol']!='external_frozen_stmem_internal8_v1'
            or prior['split']!='fold8' or prior['transform']!=TRANSFORM or prior['head']!=HEAD
            or prior['encoder_file_sha256']!=ENCODER_SHA or prior['classes']!=CLASSES):
        raise ValueError('Wrong frozen-probe reference')
    check=next(row for row in prior['checks'] if row['model']=='pretrained')
    for name,key in (('pretrained_features.npy','feature_sha256'),('pretrained_head.npz','head_sha256')):
        if sha256(reference/name)!=check[key]:raise ValueError('Reference feature/head hash differs')
    if sha256(args.encoder)!=ENCODER_SHA:raise ValueError('Wrong pinned encoder')
    original=torch.load(args.encoder,map_location='cpu',weights_only=True)['model']
    info=validate_cache(args.cache_dir,args.data_dir,verify_bytes=True)
    if info!=prior['input_cache']:raise ValueError('Input cache mismatch')
    frame,y,train,val=cohort(args.data_dir,info);train_ids=np.flatnonzero(train);val_ids=np.flatnonzero(val)
    saved=pd.read_csv(reference/'cohort.csv').set_index('ecg_id')
    if (not np.array_equal(saved.index,frame.index) or not np.array_equal(saved.patient_id,frame.patient_id)
            or not np.array_equal(saved[['true_'+c for c in CLASSES]],y)):raise ValueError('Reference cohort differs')
    head=np.load(reference/'pretrained_head.npz');features=np.load(reference/'pretrained_features.npy',mmap_mode='r')
    signal=SignalDataset(args.cache_dir/FILES['high']);torch.set_num_threads(4)
    y=np.asarray(y,dtype=np.float32);rows=[];checks=[];predictions={};class_rows=[]
    for name in ('head','last_block'):
        seed_everything(42);configure_precision();torch.use_deterministic_algorithms(True)
        encoder=st_mem_vit_base(num_leads=12);encoder.load_state_dict(original,strict=True)
        if state_hash(encoder)!=check['encoder_state_sha256']:raise ValueError('Encoder state mismatch')
        model=AdaptedProbe(encoder,head,last_block=name=='last_block').cuda();before=frozen_hash(encoder)
        groups=[dict(params=list(model.head.parameters()),lr=SETTINGS['head_lr'])]
        if model.last_block:groups.append(dict(params=[p for p in encoder.parameters() if p.requires_grad],lr=SETTINGS['encoder_lr']))
        optimizer=torch.optim.AdamW(groups,weight_decay=SETTINGS['weight_decay'])
        parameters=[p for p in model.parameters() if p.requires_grad]
        baseline,p0,h0=evaluate(model,signal,features,val_ids,y,args.num_workers,name+' epoch0')
        original_p=predict(features[val],head)
        initial_error=float(np.max(np.abs(p0-original_p)))
        if initial_error>1e-4:raise ValueError('Initial probe prediction mismatch')
        best=baseline;best_epoch=0;best_state=model.adapted_state();history=[];stale=0
        generator=torch.Generator().manual_seed(42);started=time.perf_counter()
        for epoch in range(1,SETTINGS['epochs']+1):
            model.train();order=train_ids[torch.randperm(len(train_ids),generator=generator).numpy()]
            loader=DataLoader(Subset(signal,order.tolist()),batch_size=16,num_workers=args.num_workers,pin_memory=True) if model.last_block else None
            iterator=iter(loader) if loader is not None else None
            total=0.;seen=0;optimizer.zero_grad(set_to_none=True)
            progress=tqdm(range(0,len(order),16),desc=f'{name} {epoch}/10 train',mininterval=1,leave=False)
            for start in progress:
                index=order[start:start+16];group_start=(start//128)*128;group_size=min(128,len(order)-group_start)
                if model.last_block:logits=model(next(iterator).cuda(non_blocking=True))
                else:logits=model.logits(torch.as_tensor(np.array(features[index]),device='cuda'))
                loss=nn.functional.binary_cross_entropy_with_logits(logits,torch.as_tensor(y[index],device='cuda'))
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite training loss')
                (loss*len(index)/group_size).backward();total+=float(loss.detach())*len(index);seen+=len(index)
                if start+len(index)==len(order) or (start+len(index))%128==0:
                    torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True);optimizer.step();optimizer.zero_grad(set_to_none=True)
                progress.set_postfix(bce=f'{total/seen:.4f}',refresh=False)
            val_loss,_,_=evaluate(model,signal,features,val_ids,y,args.num_workers,f'{name} {epoch}/10 val')
            history.append(dict(epoch=epoch,train_bce=total/seen,val_bce=val_loss))
            if val_loss<best-SETTINGS['min_delta']:best=val_loss;best_epoch=epoch;best_state=model.adapted_state();stale=0
            else:stale+=1
            print(f'{name} epoch {epoch:02d}/10: train_bce={total/seen:.4f} val_bce={val_loss:.4f} best={best:.4f}@{best_epoch}',flush=True)
            if stale>=SETTINGS['patience']:break
        seconds=time.perf_counter()-started
        if frozen_hash(encoder)!=before:raise ValueError('Frozen encoder parameters changed')
        model.restore(best_state);loss,p,h=evaluate(model,signal,features,val_ids,y,args.num_workers,name+' selected')
        np.testing.assert_allclose(loss,best,atol=1e-7,rtol=1e-7)
        predictions[name]=p;np.save(out/(name+'_validation_features.npy'),h)
        pred=pd.DataFrame({'ecg_id':frame.index[val]})
        for c,label in enumerate(CLASSES):
            pred['true_'+label]=y[val,c];pred['p_'+label]=p[:,c]
            class_rows.append(dict(model=name,diagnostic=label,**binary_scores(y[val,c],p[:,c])))
        pred.to_csv(out/(name+'_validation_predictions.csv'),index=False)
        state=dict(protocol='external_last_block_internal8_v1',arm=name,encoder_file_sha256=ENCODER_SHA,
                   settings=SETTINGS,classes=CLASSES,best_epoch=best_epoch,history=history,state=best_state)
        torch.save(state,out/(name+'.pt'))
        # Same selected weights, first four records on CPU, without a full local encoder replay claim.
        model.cpu().eval()
        with torch.inference_mode():cpu_h=model.encoder(torch.stack([signal[int(i)] for i in val_ids[:4]])).numpy();cpu_p=model.logits(torch.as_tensor(cpu_h)).sigmoid().numpy()
        np.testing.assert_allclose(cpu_h,h[:4],rtol=2e-4,atol=2e-4)
        if float(np.max(np.abs(cpu_p-p[:4])))>1e-4:raise ValueError('Selected cross-device prediction mismatch')
        checks.append(dict(model=name,initial_probability_error=initial_error,frozen_state_sha256=before,
                           cpu_records=frame.index[val_ids[:4]].tolist(),cpu_max_probability_error=float(np.max(np.abs(cpu_p-p[:4]))),
                           checkpoint_sha256=sha256(out/(name+'.pt')),feature_sha256=sha256(out/(name+'_validation_features.npy'))))
        rows.append(dict(model=name,trainable_parameters=sum(p.numel() for p in parameters),encoder_parameters=sum(p.numel() for p in encoder.parameters()),
                         best_epoch=best_epoch,epochs_run=len(history),training_seconds=seconds,validation_bce=loss,**score_predictions(y[val],p)))
        print(json.dumps(rows[-1]),flush=True);del model,encoder,optimizer;torch.cuda.empty_cache()
    pd.DataFrame(rows).to_csv(out/'comparison.csv',index=False);pd.DataFrame(class_rows).to_csv(out/'per_class.csv',index=False)
    paired_deltas(y[val],predictions,frame.loc[val].patient_id.to_numpy(),contrasts=[('last_block','head')]).to_csv(out/'paired_deltas.csv',index=False)
    report=dict(protocol='external_last_block_internal8_v1',split='fold8',classes=CLASSES,settings=SETTINGS,
                source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),reference=str(reference),
                reference_run_sha256=sha256(reference/'run.json'),encoder_file_sha256=ENCODER_SHA,transform=TRANSFORM,
                train_records=int(train.sum()),val_records=int(val.sum()),train_patients=int(frame.loc[train].patient_id.nunique()),
                val_patients=int(frame.loc[val].patient_id.nunique()),checks=checks,torch_version=torch.__version__,
                precision='float32_tf32_amp_off',deterministic_algorithms=True)
    (out/'run.json').write_text(json.dumps(report,indent=2))
    print(pd.DataFrame(rows).to_string(index=False),flush=True)


if __name__=='__main__':main()
