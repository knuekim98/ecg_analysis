"""Matched frozen random/pretrained ST-MEM probes, development fold 8 only."""
import argparse
import hashlib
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
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from ecg.beat.cache import CLASSES,read_metadata
from ecg.beat.evaluate import score_predictions
from ecg.beat.analysis import paired_deltas,binary_scores
from ecg.beat.preprocessing import seed_everything
from experiments.active.encoder_depth.model import configure_precision
from experiments.active.input_resolution.prepare import validate_cache,FILES,sha256
from experiments.active.external_pretraining.data import SignalDataset,TRANSFORM
from experiments.active.external_pretraining.probe import fit,predict,HEAD
from experiments.active.external_pretraining.vendor.st_mem_vit import st_mem_vit_base

ENCODER_SHA='6f63d370fd1a2ccf2fbddd681571adf985eeae3f652973f0071342a39b7793d6'
UPSTREAM='311c6446894dee4126db8d2520024e9f62cf1616'


def state_hash(model):
    digest=hashlib.sha256()
    for key,value in model.state_dict().items():
        digest.update(key.encode());digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def cohort(data_dir,info):
    _,frame,labels=read_metadata(data_dir);keep=frame.strat_fold.le(8).to_numpy()
    frame,labels=frame.loc[keep],labels[keep]
    if frame.index.tolist()!=info['ecg_ids']:raise ValueError('Cache/cohort ID order mismatch')
    train=frame.strat_fold.le(7).to_numpy();val=frame.strat_fold.eq(8).to_numpy()
    if set(frame.loc[train].patient_id)&set(frame.loc[val].patient_id):raise ValueError('Patient leakage')
    return frame,labels,train,val


@torch.inference_mode()
def extract(model,loader,destination):
    array=np.lib.format.open_memmap(destination,mode='w+',dtype=np.float32,shape=(len(loader.dataset),768))
    position=0
    for batch in tqdm(loader,desc='Frozen encoder features',mininterval=1):
        value=model(batch.cuda(non_blocking=True)).cpu().numpy()
        if not np.isfinite(value).all():raise ValueError('Non-finite representation')
        array[position:position+len(value)]=value;position+=len(value)
    if position!=len(array):raise ValueError('Feature count mismatch')
    array.flush();return array


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,required=True)
    parser.add_argument('--cache-dir',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--num-workers',type=int,default=2)
    parser.add_argument('--encoder',type=Path,default=Path('/workspace/ecg_transfer/external_stmem/encoder.pth'))
    args=parser.parse_args();out=args.output_dir;out.mkdir(parents=True,exist_ok=True)
    if any(out.glob('*_features.npy')):raise FileExistsError('Use a fresh result directory')
    if not torch.cuda.is_available():raise RuntimeError('Use the research GPU for this bounded probe')
    if sha256(args.encoder)!=ENCODER_SHA:raise ValueError('Official encoder bytes differ')
    # The external object is never loaded through unrestricted pickle.
    checkpoint=torch.load(args.encoder,map_location='cpu',weights_only=True)
    if checkpoint['epoch']!=799 or checkpoint['config']['model']['seq_len']!=2250:
        raise ValueError('Unexpected pretrained model metadata')
    info=validate_cache(args.cache_dir,args.data_dir,verify_bytes=True)
    frame,y,train,val=cohort(args.data_dir,info)
    exported=frame[['patient_id','strat_fold']].copy()
    for c,label in enumerate(CLASSES):exported['true_'+label]=y[:,c]
    exported.to_csv(out/'cohort.csv')
    dataset=SignalDataset(args.cache_dir/FILES['high'])
    loader=DataLoader(dataset,batch_size=16,shuffle=False,num_workers=args.num_workers,
                      persistent_workers=args.num_workers>0,pin_memory=True)
    torch.set_num_threads(4);configure_precision()
    checks,rows,class_rows,predictions=[],[],[],{}
    for name in ('random','pretrained'):
        seed_everything(42);configure_precision();torch.use_deterministic_algorithms(True)
        model=st_mem_vit_base(num_leads=12)
        if name=='pretrained':model.load_state_dict(checkpoint['model'],strict=True)
        model.requires_grad_(False).eval();digest=state_hash(model)
        parameters=sum(p.numel() for p in model.parameters());model.cuda()
        started=time.perf_counter();features=extract(model,loader,out/(name+'_features.npy'))
        feature_seconds=time.perf_counter()-started
        started=time.perf_counter();head=fit(features,y,train);fit_seconds=time.perf_counter()-started
        np.savez(out/(name+'_head.npz'),**head)
        probabilities=predict(features[val],head);predictions[name]=probabilities
        pred=pd.DataFrame({'ecg_id':frame.index[val]})
        for c,label in enumerate(CLASSES):
            pred['true_'+label]=y[val,c];pred['p_'+label]=probabilities[:,c]
            class_rows.append(dict(model=name,diagnostic=label,**binary_scores(y[val,c],probabilities[:,c])))
        pred.to_csv(out/(name+'_validation_predictions.csv'),index=False)
        rows.append(dict(model=name,encoder_parameters=parameters,trainable_head_parameters=5*769,
                         feature_seconds=feature_seconds,fit_seconds=fit_seconds,
                         **score_predictions(y[val],probabilities)))
        # A small cross-device check complements full exported-feature/head replay.
        sample=np.flatnonzero(val)[:4];model.cpu()
        with torch.inference_mode():cpu=model(torch.stack([dataset[int(i)] for i in sample])).numpy()
        np.testing.assert_allclose(cpu,features[sample],rtol=2e-4,atol=2e-4)
        error=float(np.max(np.abs(predict(cpu,head)-predict(features[sample],head))))
        if error>1e-4:raise ValueError('Cross-device head probabilities differ too much')
        checks.append(dict(model=name,encoder_state_sha256=digest,feature_sha256=sha256(out/(name+'_features.npy')),
                           head_sha256=sha256(out/(name+'_head.npz')),cpu_records=frame.index[sample].tolist(),
                           cpu_max_feature_error=float(np.max(np.abs(cpu-features[sample]))),
                           cpu_max_probability_error=error,head_iterations=head['iterations'].tolist()))
        print(json.dumps(rows[-1]),flush=True);del model,features;torch.cuda.empty_cache()
    pd.DataFrame(rows).to_csv(out/'comparison.csv',index=False)
    pd.DataFrame(class_rows).to_csv(out/'per_class.csv',index=False)
    paired_deltas(y[val],predictions,frame.loc[val].patient_id.to_numpy(),
                  contrasts=[('pretrained','random')]).to_csv(out/'paired_deltas.csv',index=False)
    settings=dict(protocol='external_frozen_stmem_internal8_v1',seed=42,classes=CLASSES,
                  split='fold8',train_records=int(train.sum()),val_records=int(val.sum()),
                  train_patients=int(frame.loc[train].patient_id.nunique()),val_patients=int(frame.loc[val].patient_id.nunique()),
                  source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                  upstream_commit=UPSTREAM,encoder_file_sha256=ENCODER_SHA,transform=TRANSFORM,head=HEAD,
                  input_cache=info,torch_version=torch.__version__,precision='float32_tf32_amp_off',
                  deterministic_algorithms=True,cublas_workspace_config=os.environ['CUBLAS_WORKSPACE_CONFIG'],
                  head_blas_threads=4,checks=checks)
    (out/'run.json').write_text(json.dumps(settings,indent=2))
    print(pd.DataFrame(rows).to_string(index=False),flush=True)


if __name__=='__main__':main()
