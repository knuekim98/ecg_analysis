"""Frozen original 100-Hz model: supplied100 versus direct500-to100 waveform path."""
import argparse
import copy
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
import numpy as np
import pandas as pd
import torch
from scipy.signal import resample_poly
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from ecg.beat.cache import ROOT,CLASSES,read_metadata,PEAK_FILE
from ecg.beat.preprocessing import build_dataloaders,collate_records
from ecg.beat.check_alignment import predict
from ecg.beat.evaluate import score_predictions
from ecg.beat.analysis import paired_deltas,binary_scores
from experiments.active.morphology_experts.model import ExpertModel
from experiments.active.input_resolution.audit import read_physical
from experiments.active.input_resolution.prepare import validate_cache,FILES,sha256


def analyze(checkpoint,out):
    out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4)
    state=torch.load(checkpoint,map_location='cpu')
    if state['model_name']!='beat-expert-control' or state['validation_split']!='fold8':
        raise ValueError('Use the specified original-model internal8 checkpoint')
    if state['normalization']['fit_split']!='labeled_train_folds_1_to_7':raise ValueError('Wrong RMS fit')
    if sha256(ROOT/'data/cache'/PEAK_FILE)!=state['qrs_cache_sha256']:raise ValueError('QRS cache differs')
    metadata,_,_=read_metadata(ROOT/'data/ptb-xl/1.0.3')
    loaders,_,manifest=build_dataloaders(ROOT/'data/ptb-xl/1.0.3',ROOT/'data/cache',
                batch_size=128,normalization=state['normalization'],validation_fold=8)
    if manifest!=state['qrs_manifest']:raise ValueError('QRS settings differ')
    model=ExpertModel(state['model_name']).eval();model.load_state_dict(state['model'])
    original,y,ids,counts=predict(model,loaders['val'],torch.device('cpu'),'Original100 replay')
    saved=pd.read_csv(checkpoint.with_name(checkpoint.stem+'_validation')/'validation_predictions.csv')
    if saved.ecg_id.tolist()!=ids or not np.array_equal(y,saved[['true_'+c for c in CLASSES]]):raise ValueError('ID/label mismatch')
    replay_error=float(np.max(np.abs(original-saved[['p_'+c for c in CLASSES]].to_numpy())))
    if replay_error>2e-5:raise ValueError('Original checkpoint replay failed')
    info=validate_cache(ROOT/'data/cache',ROOT/'data/ptb-xl/1.0.3');lookup={v:i for i,v in enumerate(info['ecg_ids'])}
    low=np.load(ROOT/'data/cache'/FILES['low'],mmap_mode='r');array_path=out/'source100_validation.npy'
    # Derived analysis cache, never replaces original waveforms or training cache.
    raw=np.lib.format.open_memmap(array_path,mode='w+',dtype=np.float32,shape=(len(ids),12,1000))
    for i,ecg_id in enumerate(tqdm(ids,desc='Direct500 to100 / cache agreement',mininterval=1)):
        source=read_physical(ROOT/'data/ptb-xl/1.0.3'/metadata.loc[ecg_id,'filename_hr'])
        raw[i]=resample_poly(source,1,5,axis=-1,window=('kaiser',5.),padtype='line')
        check=resample_poly(raw[i],5,2,axis=-1,window=('kaiser',5.),padtype='line')
        if not np.array_equal(check,low[lookup[ecg_id]]):raise ValueError('Source disagrees with verified low250 cache')
    raw.flush();del raw
    changed=copy.copy(loaders['val'].dataset);changed.signal_path=str(array_path);changed.signals=None
    changed.signal_indices=list(range(len(ids)))
    loader=DataLoader(changed,batch_size=128,shuffle=False,num_workers=0,collate_fn=collate_records)
    resampled,y2,ids2,counts2=predict(model,loader,torch.device('cpu'),'Resampled100 fixed model')
    if ids2!=ids or not np.array_equal(y2,y) or not np.array_equal(counts2,counts):raise ValueError('Unmatched records/tokens')
    predictions=dict(original=original,resampled=resampled);rows=[];classes=[]
    for name,p in predictions.items():
        rows.append(dict(model=name,**score_predictions(y,p)))
        export=pd.DataFrame(dict(ecg_id=ids,n_beats=counts))
        for c,label in enumerate(CLASSES):
            export['true_'+label]=y[:,c];export['p_'+label]=p[:,c]
            classes.append(dict(model=name,diagnostic=label,**binary_scores(y[:,c],p[:,c])))
        export.to_csv(out/(name+'_validation_predictions.csv'),index=False)
    pd.DataFrame(rows).to_csv(out/'comparison.csv',index=False);pd.DataFrame(classes).to_csv(out/'per_class.csv',index=False)
    paired_deltas(y,predictions,metadata.loc[ids].patient_id.to_numpy(),
                   contrasts=[('resampled','original')]).to_csv(out/'paired_deltas.csv',index=False)
    (out/'verification.json').write_text(json.dumps(dict(checkpoint=checkpoint.as_posix(),checkpoint_sha256=sha256(checkpoint),
        split='fold8',records=len(ids),patients=int(metadata.loc[ids].patient_id.nunique()),
        original_probability_error=replay_error,source100_sha256=sha256(array_path),
        each_record_reproduces_low250=True,input_cache={k:v for k,v in info.items() if k!='ecg_ids'},trained=False),indent=2))
    print(pd.DataFrame(rows).to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,default=ROOT/'outputs/reference/input_source')
    args=parser.parse_args();analyze(args.checkpoint.resolve(),args.output_dir)
