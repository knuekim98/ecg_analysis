"""Replay fixed anti-alias checkpoints with cuDNN TF32 on/off; never train or select."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch

for parent in Path(__file__).resolve().parents:
    if (parent/'ecg').is_dir():
        sys.path.insert(0,str(parent));break
from ecg.beat.analysis import load_exports
from ecg.beat.cache import CLASSES, PEAK_FILE
from ecg.beat.preprocessing import build_dataloaders
from ecg.beat.check_alignment import predict
from ecg.beat.summarize_study import checkpoint_stem, validate_run
from experiments.active.anti_alias.model import AntiAliasModel,MODEL_NAMES,KEYS


def load_reference(directory,ids,labels):
    directory=Path(directory)
    report=json.loads((directory/'precision.json').read_text())
    path=directory/'gpu_predictions.npz'
    if (report['protocol']!='alias_precision_bridge_v1' or report['fold']!=8 or report['records']!=len(ids)
            or hashlib.sha256(path.read_bytes()).hexdigest()!=report['predictions_sha256']):
        raise ValueError('Invalid precision reference')
    with np.load(path,allow_pickle=False) as saved:arrays={k:saved[k].copy() for k in saved.files}
    if not np.array_equal(arrays['ids'],ids) or not np.array_equal(arrays['labels'],labels):
        raise ValueError('Precision reference cohort differs')
    for key in KEYS:
        for tag in ('tf32','ieee'):
            p=arrays[key+'_'+tag]
            if p.shape!=labels.shape or not np.isfinite(p).all() or ((p<0)|(p>1)).any():raise ValueError('Invalid reference predictions')
    return arrays,report['checks']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ('checkpoint-dir','data-dir','cache-dir','output-dir'):
        parser.add_argument('--'+arg,type=Path,required=True)
    args=parser.parse_args()
    if not torch.cuda.is_available():raise RuntimeError('GPU needed for the precision bridge')
    torch.set_num_threads(2)
    stems={k:checkpoint_stem(n,'alias') for k,n in zip(KEYS,MODEL_NAMES)}
    _,_,_,frames,runs=load_exports(args.checkpoint_dir,args.data_dir,stems,validation_fold=8)
    ids=frames['control'].index;y=frames['control'][['true_'+c for c in CLASSES]].to_numpy()
    arrays=dict(ids=ids.to_numpy(),labels=y);checks={}
    original=torch.backends.cudnn.allow_tf32
    try:
        for key,name in zip(KEYS,MODEL_NAMES):
            run=runs[key];validate_run(run,name,'alias')
            path=args.checkpoint_dir/(stems[key]+'.pt');state=torch.load(path,map_location='cpu')
            if hashlib.sha256((args.cache_dir/PEAK_FILE).read_bytes()).hexdigest()!=run['qrs_cache_sha256']:raise ValueError('Wrong QRS cache')
            loaders,classes,manifest=build_dataloaders(args.data_dir,args.cache_dir,batch_size=128,
                normalization=run['normalization'],validation_fold=8)
            if classes!=CLASSES or manifest!=state['qrs_manifest']:raise ValueError('Wrong cohort')
            model=AntiAliasModel(name).cuda().eval();model.load_state_dict(state['model'])
            for enabled,tag in ((True,'tf32'),(False,'ieee')):
                torch.backends.cudnn.allow_tf32=enabled
                p,actual_y,actual_ids,n=predict(model,loaders['val'],torch.device('cuda'),key+' '+tag)
                if actual_ids!=list(ids) or not np.array_equal(actual_y,y) or not np.array_equal(n,frames[key].n_beats):raise ValueError('Wrong records/tokens')
                arrays[key+'_'+tag]=p
            error=float(np.abs(arrays[key+'_tf32']-frames[key][['p_'+c for c in CLASSES]].to_numpy()).max())
            if error>=2e-5:raise ValueError('GPU TF32 replay differs from original exports: '+str(error))
            checks[key]=dict(checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                normalization=run['normalization'],qrs_sha256=run['qrs_cache_sha256'],gpu_tf32_vs_export=error)
    finally:torch.backends.cudnn.allow_tf32=original
    args.output_dir.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.output_dir/'gpu_predictions.npz',**arrays)
    report=dict(protocol='alias_precision_bridge_v1',fold=8,torch=str(torch.__version__),device=torch.cuda.get_device_name(0),
        float32_matmul_precision=torch.get_float32_matmul_precision(),records=len(ids),checks=checks,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        predictions_sha256=hashlib.sha256((args.output_dir/'gpu_predictions.npz').read_bytes()).hexdigest())
    (args.output_dir/'precision.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))


if __name__=='__main__':main()
