"""Build both bandwidth arms locally, from original 500-Hz folds1-8 only."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from tqdm.auto import tqdm
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from ecg.beat.cache import ROOT, read_metadata
from experiments.active.input_resolution.audit import resolution_views, read_physical

MANIFEST = 'ptbxl_250hz_bandwidth_v1.json'
FILES = {key:f'ptbxl_250hz_bandwidth_v1_{key}.npy' for key in ('low','high')}
TRANSFORM = dict(high='500_to_250',low='500_to_100_to_250',filter='resample_poly_kaiser5',padding='line')


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def expected_manifest(data_dir):
    metadata,frame,_=read_metadata(data_dir)
    frame=frame[frame.strat_fold.le(8)]
    sources=list(zip(frame.index.astype(int).tolist(),frame.filename_hr.tolist()))
    return dict(schema='bandwidth250_v1',ecg_ids=frame.index.astype(int).tolist(),
        source_records_sha256=hashlib.sha256(json.dumps(sources,separators=(',',':')).encode()).hexdigest(),
        shape=[len(frame),12,2500],dtype='float32',units='mV',folds=list(range(1,9)),transform=TRANSFORM)


def validate_cache(cache_dir,data_dir,verify_bytes=False):
    info=json.loads((cache_dir/MANIFEST).read_text())
    if {k:v for k,v in info.items() if k!='files'} != expected_manifest(data_dir):
        raise ValueError('Resolution cache metadata mismatch')
    for key,name in FILES.items():
        array=np.load(cache_dir/name,mmap_mode='r')
        if list(array.shape)!=info['shape'] or array.dtype!=np.float32:
            raise ValueError('Resolution array shape/dtype mismatch')
        if info['files'][key]['name']!=name:
            raise ValueError('Unexpected resolution filename')
        if verify_bytes and sha256(cache_dir/name)!=info['files'][key]['sha256']:
            raise ValueError('Resolution cache checksum mismatch')
    return info


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=ROOT/'data/ptb-xl/1.0.3')
    parser.add_argument('--cache-dir',type=Path,default=ROOT/'data/cache')
    args=parser.parse_args()
    if (args.cache_dir/MANIFEST).exists():
        validate_cache(args.cache_dir,args.data_dir,True);print('Existing resolution cache verified');return
    if any((args.cache_dir/name).exists() for name in FILES.values()):
        raise FileExistsError('Incomplete resolution cache; inspect or use a new output directory')
    info=expected_manifest(args.data_dir)
    metadata,_,_=read_metadata(args.data_dir)
    args.cache_dir.mkdir(parents=True,exist_ok=True)
    partial={k:args.cache_dir/(v+'.partial') for k,v in FILES.items()}
    arrays={k:np.lib.format.open_memmap(p,mode='w+',dtype=np.float32,shape=tuple(info['shape'])) for k,p in partial.items()}
    for i,ecg_id in enumerate(tqdm(info['ecg_ids'],desc='Packing matched 250-Hz arms',mininterval=1)):
        high,low,_=resolution_views(read_physical(args.data_dir/metadata.loc[ecg_id,'filename_hr']))
        arrays['high'][i]=high;arrays['low'][i]=low
    for array in arrays.values():array.flush()
    del array;arrays.clear()
    for k,p in partial.items():p.replace(args.cache_dir/FILES[k])
    info['files']={k:dict(name=name,sha256=sha256(args.cache_dir/name)) for k,name in FILES.items()}
    (args.cache_dir/MANIFEST).write_text(json.dumps(info,indent=2))
    print(f'Prepared {len(info["ecg_ids"])} records per arm; no fold9/10 waveforms',flush=True)


if __name__=='__main__':main()
