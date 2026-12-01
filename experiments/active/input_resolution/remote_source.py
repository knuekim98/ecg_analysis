"""Prepare byte-identical bandwidth caches from the official public S3 mirror."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading

import requests
from tqdm.auto import tqdm

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from ecg.beat.cache import read_metadata
from experiments.active.input_resolution.prepare import MANIFEST,FILES,sha256,validate_cache

BASE='https://physionet-open.s3.amazonaws.com/ptb-xl/1.0.3/'
_worker=threading.local()


def selected_files(data_dir):
    _,frame,_=read_metadata(data_dir)
    names=frame.loc[frame.strat_fold.le(8),'filename_hr'].tolist()
    if not all(re.fullmatch(r'records500/[0-9]{5}/[0-9]{5}_hr',name) for name in names):
        raise ValueError('Unexpected source record path')
    return [name+ext for name in names for ext in ('.hea','.dat')]


def download_one(task):
    root,name,expected=task
    target=(root/name).resolve()
    if root.resolve() not in target.parents:raise ValueError('Source path escapes data root')
    if target.exists():
        if sha256(target)!=expected:raise ValueError('Existing source differs: '+name)
        return
    if not hasattr(_worker,'session'):_worker.session=requests.Session()
    for attempt in range(3):
        try:
            response=_worker.session.get(BASE+name,timeout=45);response.raise_for_status()
            payload=response.content
            if hashlib.sha256(payload).hexdigest()!=expected:raise ValueError('Source checksum mismatch: '+name)
            target.parent.mkdir(parents=True,exist_ok=True)
            temporary=target.with_suffix(target.suffix+'.downloading')
            temporary.write_bytes(payload)
            os.link(temporary,target)  # Do not overwrite an existing source, even on a race.
            temporary.unlink()
            return
        except requests.RequestException:
            if attempt==2:raise


def promote(build,cache,expected):
    actual=json.loads((build/MANIFEST).read_text())
    if actual!=expected:raise ValueError('Rebuilt cache is not byte-identical to the local cache')
    for name in (*FILES.values(),MANIFEST):
        source,target=build/name,cache/name
        if target.exists():
            if sha256(source)!=sha256(target):raise ValueError('Existing target differs: '+name)
        else:os.link(source,target)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,required=True)
    parser.add_argument('--cache-dir',type=Path,required=True)
    parser.add_argument('--expected-manifest',type=Path,required=True)
    parser.add_argument('--build-dir',type=Path,required=True)
    args=parser.parse_args()
    expected=json.loads(args.expected_manifest.read_text())
    names=selected_files(args.data_dir)
    response=requests.get(BASE+'SHA256SUMS.txt',timeout=60);response.raise_for_status()
    checks={name.removeprefix('./'):digest for digest,name in
            (line.split(maxsplit=1) for line in response.text.splitlines() if line.strip())}
    if not set(names).issubset(checks):raise ValueError('Official source manifest misses required files')
    tasks=[(args.data_dir,name,checks[name]) for name in names]
    with ThreadPoolExecutor(max_workers=8) as pool:
        for _ in tqdm(pool.map(download_one,tasks),total=len(tasks),desc='Official S3 folds1-8',mininterval=5):pass
    subprocess.run([sys.executable,str(Path(__file__).with_name('prepare.py')),
                    '--data-dir',str(args.data_dir),'--cache-dir',str(args.build_dir)],check=True)
    validate_cache(args.build_dir,args.data_dir,True)
    promote(args.build_dir,args.cache_dir,expected)
    print('Both bandwidth caches are byte-identical to the verified local files.',flush=True)


if __name__=='__main__':main()
