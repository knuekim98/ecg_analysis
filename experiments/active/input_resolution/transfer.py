"""Send the verified new cache pair once; never replace an existing remote cache."""
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from ecg.beat.cache import ROOT
from experiments.active.input_resolution.prepare import FILES,MANIFEST,validate_cache


def upload_resumable(source,partial,host,user,port,key,ssh):
    """Append over binary SSH only after checking the exact remote prefix."""
    from tqdm.auto import tqdm
    for attempt in range(5):
        try:
            command='if test -f '+shlex.quote(partial)+'; then stat -c %s '+shlex.quote(partial)+'; else echo 0; fi'
            offset=int(subprocess.check_output([*ssh,command],text=True).strip())
            if offset>source.stat().st_size:raise ValueError('Partial cache is larger than source')
            if offset:
                remote_digest=subprocess.check_output([*ssh,f'head -c {offset} '+shlex.quote(partial)+' | sha256sum'],text=True).split()[0]
                h=hashlib.sha256();remaining=offset
                with source.open('rb') as f:
                    while remaining:
                        block=f.read(min(1024*1024,remaining));h.update(block);remaining-=len(block)
                if h.hexdigest()!=remote_digest:raise ValueError('Partial cache prefix differs; refusing to overwrite')
            with source.open('rb') as inp,subprocess.Popen([*ssh,'cat >> '+shlex.quote(partial)],stdin=subprocess.PIPE) as process:
                inp.seek(offset)
                with tqdm(total=source.stat().st_size,initial=offset,unit='B',unit_scale=True,
                          desc=source.name,mininterval=10) as progress:
                    while block:=inp.read(1024*1024):
                        process.stdin.write(block);progress.update(len(block))
                process.stdin.close()
                if process.wait():raise subprocess.CalledProcessError(process.returncode,process.args)
            return
        except (OSError,subprocess.CalledProcessError):
            if attempt==4:raise
            print('Connection interrupted; checking prefix before retry',attempt+1,flush=True)
            time.sleep(3)


def main():
    config=json.loads((ROOT/'.ssh/vast.json').read_text())
    host,user,port=config['host'],config['user'],int(config['port'])
    remote=config['data_dir']+'/cache'
    if (not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9.-]*',host)
        or not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_-]*',user) or not 1<=port<=65535
        or not re.fullmatch(r'/workspace/ecg_data/[A-Za-z0-9_/-]+/cache',remote) or '..' in remote):
        raise ValueError('Invalid Vast endpoint/cache path')
    key=(ROOT/config['identity']).resolve(strict=True)
    ssh=['ssh','-o','ConnectTimeout=20','-o','ServerAliveInterval=15','-o','IdentitiesOnly=yes','-i',str(key),'-p',str(port),user+'@'+host]
    info=validate_cache(ROOT/'data/cache',ROOT/'data/ptb-xl/1.0.3',True)
    hashes={v['name']:v['sha256'] for v in info['files'].values()}
    hashes[MANIFEST]=hashlib.sha256((ROOT/'data/cache'/MANIFEST).read_bytes()).hexdigest()
    subprocess.run([*ssh,'test -d '+shlex.quote(remote)],check=True)
    for name,digest in hashes.items():
        target=remote+'/'+name
        found=subprocess.check_output([*ssh,'if test -f '+shlex.quote(target)+'; then sha256sum '+shlex.quote(target)+'; fi'],text=True).strip()
        if found:
            if found.split()[0]!=digest:raise ValueError('Existing remote cache differs: '+name)
            print('Already verified:',name,flush=True);continue
        partial=target+'.uploading'
        print('Uploading:',name,flush=True)
        upload_resumable(ROOT/'data/cache'/name,partial,host,user,port,key,ssh)
        actual=subprocess.check_output([*ssh,'sha256sum '+shlex.quote(partial)],text=True).split()[0]
        if actual!=digest:raise ValueError('Transferred checksum mismatch: '+name)
        subprocess.run([*ssh,'mv -n '+shlex.quote(partial)+' '+shlex.quote(target)],check=True)
        final=subprocess.check_output([*ssh,'sha256sum '+shlex.quote(target)],text=True).split()[0]
        if final!=digest:raise ValueError('Remote cache promotion mismatch: '+name)
        print('Verified:',name,flush=True)


if __name__=='__main__':main()
