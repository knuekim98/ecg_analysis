"""Run, monitor and retrieve a study on the configured Vast SSH instance."""
import argparse
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    'ptb-xl/1.0.3/ptbxl_database.csv',
    'ptb-xl/1.0.3/scp_statements.csv',
    'cache/ptbxl_100hz_raw_mv_v1.npy',
    'cache/ptbxl_100hz_raw_mv_v1.json',
    'cache/ptbxl_qrs500_consensus_v1.json',
)


def download_sftp(remote, destination, host, port, user, identity=None):
    """Transfer one archive, resuming only after checking the saved prefix; host keys stay pinned."""
    import hashlib
    import paramiko
    from tqdm.auto import tqdm
    client=paramiko.SSHClient()
    client.load_system_host_keys()
    try:
        client.connect(host,port=port,username=user,key_filename=str(identity) if identity else None,
                       look_for_keys=identity is None,allow_agent=False,timeout=20,banner_timeout=20,auth_timeout=20)
        client.get_transport().set_keepalive(15)
        packed='/workspace/ecg_transfer/results_'+Path(remote).name+'.tar.gz'
        stdin,stdout,stderr=client.exec_command(f'tar -czf {packed} -C {remote} .',timeout=60)
        stdin.close()
        if stdout.channel.recv_exit_status()!=0:
            raise RuntimeError(stderr.read().decode('utf-8',errors='replace'))
        with client.open_sftp() as sftp:
            sftp.get_channel().settimeout(60)
            total=sftp.stat(packed).st_size
            offset=destination.stat().st_size if destination.exists() else 0
            if offset>total:
                offset=0
            if offset:
                stdin,stdout,stderr=client.exec_command(f'head -c {offset} {shlex.quote(packed)} | sha256sum',timeout=60)
                stdin.close()
                remote_prefix=stdout.read().decode().split()
                if stdout.channel.recv_exit_status()!=0:
                    raise RuntimeError(stderr.read().decode('utf-8',errors='replace'))
                if not remote_prefix or remote_prefix[0]!=hashlib.sha256(destination.read_bytes()).hexdigest():
                    offset=0
                else:
                    print(f'Resuming verified prefix: {offset}/{total} bytes',flush=True)
            with tqdm(total=total,initial=offset,unit='B',unit_scale=True,desc='Downloading results',mininterval=1) as progress:
                # readv works with old Paramiko too. Bound each prefetch batch to
                # 32 protocol-sized requests instead of queueing the entire file.
                with sftp.open(packed,'rb') as source, destination.open('ab' if offset else 'wb') as target:
                    for start in range(offset,total,32*32768):
                        blocks=[(i,min(32768,total-i)) for i in range(start,min(start+32*32768,total),32768)]
                        for chunk in source.readv(blocks):
                            target.write(chunk)
                            progress.update(len(chunk))
            if destination.stat().st_size!=total:
                raise IOError('Archive transfer ended before the complete file was received')
    finally:
        client.close()


def pack_data(destination):
    sources = [ROOT / 'data' / name for name in FILES]
    for path in sources:
        if not path.is_file():
            raise FileNotFoundError(path)
    with tarfile.open(destination, 'w:gz', compresslevel=1, dereference=True) as archive:
        for i, (name, path) in enumerate(zip(FILES, sources), 1):
            print(f'Packing {i}/{len(FILES)}: {name} ({path.stat().st_size / 1e6:.1f} MB)', flush=True)
            archive.add(path, arcname=name, recursive=False)


def download_parallel(remote,destination,ssh):
    """Bounded SSH reads with per-chunk retry/cache and a complete archive hash."""
    import hashlib
    from concurrent.futures import ThreadPoolExecutor,as_completed
    from tqdm.auto import tqdm
    size=1048576;packed='/workspace/ecg_transfer/results_'+Path(remote).name+'.tar.gz'
    subprocess.run([*ssh,f'tar -czf {packed} -C {remote} .'],check=True)
    code=('import hashlib,json,pathlib; b=pathlib.Path('+repr(packed)+').read_bytes(); n=1048576; '
          'print(json.dumps(dict(size=len(b),sha256=hashlib.sha256(b).hexdigest(),'
          'parts=[hashlib.sha256(b[i:i+n]).hexdigest() for i in range(0,len(b),n)])))')
    manifest=json.loads(subprocess.check_output([*ssh,'/venv/main/bin/python -c '+shlex.quote(code)]))
    if (manifest['size']<=0 or len(manifest['parts'])!=(manifest['size']+size-1)//size
            or any(not re.fullmatch('[0-9a-f]{64}',h) for h in [manifest['sha256'],*manifest['parts']])):
        raise ValueError('Invalid remote chunk manifest')
    parts=destination.parent/'chunks';parts.mkdir(exist_ok=True)
    def fetch(index,digest):
        path=parts/f'{index:04d}.bin';expected=min(size,manifest['size']-index*size)
        def valid():return path.exists() and path.stat().st_size==expected and hashlib.sha256(path.read_bytes()).hexdigest()==digest
        if valid():return expected
        for _ in range(3):
            try:
                with path.open('wb') as output:
                    result=subprocess.run([*ssh,f'dd if={packed} bs={size} skip={index} count=1 status=none'],
                                          stdout=output,stderr=subprocess.PIPE,timeout=300)
                if result.returncode==0 and valid():return expected
            except subprocess.TimeoutExpired:pass
        raise IOError(f'Chunk {index} failed; verified chunks are retained for retry')
    with ThreadPoolExecutor(max_workers=4) as pool,tqdm(total=manifest['size'],unit='B',unit_scale=True,desc='Verified result chunks',mininterval=1) as bar:
        jobs=[pool.submit(fetch,i,h) for i,h in enumerate(manifest['parts'])]
        for job in as_completed(jobs):bar.update(job.result())
    assembled=destination.with_suffix('.assembling')
    with assembled.open('wb') as output:
        for i in range(len(jobs)):output.write((parts/f'{i:04d}.bin').read_bytes())
    if assembled.stat().st_size!=manifest['size'] or hashlib.sha256(assembled.read_bytes()).hexdigest()!=manifest['sha256']:
        raise IOError('Assembled archive hash differs')
    assembled.replace(destination)


def main():
    config_file = ROOT / '.ssh/vast.json'
    config = json.loads(config_file.read_text()) if config_file.exists() else {}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default=config.get('host', '38.34.175.110'))
    parser.add_argument('--port', type=int, default=config.get('port'), help='External SSH port')
    parser.add_argument('--user', default=config.get('user', 'root'))
    parser.add_argument('--identity', type=Path, default=config.get('identity'), help='Local private key; never uploaded')
    parser.add_argument('--action', choices=('run','status','fetch'), default='run')
    transport=parser.add_mutually_exclusive_group()
    transport.add_argument('--sftp',action='store_true',help='Fetch one archive using installed paramiko; retain SHA-256 checks')
    transport.add_argument('--parallel',action='store_true',help='Fetch verified resumable chunks over four SSH connections')
    parser.add_argument('--run-dir',help='Status/fetch an explicit remote result folder instead of the latest receipt')
    parser.add_argument('--study', choices=('pretrain','template','quant','rank','rank-repro','ema','ema-repro','ema-followup','balance','head','context','combo','combo-repro','alias','depth','select','select-repro','hz','asl','ssl','noise','wander','noise-repro','sam','curve','confidence','experts','mix','pool','pool-repro','external','adapt','grid','width','global','norm','recurrent','finalize','ensemble','ensemble-final'), default='pretrain')
    parser.add_argument('--validation-fold', type=int, choices=(8,9), default=8, help='Quant/rank/EMA: internal 8 or confirmation 9')
    parser.add_argument('--remote-data-dir', default=config.get('data_dir'), help='Reuse packed data already on this instance')
    parser.add_argument('--reference-dir', help='Existing remote seed42 bundle for a reproduction study')
    args = parser.parse_args()
    if args.action=='run' and args.study in ('grid','wander','width','global','norm','recurrent','finalize') and args.validation_fold!=8:
        parser.error('This study is fixed to internal fold8')
    if (args.sftp or args.parallel) and args.action!='fetch':
        parser.error('Transport options are only for --action fetch')
    if args.run_dir and args.action=='run':
        parser.error('--run-dir is only for status/fetch')
    if args.action=='run' and args.study in ('rank-repro','ema-repro','combo-repro','noise-repro','pool-repro'):
        group={'rank-repro':'ranking_loss','ema-repro':'weight_averaging','combo-repro':'residual_ema','noise-repro':'signal_noise','pool-repro':'pooling_shrinkage'}[args.study]
        if not args.reference_dir or not re.fullmatch('/workspace/ecg_checkpoints/active/'+group+r'/[0-9]{8}T[0-9]{6}Z',args.reference_dir):
            parser.error(f'{args.study} requires an existing remote {group} --reference-dir')
    elif args.action=='run' and args.study in ('adapt','recurrent'):
        source='external_pretraining' if args.study=='adapt' else 'global_architectures'
        if args.validation_fold!=8 or not args.reference_dir or not re.fullmatch('/workspace/ecg_checkpoints/active/'+source+r'/[0-9]{8}T[0-9]{6}Z',args.reference_dir):
            parser.error(f'{args.study} requires fold8 and an existing {source} --reference-dir')
    elif args.reference_dir:
        parser.error('--reference-dir is only for reproduction execution')
    if args.study not in ('quant','rank','ema') and args.validation_fold!=8:
        parser.error('--validation-fold is only for the quant/rank/ema studies')
    if args.port is None or not 1 <= args.port <= 65535:
        parser.error('port must be between 1 and 65535')
    # Destination arguments must not be parsed as options or remote shell syntax.
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9.-]*', args.host):
        parser.error('Use the IPv4 address or DNS hostname from the SSH command')
    if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_-]*', args.user):
        parser.error('Invalid SSH username')
    identity = []
    if args.identity:
        path = Path(args.identity).expanduser()
        path = (ROOT/path).resolve(strict=True) if not path.is_absolute() else path.resolve(strict=True)
        identity = ['-i', str(path)]
    endpoint = f'{args.user}@{args.host}'
    ssh = ['ssh', '-o', 'ConnectTimeout=20', '-o', 'IdentitiesOnly=yes', '-p', str(args.port), *identity, endpoint]
    scp = ['scp', '-o', 'ConnectTimeout=20', '-o', 'IdentitiesOnly=yes', '-P', str(args.port), *identity]
    staging = ROOT / 'outputs/_transfer'
    staging.mkdir(parents=True, exist_ok=True)
    receipt = staging / 'vast_last_run.json'
    if args.action != 'run':
        job = dict(remote_dir=args.run_dir,host=args.host,port=args.port) if args.run_dir else json.loads(receipt.read_text())
        if (job['host'],job['port']) != (args.host,args.port):
            raise ValueError('Receipt belongs to a different instance endpoint')
        remote = job['remote_dir']
        if not re.fullmatch(r'/workspace/ecg_checkpoints/active/(masked_pretraining|template_morphology|quantitative_features|ranking_loss|weight_averaging|class_balance|nonlinear_readout|extended_context|residual_ema|anti_alias|encoder_depth|checkpoint_selection|input_resolution|asymmetric_loss|latent_pretraining|signal_noise|baseline_wander|sharpness|data_scaling|annotation_weighting|morphology_experts|representation_mixup|pooling_shrinkage|external_pretraining|external_adaptation|sampling_grid|encoder_capacity|global_architectures|normalization_context|recurrent_replication|candidate_finalization|ensemble_selection)/[0-9]{8}T[0-9]{6}Z',remote):
            raise ValueError('Invalid result directory in receipt')
        if args.action == 'status':
            command = f"if test -f {remote}/exit_code.txt; then cat {remote}/exit_code.txt; else echo RUNNING; fi; "
            command += f"tr '\\r' '\\n' < {remote}/console.log | tail -n 12"
            subprocess.run([*ssh,command],check=True)
        else:
            subprocess.run([*ssh,f'test -f {remote}/exit_code.txt'],check=True)
            destination = ROOT/'checkpoints/active'/Path(remote).parent.name/Path(remote).name
            if destination.exists():
                raise FileExistsError(f'Refusing to overwrite existing results: {destination}')
            incoming = staging / ('incoming_'+Path(remote).name)
            incoming.mkdir(exist_ok=True)
            downloaded = incoming/Path(remote).name
            downloaded.mkdir(exist_ok=True)
            # Both transports download one archive, then use identical integrity checks.
            archive_path = incoming/'results.tar.gz'
            if args.sftp:
                download_sftp(remote,archive_path,args.host,args.port,args.user,path if args.identity else None)
            elif args.parallel:
                download_parallel(remote,archive_path,ssh)
            else:
                with archive_path.open('wb') as output:
                    subprocess.run([*ssh,f'tar -czf - -C {remote} .'],stdout=output,check=True)
            with tarfile.open(archive_path,'r:gz') as archive:
                for member in archive:
                    if member.isdir():
                        continue
                    file = (downloaded/member.name).resolve()
                    if not member.isfile() or downloaded.resolve() not in file.parents:
                        raise ValueError(f'Unsafe archive entry: {member.name}')
                    file.parent.mkdir(parents=True,exist_ok=True)
                    with archive.extractfile(member) as source, file.open('wb') as target:
                        shutil.copyfileobj(source,target)
            # Read remote hashes over SSH, then verify every downloaded byte before promotion.
            code = ('import hashlib,json,pathlib; p=pathlib.Path('+repr(remote)+'); '
                    'print(json.dumps({f.relative_to(p).as_posix():hashlib.sha256(f.read_bytes()).hexdigest() '
                    'for f in p.rglob("*") if f.is_file()}))')
            hashes = json.loads(subprocess.check_output([*ssh,'/venv/main/bin/python -c '+shlex.quote(code)],text=True))
            import hashlib
            local_files = {f.relative_to(downloaded).as_posix() for f in downloaded.rglob('*') if f.is_file()}
            if not hashes or local_files != set(hashes):
                raise ValueError('Downloaded file list does not match remote results')
            for name, digest in hashes.items():
                file = (downloaded/name).resolve()
                if downloaded.resolve() not in file.parents or hashlib.sha256(file.read_bytes()).hexdigest()!=digest:
                    raise ValueError(f'Download verification failed: {name}')
            destination.parent.mkdir(parents=True,exist_ok=True)
            if ROOT.resolve() not in downloaded.resolve().parents or ROOT.resolve() not in destination.resolve().parents:
                raise ValueError('Transfer promotion must stay inside the project')
            shutil.move(str(downloaded),str(destination))
            print(f'Downloaded and verified {len(hashes)} files: {destination}')
        return
    revision = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    if not re.fullmatch(r'[0-9a-f]{40}', revision):
        raise ValueError('Cannot determine the source commit')
    print('Checking SSH, GPU, and available server tools before uploading...', flush=True)
    probe = "if [ -f /venv/main/bin/activate ]; then . /venv/main/bin/activate; fi; "
    probe += "command -v git && command -v flock && command -v nohup && python -c " + shlex.quote(
        "import torch; assert torch.cuda.is_available(), 'CUDA GPU unavailable'; "
        "print(torch.__version__, torch.cuda.get_device_name(0)); print(torch.ones(1).cuda().cpu())")
    subprocess.run([*ssh, probe], check=True)
    if args.remote_data_dir:
        if not re.fullmatch(r'/workspace/ecg_data/[A-Za-z0-9_/-]+',args.remote_data_dir) or '..' in args.remote_data_dir:
            raise ValueError('Expected an existing directory under /workspace/ecg_data')
        print('Reusing remote packed cache:',args.remote_data_dir,flush=True)
    else:
        pack_data(staging / 'ecg_transfer.tar.gz')
    # Normalize Windows checkout line endings before sending the Linux script.
    script = staging / 'run_vast.sh'
    script.write_bytes((ROOT / 'tools/run_vast.sh').read_text(encoding='utf-8').encode('utf-8'))
    subprocess.run([*ssh, 'mkdir -p /workspace/ecg_transfer'], check=True)
    print('Uploading setup script' + ('' if args.remote_data_dir else ' and packed cache'),flush=True)
    uploads = [str(script)] if args.remote_data_dir else [str(staging/'ecg_transfer.tar.gz'),str(script)]
    subprocess.run([*scp, *uploads,
                    endpoint + ':/workspace/ecg_transfer/'], check=True)
    command = f'bash /workspace/ecg_transfer/run_vast.sh {revision} {args.study} '+shlex.quote(args.remote_data_dir or '')+f' {args.validation_fold}'
    if args.reference_dir:
        command+=' '+shlex.quote(args.reference_dir)
    result = subprocess.run([*ssh, command],capture_output=True,text=True)
    print(result.stdout,flush=True)
    if result.stderr: print(result.stderr,flush=True)
    result.check_returncode()
    remote = next(line.removeprefix('ECG_RUN_DIR=') for line in result.stdout.splitlines() if line.startswith('ECG_RUN_DIR='))
    receipt.write_text(json.dumps(dict(remote_dir=remote,host=args.host,port=args.port,study=args.study,revision=revision,validation_fold=7 if args.study in ('select','select-repro') else None if args.study in ('ema-followup','ensemble','ensemble-final') else args.validation_fold if args.study in ('quant','rank','rank-repro','ema','ema-repro','balance','head','context','combo','combo-repro','alias','depth','hz','asl','ssl','noise','wander','noise-repro','sam','curve','confidence','experts','mix','pool','pool-repro','external','adapt','grid','width','global','norm','recurrent','finalize') else 9),indent=2))
    print('Remote launch finished. Follow the log and result path printed above.', flush=True)


if __name__ == '__main__':
    main()
