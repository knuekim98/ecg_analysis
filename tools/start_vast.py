"""Upload the existing packed cache and launch the masked-pretraining study over SSH."""
import argparse
from pathlib import Path
import shlex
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


def pack_data(destination):
    sources = [ROOT / 'data' / name for name in FILES]
    for path in sources:
        if not path.is_file():
            raise FileNotFoundError(path)
    with tarfile.open(destination, 'w:gz', compresslevel=1, dereference=True) as archive:
        for i, (name, path) in enumerate(zip(FILES, sources), 1):
            print(f'Packing {i}/{len(FILES)}: {name} ({path.stat().st_size / 1e6:.1f} MB)', flush=True)
            archive.add(path, arcname=name, recursive=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='38.34.175.110', help='Host from the Vast SSH command')
    parser.add_argument('--port', type=int, required=True, help='External SSH port, not the Jupyter/web port')
    parser.add_argument('--user', default='root')
    parser.add_argument('--identity', type=Path, help='Optional local SSH private-key file; never uploaded')
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error('port must be between 1 and 65535')
    # Destination arguments must not be parsed as options or remote shell syntax.
    import re
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9.-]*', args.host):
        parser.error('Use the IPv4 address or DNS hostname from the SSH command')
    if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_-]*', args.user):
        parser.error('Invalid SSH username')
    identity = []
    if args.identity:
        path = args.identity.expanduser().resolve(strict=True)
        identity = ['-i', str(path)]
    endpoint = f'{args.user}@{args.host}'
    ssh = ['ssh', '-o', 'ConnectTimeout=20', '-o', 'IdentitiesOnly=yes', '-p', str(args.port), *identity, endpoint]
    scp = ['scp', '-o', 'ConnectTimeout=20', '-o', 'IdentitiesOnly=yes', '-P', str(args.port), *identity]
    revision = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    if not re.fullmatch(r'[0-9a-f]{40}', revision):
        raise ValueError('Cannot determine the source commit')
    print('Checking SSH, GPU, and available server tools before uploading...', flush=True)
    probe = "if [ -f /venv/main/bin/activate ]; then . /venv/main/bin/activate; fi; "
    probe += "command -v git && command -v flock && command -v nohup && python -c " + shlex.quote(
        "import torch; assert torch.cuda.is_available(), 'CUDA GPU unavailable'; "
        "print(torch.__version__, torch.cuda.get_device_name(0)); print(torch.ones(1).cuda().cpu())")
    subprocess.run([*ssh, probe], check=True)
    staging = ROOT / 'outputs/_transfer'
    staging.mkdir(parents=True, exist_ok=True)
    pack_data(staging / 'ecg_transfer.tar.gz')
    # Normalize Windows checkout line endings before sending the Linux script.
    script = staging / 'run_vast.sh'
    script.write_bytes((ROOT / 'tools/run_vast.sh').read_text(encoding='utf-8').encode('utf-8'))
    subprocess.run([*ssh, 'mkdir -p /workspace/ecg_transfer'], check=True)
    print('Uploading packed data (scp displays transfer progress)...', flush=True)
    subprocess.run([*scp, str(staging / 'ecg_transfer.tar.gz'), str(script),
                    endpoint + ':/workspace/ecg_transfer/'], check=True)
    subprocess.run([*ssh, f'bash /workspace/ecg_transfer/run_vast.sh {revision}'], check=True)
    print('Remote launch finished. Follow the log and result path printed above.', flush=True)


if __name__ == '__main__':
    main()
