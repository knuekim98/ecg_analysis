"""Run the two matched crop-consistency arms, validation and alignment checks."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from approach_a.cache import ROOT, PEAK_FILE
from approach_a.consistency import MODEL_NAMES
from approach_a.summarize_consistency import validate_run, checkpoint_stem


def training_commands(data_dir, cache_dir, output_dir, num_workers=0, study='consistency'):
    names=MODEL_NAMES
    if study=='readout':
        from approach_a.readout import MODEL_NAMES as names
    return [[sys.executable,'-u',str(ROOT/f'approach_a/train_{study}.py'),
             '--model',name,'--data-dir',str(data_dir),'--cache-dir',str(cache_dir),
             '--output-dir',str(output_dir),'--epochs','40','--patience','5',
             '--batch-size','128','--num-workers',str(num_workers),'--lr','0.0003','--seed','42']
            for name in names]


def main(study='consistency'):
    names,protocol=MODEL_NAMES,'crop_consistency_v1'
    if study=='readout':
        from approach_a.readout import MODEL_NAMES as names
        protocol='coarse_readout_v1'
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=ROOT/'data/ptb-xl/1.0.3')
    parser.add_argument('--cache-dir',type=Path,default=ROOT/'data/cache')
    parser.add_argument('--output-dir',type=Path,default=ROOT/f'checkpoints/approach_a/{study}_colab')
    parser.add_argument('--num-workers',type=int,default=0,help='Use 2 in Colab')
    args=parser.parse_args()
    if args.num_workers<0:
        parser.error('num-workers must be non-negative')
    args.data_dir,args.cache_dir,args.output_dir=(p.resolve() for p in (args.data_dir,args.cache_dir,args.output_dir))
    environment=dict(protocol=protocol,
        git_commit=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        python=platform.python_version(),torch=str(torch.__version__),cuda=torch.version.cuda,
        device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
        threads=4,workers=args.num_workers,data_dir=str(args.data_dir),cache_dir=str(args.cache_dir),
        qrs_sha256=hashlib.sha256((args.cache_dir/PEAK_FILE).read_bytes()).hexdigest())
    args.output_dir.mkdir(parents=True,exist_ok=True)
    env_path=args.output_dir/'environment.json'
    if env_path.exists() and json.loads(env_path.read_text())!=environment:
        raise ValueError('Environment changed: use a new output folder for BOTH runs')
    env_path.write_text(json.dumps(environment,indent=2),encoding='utf-8')
    print('Training environment:',environment,flush=True)
    for i,(name,command) in enumerate(zip(names,training_commands(
            args.data_dir,args.cache_dir,args.output_dir,args.num_workers,study)),start=1):
        print(f'Model {i}/2: {name}',flush=True)
        stem=checkpoint_stem(name,study)
        checkpoint=args.output_dir/(stem+'.pt')
        # Interrupted epochs are restarted; optimizer/RNG resume is not implemented.
        if checkpoint.exists():
            report=args.output_dir/(stem+'_validation')/'run.json'
            if not report.exists():
                raise ValueError('Incomplete export: inspect checkpoint or use a fresh output folder')
            run=json.loads(report.read_text())
            validate_run(run,name,study)
            if (run['num_workers']!=args.num_workers or run['torch_version']!=str(torch.__version__)
                    or run['device']!=('cuda' if torch.cuda.is_available() else 'cpu')):
                raise ValueError('Existing run uses different execution settings')
            print('Already complete:',name,flush=True)
        else:
            subprocess.run(command,check=True,cwd=ROOT)
        subprocess.run([sys.executable,'-u',str(ROOT/f'approach_a/check_{study}.py'),
            '--checkpoint',str(checkpoint),'--data-dir',str(args.data_dir),'--cache-dir',str(args.cache_dir),
            '--output-dir',str(args.output_dir/(stem+'_alignment'))],check=True,cwd=ROOT)
    subprocess.run([sys.executable,'-u',str(ROOT/f'approach_a/summarize_{study}.py'),
        '--checkpoint-dir',str(args.output_dir),'--data-dir',str(args.data_dir)],check=True,cwd=ROOT)


if __name__=='__main__':
    main()
