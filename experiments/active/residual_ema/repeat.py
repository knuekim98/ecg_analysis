"""Preserve the seed42 factorial and run unchanged seeds43/44 if selected for follow-up."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from ecg.beat.cache import ROOT, PEAK_FILE
from ecg.beat.repeat_study import SEEDS, TRAINING_FILES, unchanged_training_source, preserve_reference
from ecg.beat.summarize_study import checkpoint_stem, validate_run
from experiments.active.residual_ema.model import MODEL_NAMES

FILES=tuple(p for p in TRAINING_FILES if not p.startswith('experiments/'))+(
    'experiments/active/residual_ema/train.py','experiments/active/residual_ema/model.py',
    'experiments/active/nonlinear_readout/model.py','experiments/active/weight_averaging/model.py')
PROTOCOL='residual_ema_factorial_repro_42_43_44_v1'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-dir',type=Path,required=True)
    parser.add_argument('--data-dir',type=Path,required=True)
    parser.add_argument('--cache-dir',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--num-workers',type=int,default=2)
    args=parser.parse_args()
    source,output=args.reference_dir.resolve(),args.output_dir.resolve()
    if source==output or source in output.parents or output in source.parents:raise ValueError('Use independent output directory')
    if (source/'exit_code.txt').read_text().strip()!='0':raise ValueError('Reference is incomplete')
    revision=(source/'source_commit.txt').read_text().strip()
    hashes=unchanged_training_source(revision,FILES)
    environment=dict(python=platform.python_version(),torch=str(torch.__version__),cuda=torch.version.cuda,
        device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',threads=4,workers=args.num_workers,
        qrs_sha256=hashlib.sha256((args.cache_dir/PEAK_FILE).read_bytes()).hexdigest())
    previous=json.loads((source/'environment.json').read_text())
    if any(previous[k]!=v for k,v in environment.items()):raise ValueError('Environment/cache differs from seed42')
    for name in MODEL_NAMES:
        run=json.loads((source/(checkpoint_stem(name,'combo')+'_validation')/'run.json').read_text())
        validate_run(run,name,'combo')
    output.mkdir(parents=True,exist_ok=True)
    copied=preserve_reference(source,output/'seed42')
    record=dict(protocol=PROTOCOL,seeds=list(SEEDS),validation_fold=8,reference_dir=str(source),
        reference_commit=revision,reference_files=copied,unchanged_training_source_sha256=hashes,environment=environment)
    path=output/'reproduction.json'
    if path.exists() and json.loads(path.read_text())!=record:raise ValueError('Reproduction configuration changed')
    path.write_text(json.dumps(record,indent=2))
    for seed in SEEDS[1:]:
        subprocess.run([sys.executable,'-u',str(Path(__file__).with_name('run.py')),
            '--data-dir',str(args.data_dir),'--cache-dir',str(args.cache_dir),'--output-dir',str(output/f'seed{seed}'),
            '--num-workers',str(args.num_workers),'--validation-fold','8','--seed',str(seed)],check=True,cwd=ROOT)
    subprocess.run([sys.executable,'-u',str(Path(__file__).with_name('repro.py')),
        '--checkpoint-dir',str(output),'--data-dir',str(args.data_dir)],check=True,cwd=ROOT)


if __name__=='__main__':main()
