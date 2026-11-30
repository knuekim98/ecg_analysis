"""Reuse the verified seed-42 pair, then train unchanged pairs at seeds 43 and 44."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ecg.beat.cache import ROOT, PEAK_FILE
from ecg.beat.summarize_study import checkpoint_stem, validate_run
from ecg.paths import experiment_dir
from experiments.active.ranking_loss.model import MODEL_NAMES

SEEDS = (42, 43, 44)
TRAINING_FILES = (
    'ecg/beat/train.py', 'ecg/beat/consistency.py', 'ecg/beat/models.py',
    'ecg/beat/attention_pooling.py', 'ecg/beat/preprocessing.py', 'ecg/beat/tokenization.py',
    'ecg/beat/cache.py', 'ecg/baseline/cache_utils.py', 'ecg/baseline/normalization.py',
    'ecg/baseline/cnn_model.py', 'experiments/active/ranking_loss/train.py',
    'experiments/active/ranking_loss/model.py', 'experiments/active/ranking_loss/loss.py',
)


def file_hashes(folder):
    return {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob('*')) if p.is_file()}


def unchanged_training_source(revision, files=None):
    if not re.fullmatch(r'[0-9a-f]{40}', revision):
        raise ValueError('Invalid reference source commit')
    hashes = {}
    for name in TRAINING_FILES if files is None else files:
        original = subprocess.check_output(['git','-C',str(ROOT),'show',f'{revision}:{name}']).decode('utf-8').replace('\r\n','\n')
        current = (ROOT/name).read_text(encoding='utf-8')
        if original != current:
            raise ValueError(f'Training code changed since seed 42: {name}')
        hashes[name] = hashlib.sha256(current.encode('utf-8')).hexdigest()
    return hashes


def preserve_reference(source, destination):
    hashes = file_hashes(source)
    if destination.exists():
        if file_hashes(destination) != hashes:
            raise ValueError('Existing seed42 bundle differs; refusing to overwrite')
    else:
        shutil.copytree(source, destination)
    if file_hashes(destination) != hashes:
        raise ValueError('Seed42 copy verification failed')
    return hashes


def training_files(study):
    if study=='rank':
        return TRAINING_FILES
    if study!='ema':
        raise ValueError(study)
    return tuple(p for p in TRAINING_FILES if not p.startswith('experiments/')) + (
        'experiments/active/weight_averaging/train.py','experiments/active/weight_averaging/model.py')


def main(study='rank'):
    names,field=MODEL_NAMES,'ranking'
    if study=='ema':
        from experiments.active.weight_averaging.model import MODEL_NAMES as names
        field='averaging'
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-dir',type=Path,required=True)
    parser.add_argument('--data-dir',type=Path,required=True)
    parser.add_argument('--cache-dir',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--num-workers',type=int,default=2)
    args=parser.parse_args()
    source,output=args.reference_dir.resolve(),args.output_dir.resolve()
    if source==output or source in output.parents or output in source.parents:
        raise ValueError('Use a separate output folder for the reproduction study')
    if (source/'exit_code.txt').read_text().strip()!='0':
        raise ValueError('Reference run did not finish successfully')
    revision=(source/'source_commit.txt').read_text().strip()
    hashes=unchanged_training_source(revision,training_files(study))
    previous=json.loads((source/'environment.json').read_text())
    current=dict(python=platform.python_version(),torch=str(torch.__version__),cuda=torch.version.cuda,
                 device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
                 threads=4,workers=args.num_workers,
                 qrs_sha256=hashlib.sha256((args.cache_dir/PEAK_FILE).read_bytes()).hexdigest())
    if any(previous[k]!=v for k,v in current.items()):
        raise ValueError('Reference and new runs require the same execution environment and QRS cache')
    for name in names:
        run=json.loads((source/(checkpoint_stem(name,study)+'_validation')/'run.json').read_text())
        validate_run(run,name,study)
        if run[field]['validation_fold']!=8:
            raise ValueError('Reproduction is restricted to the original internal fold 8')
    output.mkdir(parents=True,exist_ok=True)
    copied=preserve_reference(source,output/'seed42')
    record=dict(protocol=('ranking' if study=='rank' else 'ema')+'_repro_42_43_44_v1',seeds=list(SEEDS),validation_fold=8,
                reference_dir=str(source),reference_commit=revision,reference_files=copied,
                unchanged_training_source_sha256=hashes,environment=current)
    provenance=output/'reproduction.json'
    if provenance.exists() and json.loads(provenance.read_text())!=record:
        raise ValueError('Reproduction configuration changed')
    provenance.write_text(json.dumps(record,indent=2),encoding='utf-8')
    for seed in SEEDS[1:]:
        print(f'Reproduction seed {seed}: two matched arms',flush=True)
        subprocess.run([sys.executable,'-u',str(experiment_dir(study)/'run.py'),
            '--data-dir',str(args.data_dir),'--cache-dir',str(args.cache_dir),
            '--output-dir',str(output/f'seed{seed}'),'--num-workers',str(args.num_workers),
            '--validation-fold','8','--seed',str(seed)],check=True,cwd=ROOT)
    subprocess.run([sys.executable,'-u',str(experiment_dir(study)/'repro.py'),
        '--checkpoint-dir',str(output),'--data-dir',str(args.data_dir)],check=True,cwd=ROOT)


if __name__=='__main__':
    main()
