"""Run the bounded standalone shortlist study; no candidate combinations or test folds."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
from experiments.active.encoder_depth.model import configure_precision
from experiments.active.global_architectures.analyze import load_checkpoint
from experiments.active.global_architectures.data import prepare, loaders
from experiments.active.global_architectures.model import arm_name
from experiments.active.global_architectures.train import fit as global_fit
from experiments.active.normalization_context.run import fit as detrend_fit
from experiments.active.candidate_finalization.specs import (PROTOCOL, SEEDS, ARMS, FAMILIES, NAMES,
    BASE_REFERENCE, PRECISION, planned_fits, reference_path)
from experiments.active.candidate_finalization.evaluate import evaluate_checkpoint


def legacy_fit(arm, seed, folder, args):
    family = FAMILIES[arm]
    name = 'beat-avg-online' if arm == 'ema' else NAMES[arm]
    previous = sys.argv
    sys.argv = ['train', '--model', name, '--data-dir', str(args.data_dir), '--cache-dir', str(args.cache_dir),
                '--output-dir', str(folder), '--epochs', '40', '--patience', '5', '--batch-size', '128',
                '--num-workers', str(args.num_workers), '--lr', '.0003', '--seed', str(seed), '--validation-fold', '8']
    try:
        configure_precision()
        runpy.run_module('experiments.active.'+family+'.train', run_name='__main__')
        if torch.backends.cudnn.allow_tf32 or torch.backends.cuda.matmul.allow_tf32:
            raise ValueError('Candidate precision changed during training')
    finally:
        sys.argv = previous
    return sorted(folder.glob('*.pt'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data-dir', 'cache-dir', 'output-dir'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--num-workers', type=int, default=2)
    args = parser.parse_args()
    out, root = args.output_dir, args.output_dir.parents[1]
    out.mkdir(parents=True, exist_ok=True)
    if (out/'study.json').exists() or any(out.rglob('*.pt')):
        raise FileExistsError('Use a fresh result directory')
    if not torch.cuda.is_available():
        raise RuntimeError('This study requires the research GPU')
    torch.set_num_threads(4)
    configure_precision()
    pinned = json.loads(Path(__file__).with_name('reference_hashes.json').read_text())
    for relative, expected in pinned.items():
        path = root/relative
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError('Pinned reference differs: '+relative)
    entries = []
    record = dict(protocol=PROTOCOL, seeds=list(SEEDS), precision=PRECISION, planned_new_fits=21,
                  git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                  torch=str(torch.__version__), device=torch.cuda.get_device_name(0), workers=args.num_workers,
                  reference_hashes=pinned, validation_fold=8, ensembles=False, entries=entries)
    def register(arm, seed, checkpoint, reused):
        audit_dir = out/'audits'/arm/f'seed{seed}'
        info = evaluate_checkpoint(arm, checkpoint, audit_dir, args.data_dir, args.cache_dir,
                                   args.num_workers, torch.device('cuda'))
        if info['seed'] != seed:
            raise ValueError('Registered seed does not match the checkpoint')
        entry = dict(arm=arm,seed=seed,reused=reused,checkpoint=checkpoint.relative_to(out).as_posix(),
                     audit=audit_dir.relative_to(out).as_posix(),checkpoint_sha256=info['checkpoint_sha256'])
        entries.append(entry)
        (out/'study.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
        gc.collect()
        torch.cuda.empty_cache()
    # Keep the exact old weights and exported probabilities, then audit them using common stresses.
    for arm in ('detrend','wander_control','wander','noise_control','noise','grid','bigru'):
        for seed in SEEDS if arm == 'bigru' else (42,):
            source = reference_path(root, arm, seed)
            target = out/'references'/arm/f'seed{seed}'/source.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            shutil.copytree(source.with_name(source.stem+'_validation'), target.with_name(target.stem+'_validation'))
            register(arm,seed,target,True)
    for index,(arm,seed) in enumerate(planned_fits(),1):
        print(f'Candidate fit {index}/21: {arm}, seed {seed}',flush=True)
        folder = out/arm/f'seed{seed}'
        folder.mkdir(parents=True)
        if arm == 'bigru_dropout':
            datasets,frame,_,cohort = prepare(args.data_dir,args.cache_dir)
            global_fit('bigru',.001,loaders(datasets,args.num_workers,seed),cohort,frame,folder,
                       torch.device('cuda'),seed=seed,dropout=.4)
            checkpoints = [folder/(arm_name('bigru',.001,seed,.4)+'.pt')]
        elif arm == 'detrend':
            detrend_fit(arm,SimpleNamespace(**{**vars(args),'output_dir':folder}),seed=seed)
            checkpoints = [folder/'detrend.pt']
        else:
            checkpoints = legacy_fit(arm,seed,folder,args)
        for checkpoint in checkpoints:
            state = load_checkpoint(checkpoint)
            alias = 'base' if state['model_name'] == 'beat-avg-online' else arm
            if alias == 'base':
                previous = load_checkpoint(root/BASE_REFERENCE.format(seed=seed))
                if previous['initial_state_sha256'] != state['initial_state_sha256'] or not all(
                        torch.equal(value,state['model'][key]) for key,value in previous['model'].items()):
                    raise ValueError('IEEE online control does not reproduce the saved A weights')
            register(alias,seed,checkpoint,False)
    if {(e['arm'],e['seed']) for e in entries} != {(a,s) for a in ARMS for s in SEEDS}:
        raise ValueError('Incomplete candidate evidence')
    record['completed_new_fits'] = len(planned_fits())
    (out/'study.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    print('All 21 fits and 33 standalone model audits completed.',flush=True)


if __name__ == '__main__':
    main()
