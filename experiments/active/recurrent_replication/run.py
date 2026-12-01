"""Preserve seed42 and train two new paired seeds at fixed LR .001."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import pandas as pd
import torch
from torch.utils.data import DataLoader
from ecg.beat.evaluate import score_predictions
from experiments.active.global_architectures.model import arm_name
from experiments.active.global_architectures.data import prepare, loaders, Waveforms
from experiments.active.global_architectures.train import fit, TRAINING, predict, export_predictions
from experiments.active.signal_noise.data import RecordNoise
from experiments.active.baseline_wander.data import BaselineWander

PROTOCOL = 'full_record_recurrent_3seed_v1'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data-dir', 'cache-dir', 'output-dir', 'reference-dir'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--num-workers', type=int, default=2)
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    if (out/'seed42').exists():
        raise FileExistsError('Use a fresh result directory')
    if not torch.cuda.is_available():
        raise RuntimeError('Use the research GPU')
    torch.set_num_threads(4)
    reference = json.loads((args.reference_dir/'environment.json').read_text())
    if reference['torch'] != str(torch.__version__) or reference['device'] != torch.cuda.get_device_name(0) or reference['workers'] != args.num_workers:
        raise ValueError('Reference hardware/library/worker configuration differs')
    datasets, frame, y, cohort = prepare(args.data_dir, args.cache_dir, reference['normalization'])
    for field, value in cohort.items():
        if reference[field] != value:
            raise ValueError('Reference cohort differs: '+field)
    target = out/'seed42'
    target.mkdir()
    hashes = {}
    rows, stress_rows = [], []
    for name in ('cnn', 'bigru'):
        arm = arm_name(name, .001)
        run = json.loads((args.reference_dir/(arm+'_validation')/'run.json').read_text())
        path = args.reference_dir/(arm+'.pt')
        if run['training'] != TRAINING or run['learning_rate'] != .001 or hashlib.sha256(path.read_bytes()).hexdigest() != run['checkpoint_sha256']:
            raise ValueError('Reference recipe/hash differs')
        files = [path, *sorted((args.reference_dir/(arm+'_validation')).iterdir()),
                 *sorted(args.reference_dir.glob(arm+'_*mv.csv'))]
        for source in files:
            relative = source.relative_to(args.reference_dir)
            destination = target/relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            if hashlib.sha256(destination.read_bytes()).hexdigest() != digest:
                raise ValueError('Seed42 copy mismatch')
            hashes[str(relative)] = digest
        rows.append(dict(seed=42, model=name, reused=True, best_epoch=run['best_epoch'],
                         epochs=len(run['history']), training_seconds=run['training_seconds'], **run['validation']))
    environment = dict(protocol=PROTOCOL, seeds=[42, 43, 44], fixed_lr=.001, cohort=cohort,
                       reference=str(args.reference_dir), reference_environment=reference, reference_files=hashes,
                       git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                       torch=str(torch.__version__), device=torch.cuda.get_device_name(0), workers=args.num_workers)
    (out/'reproduction.json').write_text(json.dumps(environment, indent=2), encoding='utf-8')
    for seed in (43, 44):
        part = out/f'seed{seed}'
        part.mkdir()
        for name in ('cnn', 'bigru'):
            model, info, _ = fit(name, .001, loaders(datasets, args.num_workers, seed), cohort,
                                 frame, part, torch.device('cuda'), seed=seed)
            rows.append(dict(seed=seed, model=name, reused=False, best_epoch=info['best_epoch'],
                             epochs=len(info['history']), training_seconds=info['training_seconds'], **info['validation']))
            val = datasets['val']
            for stress, transform in (('gaussian_0.02mv', RecordNoise(.02,2026)), ('wander_0.05mv', BaselineWander(.05,2026))):
                ds = Waveforms(val.signals, val.indices, val.labels, val.ids, val.normalization, transform)
                truth, p, _ = predict(model, DataLoader(ds, batch_size=128, num_workers=args.num_workers, pin_memory=True),
                                       torch.device('cuda'), f'{seed}/{name}/{stress}')
                export_predictions(part/(arm_name(name,.001,seed)+'_'+stress+'.csv'), frame, truth, p)
                stress_rows.append(dict(seed=seed, model=name, stress=stress, **score_predictions(truth,p)))
            del model
            torch.cuda.empty_cache()
            pd.DataFrame(rows).to_csv(out/'per_seed.csv', index=False)
            pd.DataFrame(stress_rows).to_csv(out/'new_seed_stress.csv', index=False)
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
