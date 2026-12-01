"""Fresh fixed-source pairs at 42/43/44; bridge 42 before running new seeds."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import torch
from ecg.beat.cache import ROOT
from ecg.beat.summarize_study import checkpoint_stem
from ecg.paths import experiment_dir

SEEDS=(42,43,44)
def study_spec(study):
    if study=='noise':
        from experiments.active.signal_noise.model import MODEL_NAMES,KEYS
        field='signal_noise'
    elif study=='pool':
        from experiments.active.pooling_shrinkage.model import MODEL_NAMES,KEYS
        field='pooling'
    else:raise ValueError(study)
    return MODEL_NAMES,KEYS,field,study+'_fresh_repro_42_43_44_v1'

BRIDGE_FIELDS=('seed','family','model_name','history','normalization','qrs_cache_sha256',
               'qrs_manifest','signal_noise','initial_state_sha256','best_epoch','classes',
               'num_workers','cpu_threads','device','torch_version')


def bridge(original,current,study='noise'):
    _,_,field,_=study_spec(study)
    fields=tuple(k for k in BRIDGE_FIELDS if k!='signal_noise')+(field,)
    old=torch.load(original,map_location='cpu');new=torch.load(current,map_location='cpu')
    if any(old[k]!=new[k] for k in fields):raise ValueError('Fresh seed42 metadata/history differs')
    if old['model'].keys()!=new['model'].keys() or any(not torch.equal(old['model'][k],new['model'][k]) for k in old['model']):
        raise ValueError('Fresh seed42 tensor state differs')
    filename=original.stem+'_validation/validation_predictions.csv'
    if (original.parent/filename).read_bytes()!=(current.parent/filename).read_bytes():
        raise ValueError('Fresh seed42 predictions differ')
    return dict(model=old['model_name'],state_equal=True,history_equal=True,predictions_bytes_equal=True)


def main(study='noise'):
    names,_,_,protocol=study_spec(study)
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('data-dir','cache-dir','output-dir','reference-dir'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--num-workers',type=int,default=2);args=parser.parse_args()
    if (args.reference_dir/'exit_code.txt').read_text().strip()!='0':raise ValueError('Incomplete original study')
    out=args.output_dir;out.mkdir(parents=True,exist_ok=True)
    if any((out/f'seed{s}').exists() for s in SEEDS):raise FileExistsError('Use a fresh repetition directory')
    revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    record=dict(protocol=protocol,study=study,seeds=list(SEEDS),validation_fold=8,all_fresh=True,
                source_commit=revision,original_seed42=str(args.reference_dir),bridge=[])
    for seed in SEEDS:
        print(f'Fresh paired {study} study seed {seed}',flush=True)
        subprocess.run([sys.executable,'-u',str(experiment_dir(study)/'run.py'),
                        '--data-dir',str(args.data_dir),'--cache-dir',str(args.cache_dir),
                        '--output-dir',str(out/f'seed{seed}'),'--num-workers',str(args.num_workers),
                        '--seed',str(seed)],check=True,cwd=ROOT)
        if seed==42:
            for name in names:
                file=checkpoint_stem(name,study,42)+'.pt'
                record['bridge'].append(bridge(args.reference_dir/file,out/'seed42'/file,study))
            print('Original seed42 tensors, history and prediction bytes reproduced exactly',flush=True)
        (out/'reproduction.json').write_text(json.dumps(record,indent=2))
    subprocess.run([sys.executable,'-u',str(experiment_dir(study)/'repro.py'),
                    '--checkpoint-dir',str(out),'--data-dir',str(args.data_dir)],check=True,cwd=ROOT)


if __name__=='__main__':main()
