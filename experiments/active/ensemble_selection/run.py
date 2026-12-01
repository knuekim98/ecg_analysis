"""Generate OOF1-8 and sealed fold9 confirmation predictions with fixed recipes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
from experiments.active.ensemble_selection.data import Cohort
from experiments.active.ensemble_selection.train import fit

HERE=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('data-dir','cache-dir','output-dir'):parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--num-workers',type=int,default=2)
    args=parser.parse_args();out=args.output_dir
    if not torch.cuda.is_available():raise RuntimeError('Use the configured GPU instance')
    if (out/'study.json').exists() or any(out.rglob('*.pt')):raise FileExistsError('New result directory required')
    out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4)
    selection=json.loads((HERE/'selection.json').read_text())
    cohort=Cohort(args.data_dir,args.cache_dir)
    record=dict(protocol='ensemble_oof_and_confirmation_v1',selection=selection,entries=[],completed_fits=0,
                git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                torch=str(torch.__version__),device=torch.cuda.get_device_name(0),fold9_metrics_opened=False,test_used=False,
                selection_sha256=hashlib.sha256((HERE/'selection.json').read_bytes()).hexdigest())
    jobs=[('oof',f,42,arm,[v for v in range(1,9) if v!=f],[f]) for f in range(1,9) for arm in selection['families']]
    jobs += [('confirmation',9,s,arm,list(range(1,9)),[9]) for s in selection['seeds'] for arm in selection['families']]
    for i,(stage,fold,seed,arm,training,evaluation) in enumerate(jobs,1):
        print(f'BASE FIT {i}/{len(jobs)}: {stage} fold{fold} {arm} seed{seed}',flush=True)
        folder=out/stage/f'fold{fold}'/f'seed{seed}'/arm
        entries=fit(arm,seed,training,evaluation,selection['fixed_epochs'][arm],selection['base_reference_epochs'],
                    cohort,folder,args.num_workers)
        for e in entries:
            e['checkpoint']=Path(e['checkpoint']).relative_to(out).as_posix();e['stage']=stage
        record['entries']+=entries;record['completed_fits']+=1
        (out/'study.json').write_text(json.dumps(record,indent=2))
    print('Completed OOF and sealed confirmation predictions. No fold9 metrics calculated.',flush=True)


if __name__=='__main__':main()
