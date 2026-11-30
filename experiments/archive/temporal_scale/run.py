"""Run both models sequentially on this machine; invoked explicitly by the user."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
import subprocess
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ecg.beat.cache import ROOT, PEAK_FILE
from experiments.archive.temporal_scale.model import MODEL_NAMES


def training_commands(data_dir, cache_dir, output_dir, num_workers=0):
    return [[sys.executable, "-u", str(ROOT/"experiments/archive/temporal_scale/train.py"),
             "--model", name, "--data-dir", str(data_dir), "--cache-dir", str(cache_dir),
             "--output-dir", str(output_dir), "--epochs", "40", "--patience", "5",
             "--batch-size", "128", "--num-workers", str(num_workers), "--lr", "0.0003", "--seed", "42"]
            for name in MODEL_NAMES]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT/"data/ptb-xl/1.0.3")
    parser.add_argument("--cache-dir", type=Path, default=ROOT/"data/cache")
    parser.add_argument("--output-dir", type=Path, default=ROOT/"checkpoints/archive/temporal_scale")
    parser.add_argument("--num-workers", type=int, default=0, help="0 for local CPU; 2 for Colab GPU")
    parser.add_argument("--alignment", action="store_true", help="Also run five fixed-checkpoint crop offsets")
    args = parser.parse_args()
    if args.num_workers < 0:
        parser.error("num-workers must be non-negative")
    args.data_dir, args.cache_dir, args.output_dir = (p.resolve() for p in (args.data_dir,args.cache_dir,args.output_dir))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    environment = {"git_commit":subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip(),
                   "python":platform.python_version(),"torch":str(torch.__version__),"cuda":torch.version.cuda,
                   "device":torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                   "threads":4,"workers":args.num_workers,"data_dir":str(args.data_dir),"cache_dir":str(args.cache_dir),
                   "qrs_sha256":hashlib.sha256((args.cache_dir/PEAK_FILE).read_bytes()).hexdigest()}
    path = args.output_dir/"environment.json"
    if path.exists() and json.loads(path.read_text()) != environment:
        raise ValueError("Environment changed: use a new output folder for both runs")
    path.write_text(json.dumps(environment,indent=2),encoding="utf-8")
    print("Training environment:",environment,flush=True)
    commands = training_commands(args.data_dir,args.cache_dir,args.output_dir,args.num_workers)
    for index, (name, command) in enumerate(zip(MODEL_NAMES, commands), start=1):
        print(f"Model {index}/{len(MODEL_NAMES)}: {name}",flush=True)
        # shortcut: interrupted runs restart; add optimizer/RNG saves if epoch-level resume becomes necessary.
        stem=f"scale_{name}_qrs-v1_seed42"
        checkpoint=args.output_dir/(stem+".pt")
        if checkpoint.exists():
            report=args.output_dir/(stem+"_validation")/"run.json"
            if not report.exists():
                raise ValueError("Incomplete export: inspect checkpoint or use a fresh output folder")
            run=json.loads(report.read_text())
            if not (run['model_name']==name and run['seed']==42 and run['max_epochs']==40 and run['patience']==5
                    and run['batch_size']==128 and run['lr']==3e-4 and run['weight_decay']==.01
                    and run['num_workers']==args.num_workers and run['cpu_threads']==4
                    and run['device']==('cuda' if torch.cuda.is_available() else 'cpu')):
                raise ValueError("Existing run differs from this protocol")
            print("Already complete:",name,flush=True)
        else:
            subprocess.run(command,check=True,cwd=ROOT)
        if args.alignment:
            subprocess.run([sys.executable,"-u",str(ROOT/"experiments/archive/temporal_scale/check.py"),
                "--checkpoint",str(checkpoint),"--data-dir",str(args.data_dir),"--cache-dir",str(args.cache_dir),
                "--output-dir",str(args.output_dir/(stem+"_alignment"))],check=True,cwd=ROOT)
    subprocess.run([sys.executable,"-u",str(ROOT/"experiments/archive/temporal_scale/summarize.py"),
        "--checkpoint-dir",str(args.output_dir),"--data-dir",str(args.data_dir)],check=True,cwd=ROOT)


if __name__ == "__main__":
    main()
