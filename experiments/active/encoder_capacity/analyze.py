import argparse
import hashlib
import json
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from ecg.beat.audit_study import audit
from ecg.beat.cache import ROOT
from ecg.paths import output_dir


def verify_anchor(folder):
    original=ROOT/'checkpoints/active/pooling_shrinkage/20261201T062423Z/pool_beat-pool-control_qrs-v1_seed42.pt'
    current=folder/'width_beat-width-control_qrs-v1_seed42.pt'
    a=torch.load(original,map_location='cpu');b=torch.load(current,map_location='cpu')
    for field in ('history','normalization','qrs_manifest','qrs_cache_sha256','initial_state_sha256','seed','best_epoch'):
        if a[field]!=b[field]:raise ValueError('Original100 Hz control differs: '+field)
    if a['model'].keys()!=b['model'].keys() or any(not torch.equal(a['model'][key],b['model'][key]) for key in a['model']):raise ValueError('Control tensors differ')
    def prediction(path):return path.parent/(path.stem+'_validation')/'validation_predictions.csv'
    if prediction(original).read_bytes()!=prediction(current).read_bytes():raise ValueError('Control prediction bytes differ')
    out=output_dir('width')/folder.name;out.mkdir(parents=True,exist_ok=True)
    (out/'anchor.json').write_text(json.dumps(dict(history_equal=True,tensors_equal=True,predictions_bytes_equal=True,
        original_sha256=hashlib.sha256(original.read_bytes()).hexdigest(),current_sha256=hashlib.sha256(current.read_bytes()).hexdigest()),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--checkpoint-dir',type=Path,required=True)
    folder=parser.parse_args().checkpoint_dir.resolve();verify_anchor(folder);audit(folder,'width')
