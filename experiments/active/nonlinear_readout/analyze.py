"""CPU replay, paired robustness and the predeclared primary/nonlinearity decisions."""
import argparse
import json
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ecg.beat.audit_study import audit
from ecg.beat.cache import CLASSES
from ecg.paths import output_dir


def decision(paired, robust):
    primary = paired[paired.contrast=='gelu minus control'].set_index('metric')
    mechanism = paired[paired.contrast=='gelu minus affine'].set_index('metric')
    robustness = robust[robust.contrast=='gelu minus control'].set_index('metric')
    checks = dict(auroc_ci_above_zero=bool(primary.loc['macro_auroc','ci95_low']>0),
        ap_nonnegative=bool(primary.loc['macro_ap','delta']>=0),
        no_class_entire_ci_below_zero=bool((primary.loc[[c+'_auroc' for c in CLASSES],'ci95_high']>=0).all()),
        worst_offset_not_entirely_below_zero=bool(robustness.loc['worst_offset_auroc','ci95_high']>=0))
    return dict(primary_contrast='gelu minus control', further_seed_candidate=all(checks.values()),
        checks=checks, nonlinearity_supported=bool(mechanism.loc['macro_auroc','ci95_low']>0),
        validation_fold=8, seed=42, fold9_used=False, fold10_used=False)


def analyze(folder):
    out = output_dir('head')/folder.name
    audit(folder, 'head', destination=out)
    result = decision(pd.read_csv(folder/'paired_deltas.csv'), pd.read_csv(out/'robustness_paired_deltas.csv'))
    (out/'decision.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint-dir', type=Path, required=True)
    args = parser.parse_args()
    analyze(args.checkpoint_dir.resolve())
