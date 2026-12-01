from pathlib import Path
import argparse
import sys
import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ecg.beat.audit_study import audit
from ecg.beat.cache import ROOT, CLASSES
from ecg.beat.preprocessing import build_dataloaders
from ecg.beat.summarize_study import checkpoint_stem
from ecg.paths import output_dir
from experiments.active.morphology_experts.model import ExpertModel, MODEL_NAMES, KEYS


def analyze(folder):
    audit(folder, 'experts')
    out = output_dir('experts') / folder.name
    rows = []
    for key, name in zip(KEYS[1:], MODEL_NAMES[1:]):
        state = torch.load(folder / (checkpoint_stem(name, 'experts') + '.pt'), map_location='cpu')
        model = ExpertModel(name).eval()
        model.load_state_dict(state['model'], strict=True)
        loaders, _, _ = build_dataloaders(ROOT/'data/ptb-xl/1.0.3', ROOT/'data/cache',
                                        batch_size=128, normalization=state['normalization'], validation_fold=8)
        scores, targets = [], []
        with torch.no_grad():
            for batch in tqdm(loaders['val'], desc=f'Expert usage {key}', mininterval=1):
                scores.append(model.expert_scores(batch).numpy())
                targets.append(batch['labels'].numpy())
        scores, targets = np.concatenate(scores), np.concatenate(targets)
        weight = model.head.weight.detach()
        cosine = torch.nn.functional.cosine_similarity(weight[:, 0], weight[:, 1], dim=-1).numpy()
        distance = (weight[:, 0]-weight[:, 1]).norm(dim=-1).numpy()
        for c, label in enumerate(CLASSES):
            for group, use in [('all', np.ones(len(targets), dtype=bool)), ('positive', targets[:, c] == 1),
                               ('negative', targets[:, c] == 0)]:
                gap = scores[use, c, 0] - scores[use, c, 1]
                fraction = float((gap > 0).mean())
                rows.append(dict(model=key, class_name=label, group=group, records=int(use.sum()),
                                 expert0_fraction=fraction, tie_fraction=float((gap == 0).mean()),
                                 mean_abs_gap=float(np.abs(gap).mean()), weight_cosine=float(cosine[c]),
                                 weight_difference_l2=float(distance[c])))
    pd.DataFrame(rows).to_csv(out/'expert_usage.csv', index=False)


if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--checkpoint-dir',type=Path,required=True)
    analyze(parser.parse_args().checkpoint_dir.resolve())
