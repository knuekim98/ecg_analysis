"""Two matched runs: auxiliary weight 0 or 0.3; select by primary validation BCE."""
import ast
from pathlib import Path
import sys

import pandas as pd
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from approach_a.cache import CLASSES, read_metadata
from approach_a.train import main
from hierarchy.models import MODEL_NAMES, PARENTS, SUBCLASSES, SubclassModel


def subclass_target(codes, mapping):
    # Match official presence-based labels: likelihood 0 means unspecified, not a negative.
    present = {mapping[code] for code in codes if code in mapping}
    return torch.tensor([float(name in present) for name in SUBCLASSES])


def make_loss(targets, weight):
    def batch_loss(model, batch):
        primary, auxiliary = model.forward_with_aux(batch)
        loss = F.binary_cross_entropy_with_logits(primary, batch["labels"])
        if model.training and weight:
            labels = torch.stack([targets[ecg_id] for ecg_id in batch["ecg_id"]]).to(primary.device)
            loss = loss + weight * F.binary_cross_entropy_with_logits(auxiliary, labels)
        return loss
    return batch_loss


def setup(args, classes):
    if classes != CLASSES:
        raise ValueError("Superclass order differs")
    _, frame, coarse = read_metadata(args.data_dir)
    keep = frame.strat_fold.le(8).to_numpy()
    frame, coarse = frame.loc[keep], coarse[keep]
    statements = pd.read_csv(args.data_dir / "scp_statements.csv", index_col=0)
    diagnostic = statements[statements.diagnostic.eq(1)]
    if tuple(sorted(diagnostic.diagnostic_subclass.unique())) != SUBCLASSES:
        raise ValueError("Subclass ontology differs")
    for name, parent in zip(SUBCLASSES, PARENTS):
        if set(diagnostic.loc[diagnostic.diagnostic_subclass.eq(name), "diagnostic_class"]) != {CLASSES[parent]}:
            raise ValueError("Subclass parent differs")
    mapping = diagnostic.diagnostic_subclass.to_dict()
    targets = {int(ecg_id): subclass_target(ast.literal_eval(row.scp_codes), mapping) for ecg_id, row in frame.iterrows()}
    matrix = torch.stack(list(targets.values()))
    parents = torch.tensor(PARENTS)
    reconstructed = torch.stack([matrix[:, parents == k].bool().any(1) for k in range(5)], dim=1)
    if not torch.equal(reconstructed.float(), torch.from_numpy(coarse)):
        raise ValueError("Subclass targets do not reproduce the primary labels")
    weight = 0.0 if args.model == MODEL_NAMES[0] else .3
    extra = {"auxiliary": {"weight": weight, "subclasses": list(SUBCLASSES), "parents": list(PARENTS),
             "target_rule": "diagnostic code presence, including unspecified likelihood 0",
             "validation_selection": "primary five-superclass BCE only"}}
    return SubclassModel(args.model), make_loss(targets, weight), extra


if __name__ == "__main__":
    main(SubclassModel, MODEL_NAMES, family="hierarchy", setup=setup)
