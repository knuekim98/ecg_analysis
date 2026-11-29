"""Keep five primary outputs; supervise each parent's pooled features with subclasses."""
import torch
from torch import nn

from approach_a.models import ApproachAModel

MODEL_NAMES = ("beat-subclass-control-jitter", "beat-subclass-aux-jitter")
SUBCLASSES = ("AMI", "CLBBB", "CRBBB", "ILBBB", "IMI", "IRBBB", "ISCA", "ISCI", "ISC_", "IVCD",
              "LAFB/LPFB", "LAO/LAE", "LMI", "LVH", "NORM", "NST_", "PMI", "RAO/RAE", "RVH",
              "SEHYP", "STTC", "WPW", "_AVB")
# Parent order is CD, HYP, MI, NORM, STTC, exactly as in the existing task.
PARENTS = (2, 0, 0, 0, 2, 0, 4, 4, 4, 0, 0, 1, 2, 1, 3, 4, 2, 1, 1, 1, 4, 0, 0)


class SubclassModel(ApproachAModel):
    def __init__(self, name, num_classes=5):
        if name not in MODEL_NAMES or num_classes != 5:
            raise ValueError("Use the five-superclass task and a known subclass experiment")
        super().__init__("beat-class-attention-jitter", num_classes)
        self.register_buffer("parents", torch.tensor(PARENTS))
        self.auxiliary = nn.Linear(128, len(SUBCLASSES))

    def forward_with_aux(self, batch):
        pooled = self.attention_features(batch)
        primary = (pooled * self.head.weight[None]).sum(-1) + self.head.bias
        auxiliary = (pooled[:, self.parents] * self.auxiliary.weight[None]).sum(-1) + self.auxiliary.bias
        return primary, auxiliary

    def forward(self, batch):
        return super().forward(batch)
