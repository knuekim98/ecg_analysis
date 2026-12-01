from ecg.beat.consistency import ConsistencyModel
from experiments.active.encoder_depth.model import configure_precision,PRECISION

MODEL_NAMES=('beat-data100','beat-data50','beat-data25')
KEYS=('control','half','quarter')
FRACTIONS=dict(zip(MODEL_NAMES,(1.,.5,.25)))
WEIGHTS=dict.fromkeys(MODEL_NAMES,1.)
PROTOCOL='nested_patient_fixed_updates_internal8_v1'


class ScalingModel(ConsistencyModel):
    def __init__(self,name):
        if name not in MODEL_NAMES:raise ValueError(name)
        super().__init__('beat-two-view-js');self.name=name
