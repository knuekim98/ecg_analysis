"""Present-code likelihood is a descriptive annotation proxy, not a new target."""
import numpy as np
from ecg.beat.cache import CLASSES


def confidence_values(codes,mapping):
    result=[]
    for group in CLASSES:
        values=[float(value) for code,value in codes.items() if mapping.get(code)==group]
        if any(not 0<=v<=100 for v in values):raise ValueError('Unexpected diagnostic likelihood')
        result.append(max(values) if values else np.nan)
    return result
