import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from experiments.active.anti_alias.precision import load_reference,KEYS


class PrecisionReferenceChecks(unittest.TestCase):
    def test_integrity_and_cohort_are_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);ids=np.arange(8);labels=np.zeros((8,5))
            arrays=dict(ids=ids,labels=labels)
            arrays.update({key+'_'+tag:np.full((8,5),.3) for key in KEYS for tag in ('tf32','ieee')})
            np.savez(root/'gpu_predictions.npz',**arrays)
            report=dict(protocol='alias_precision_bridge_v1',fold=8,records=8,checks={},
                predictions_sha256=hashlib.sha256((root/'gpu_predictions.npz').read_bytes()).hexdigest())
            (root/'precision.json').write_text(json.dumps(report))
            actual,_=load_reference(root,ids,labels);np.testing.assert_array_equal(actual['control_tf32'],arrays['control_tf32'])
            with self.assertRaises(ValueError):load_reference(root,ids[::-1],labels)
            with self.assertRaises(ValueError):load_reference(root,ids,np.ones_like(labels))
            with (root/'gpu_predictions.npz').open('ab') as handle:handle.write(b'changed')
            with self.assertRaises(ValueError):load_reference(root,ids,labels)

    def test_probability_shape_and_nan_rejected_with_valid_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);ids=np.arange(8);labels=np.zeros((8,5))
            for wrong in (np.zeros((1,5)),np.full((8,5),np.nan),np.full((8,5),1.1)):
                arrays=dict(ids=ids,labels=labels)
                arrays.update({key+'_'+tag:np.full((8,5),.3) for key in KEYS for tag in ('tf32','ieee')})
                arrays['blur_ieee']=wrong;np.savez(root/'gpu_predictions.npz',**arrays)
                report=dict(protocol='alias_precision_bridge_v1',fold=8,records=8,checks={},
                    predictions_sha256=hashlib.sha256((root/'gpu_predictions.npz').read_bytes()).hexdigest())
                (root/'precision.json').write_text(json.dumps(report))
                with self.assertRaises(ValueError):load_reference(root,ids,labels)


if __name__=='__main__':unittest.main()
