import unittest
import numpy as np
import pandas as pd
from experiments.reference.annotation_audit.analyze import confidence_values,exact_duplicates


class AnnotationChecks(unittest.TestCase):
    def test_unknown_is_present_not_negative_and_class_maximum(self):
        values=confidence_values({'a':0,'b':50,'c':80},{'a':'CD','b':'HYP','c':'HYP'})
        self.assertEqual(values[:2],[0,80]);self.assertTrue(np.isnan(values[2:]).all())
        with self.assertRaises(ValueError):confidence_values({'a':101},{'a':'CD'})

    def test_duplicate_cross_patient_and_split_and_restricted_access(self):
        metadata=pd.DataFrame(index=[10,20,30])
        frame=pd.DataFrame(dict(patient_id=[1,1,2],strat_fold=[1,1,8]),index=metadata.index)
        raw=np.ones((3,12,1000),dtype=np.float32)
        result=exact_duplicates(raw,metadata,frame)
        self.assertEqual(len(result),2);self.assertEqual(result.cross_train_val.tolist(),[False,True])
        self.assertEqual(result.same_patient.tolist(),[True,False])
        frame.loc[30,'strat_fold']=9
        with self.assertRaises(ValueError):exact_duplicates(raw,metadata,frame)


if __name__=='__main__':unittest.main()
