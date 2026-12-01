import unittest
import numpy as np
from sklearn.metrics import roc_auc_score
from ecg.beat.analysis import robustness_bootstrap, OFFSETS
from experiments.active.crop_average.analyze import crop_average, CENTERS


class CropAverageChecks(unittest.TestCase):
    def test_average_uses_shifted_triplets_not_all_five(self):
        p={o:np.full((7,5),(o/100)**2+.1) for o in OFFSETS}
        q=crop_average(p)
        self.assertEqual(set(q),set(CENTERS))
        for center in CENTERS:
            np.testing.assert_allclose(q[center],np.full((7,5),np.mean([((center+d)/100)**2+.1 for d in CENTERS])))
        self.assertLess(q[0][0,0],np.mean(list(p.values()),axis=0)[0,0])

    def test_missing_nan_outside_probability_and_shape_rejected(self):
        p={o:np.full((7,5),.5) for o in OFFSETS}
        for bad in ({k:v for k,v in p.items() if k!=40},dict(p,**{})):
            if len(bad)==5:bad[0]=np.full((7,5),np.nan)
            with self.assertRaises(ValueError):crop_average(bad)
        for bad_value in (np.full((7,5),1.1),np.full((6,5),.5)):
            with self.assertRaises(ValueError):crop_average({**p,0:bad_value})

    def test_three_center_robustness_does_not_require_five(self):
        rng=np.random.default_rng(3)
        y=np.tile([[0,1,0,1,0],[1,0,1,0,1]],(20,1))
        a={o:rng.uniform(0,1,y.shape) for o in CENTERS}
        b={o:.8*a[o]+.2*y for o in CENTERS}
        result=robustness_bootstrap(y,{'control':a,'multi':b},np.repeat(np.arange(20),2),repetitions=5,offsets=CENTERS).set_index('metric')
        auca=[roc_auc_score(y,a[o],average='macro') for o in CENTERS]
        aucb=[roc_auc_score(y,b[o],average='macro') for o in CENTERS]
        self.assertAlmostEqual(result.loc['worst_offset_auroc','delta'],min(aucb)-min(auca))
        self.assertAlmostEqual(result.loc['matched_zero_to_worst_drop','delta'],aucb[1]-min(aucb)-auca[1]+min(auca))
        for offsets in ((0,),(-20,20),(0,0,20)):
            with self.assertRaises(ValueError):robustness_bootstrap(y,{},[],offsets=offsets)


if __name__=='__main__':unittest.main()
