import importlib.util
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from experiments.active.external_pretraining.data import preprocess
from experiments.active.external_pretraining.probe import fit,predict


class FrozenProbeChecks(unittest.TestCase):
    def test_preprocessing_crop_finite_global_scale(self):
        t=np.arange(2500)/250
        raw=np.stack([(c+1)*np.sin(2*np.pi*3*t) for c in range(12)])
        transformed=preprocess(raw)
        self.assertEqual(transformed.shape,(12,2250));self.assertEqual(transformed.dtype,np.float32)
        self.assertAlmostEqual(float(transformed.std()),1.,places=5)
        self.assertAlmostEqual(float(transformed[-1].std()/transformed[0].std()),12.,places=4)
        np.testing.assert_array_equal(preprocess(np.zeros((12,2500))),np.zeros((12,2250)))
        with self.assertRaises(ValueError):preprocess(np.ones((12,1000)))
        bad=raw.copy();bad[0,0]=np.nan
        with self.assertRaises(ValueError):preprocess(bad)

    def test_fit_excludes_validation_features_and_labels(self):
        rng=np.random.default_rng(7);x=rng.normal(size=(60,6));y=rng.integers(0,2,size=(60,5))
        train=np.arange(60)<45;a=fit(x,y,train)
        changed=x.copy();changed[~train]=1e8;labels=y.copy();labels[~train]=1-labels[~train]
        b=fit(changed,labels,train)
        for key in a:np.testing.assert_array_equal(a[key],b[key])
        np.testing.assert_allclose(a['mean'],x[train].mean(0))
        p=predict(x,a);self.assertEqual(p.shape,y.shape);self.assertTrue(((p>0)&(p<1)).all())

    @unittest.skipUnless(importlib.util.find_spec('einops'),'Optional external encoder dependency')
    def test_vendor_forward_and_cohort_boundary(self):
        from experiments.active.external_pretraining.vendor.st_mem_vit import ST_MEM_ViT
        from experiments.active.external_pretraining.run import cohort
        torch.set_num_threads(4)
        model=ST_MEM_ViT(seq_len=20,patch_size=5,num_leads=12,width=32,depth=2,mlp_dim=64,heads=4,dim_head=8)
        model.requires_grad_(False).eval()
        with torch.inference_mode():features=model(torch.randn(2,12,20))
        self.assertEqual(features.shape,(2,32));self.assertTrue(torch.isfinite(features).all())
        frame=pd.DataFrame(dict(patient_id=[10,11,12],strat_fold=[1,8,9]),index=[101,102,103]);labels=np.ones((3,5))
        with patch('experiments.active.external_pretraining.run.read_metadata',return_value=(frame,frame,labels)):
            selected,_,train,val=cohort('unused',dict(ecg_ids=[101,102]))
            self.assertEqual(selected.index.tolist(),[101,102]);self.assertEqual(train.tolist(),[True,False]);self.assertEqual(val.tolist(),[False,True])
            with self.assertRaises(ValueError):cohort('unused',dict(ecg_ids=[101,102,103]))
            frame.loc[102,'patient_id']=10
            with self.assertRaises(ValueError):cohort('unused',dict(ecg_ids=[101,102]))


if __name__=='__main__':unittest.main()
