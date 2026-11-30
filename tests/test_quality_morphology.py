"""Physical units, missingness, confounding and repeated-patient inference."""
import unittest
import numpy as np
from experiments.reference.quality_morphology.features import waveform_features,assign_bins
from experiments.reference.quality_morphology.analyze import clustered_association
from experiments.reference.quality_morphology.ablate import removal_masks,paired_bce_interval
import torch


class QualityMorphologyChecks(unittest.TestCase):
    def test_voltage_scaling_and_offset_do_not_change_relative_morphology_or_rr(self):
        qrs=np.arange(250,4500,500);time=np.arange(1000)
        trace=sum(np.exp(-((time-c/5)/3)**2) for c in qrs)
        signal=np.arange(1,13)[:,None]*trace[None,:]/10
        a=waveform_features(signal,qrs);b=waveform_features(3*signal+2,qrs)
        self.assertAlmostEqual(b['chest_qrs_ptp_mv'],3*a['chest_qrs_ptp_mv'],places=5)
        for name in ['baseline_power_ratio','beat_residual_ratio','median_rr_ms','rr_cv']:
            self.assertAlmostEqual(a[name],b[name],places=6)
        self.assertEqual(a['median_rr_ms'],1000)
        self.assertEqual(a['rr_cv'],0)
        self.assertLess(a['beat_residual_ratio'],1e-12)

    def test_frequency_band_and_empty_records(self):
        signal=np.tile(np.sin(2*np.pi*.2*np.arange(1000)/100),(12,1))
        a=waveform_features(signal,[])
        self.assertAlmostEqual(a['baseline_power_ratio'],1.)
        for name in ['beat_residual_ratio','chest_qrs_ptp_mv','median_rr_ms','rr_cv']:self.assertTrue(np.isnan(a[name]))
        self.assertTrue(np.isnan(waveform_features(np.zeros((12,1000)),[])['baseline_power_ratio']))

    def test_bins_keep_unknown_and_use_fixed_boundaries(self):
        np.testing.assert_array_equal(assign_bins([99,100,119,120,np.nan],[100,120]),['low','middle','middle','high','unknown'])

    def test_case_mix_adjustment_removes_spurious_feature_difference(self):
        rng=np.random.default_rng(42);pattern=np.repeat([0,1],500)
        x=(rng.random(1000)<(.1+.8*pattern)).astype(float)
        loss=2*pattern+.3*x+rng.normal(0,.05,1000)
        patients=np.arange(1000)
        raw=clustered_association(x,loss,np.ones((1000,1)),patients,binary=True)
        adjusted=clustered_association(x,loss,np.column_stack([np.ones(1000),pattern]),patients,binary=True)
        self.assertGreater(raw['effect'],1.5)
        self.assertAlmostEqual(adjusted['effect'],.3,delta=.015)
        self.assertLess(adjusted['ci95_low'],.3);self.assertGreater(adjusted['ci95_high'],.3)

    def test_duplicate_ecgs_of_same_patient_do_not_double_precision(self):
        rng=np.random.default_rng(3);x=rng.normal(size=200);loss=.2*x+rng.normal(size=200)
        a=clustered_association(x,loss,np.ones((200,1)),np.arange(200))
        b=clustered_association(np.repeat(x,2),np.repeat(loss,2),np.ones((400,1)),np.repeat(np.arange(200),2))
        self.assertAlmostEqual(a['effect'],b['effect'],places=10)
        self.assertAlmostEqual((a['ci95_high']-a['ci95_low'])/(b['ci95_high']-b['ci95_low']),1.,delta=.01)

    def test_removal_preserves_padding_counts_and_batch_order_independence(self):
        beats=torch.randn(3,8,12,80,generator=torch.Generator().manual_seed(9))
        valid=torch.arange(8)[None,:]<torch.tensor([8,5,2])[:,None]
        a,b,_=removal_masks(beats,valid,[101,102,103])
        self.assertEqual(a.sum(1).tolist(),[6,4,2])
        self.assertTrue(torch.equal(a.sum(1),b.sum(1)))
        self.assertFalse((a&~valid).any());self.assertFalse((b&~valid).any())
        aa,bb,_=removal_masks(beats.flip(0),valid.flip(0),[103,102,101])
        self.assertTrue(torch.equal(a,aa.flip(0)));self.assertTrue(torch.equal(b,bb.flip(0)))
        self.assertEqual(valid.sum(1).tolist(),[8,5,2])

    def test_degenerate_beats_remain_unchanged(self):
        beats=torch.zeros(1,8,12,80);valid=torch.ones(1,8,dtype=torch.bool)
        a,b,median=removal_masks(beats,valid,[1])
        self.assertTrue(torch.equal(a,valid));self.assertTrue(torch.equal(b,valid))
        self.assertTrue(np.isnan(median[0]))

    def test_patient_bootstrap_keeps_repeated_records_together(self):
        a=paired_bce_interval(np.array([.1,.2,.6]),[1,2,3])
        b=paired_bce_interval(np.repeat([.1,.2,.6],2),[1,1,2,2,3,3])
        for key in a:self.assertAlmostEqual(a[key],b[key])


if __name__=='__main__':unittest.main()
