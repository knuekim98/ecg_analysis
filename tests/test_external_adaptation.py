import importlib.util
import unittest
import numpy as np
import torch
from experiments.active.external_adaptation.model import AdaptedProbe,frozen_hash,head_probabilities
from experiments.active.external_pretraining.probe import predict


@unittest.skipUnless(importlib.util.find_spec('einops'),'Optional external encoder dependency')
class AdaptationChecks(unittest.TestCase):
    def setUp(self):
        from experiments.active.external_pretraining.vendor.st_mem_vit import ST_MEM_ViT
        torch.set_num_threads(4);torch.manual_seed(42)
        self.encoder=ST_MEM_ViT(seq_len=20,patch_size=5,num_leads=12,width=32,depth=2,mlp_dim=64,heads=4,dim_head=8)
        rng=np.random.default_rng(9)
        self.head=dict(mean=rng.normal(size=32),scale=np.exp(rng.normal(size=32)),coef=rng.normal(size=(5,32))*.1,intercept=rng.normal(size=5))

    def test_initial_logits_preserve_probe_scaling_and_restoration(self):
        model=AdaptedProbe(self.encoder,self.head,False);features=torch.randn(7,32)
        p=model.logits(features).sigmoid().detach().numpy()
        np.testing.assert_allclose(p,predict(features.numpy(),self.head),atol=2e-7)
        state=model.adapted_state()
        np.testing.assert_allclose(p,head_probabilities(features.numpy(),state),atol=2e-7)
        with torch.no_grad():model.head.weight.add_(1)
        model.restore(state);np.testing.assert_array_equal(p,model.logits(features).sigmoid().detach().numpy())

    def test_only_last_block_norm_and_head_receive_updates(self):
        model=AdaptedProbe(self.encoder,self.head,True).train();before=frozen_hash(model.encoder)
        last_before=model.encoder.block1.attn.fn.to_qkv.weight.detach().clone()
        optimizer=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=.001)
        loss=model(torch.randn(3,12,20)).square().mean();loss.backward();optimizer.step()
        self.assertEqual(before,frozen_hash(model.encoder));self.assertFalse(model.encoder.training)
        self.assertFalse(torch.equal(last_before,model.encoder.block1.attn.fn.to_qkv.weight))
        self.assertTrue(model.encoder.norm.weight.requires_grad)
        self.assertTrue(all(p.grad is None for p in model.encoder.block0.parameters()))
        self.assertNotIn('encoder',model.adapted_state())


if __name__=='__main__':unittest.main()
