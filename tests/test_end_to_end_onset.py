"""Behavioral tests of calibration independence, causality and joint learning."""
import unittest

import torch

from seizureprop.models.end_to_end_onset import EndToEndOnset


class EndToEndTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(5)

    def test_channel_permutation_and_prefix_causality(self):
        model=EndToEndOnset(32,2,True,0.).eval()
        x=torch.randn(6,5,256)*50;baseline=torch.randn(6,3,256)*50
        with torch.no_grad():
            model.identity_gate.fill_(.5)
            expected=model(x,baseline)
            order=torch.tensor([3,0,5,1,2,4])
            torch.testing.assert_close(model(x[order],baseline[order]),expected[order],atol=2e-6,rtol=2e-5)
            torch.testing.assert_close(model(x[:,:3],baseline),expected[:,:3],atol=2e-6,rtol=2e-5)
            y=model(x,None)
            baseline.mul_(1000)
            torch.testing.assert_close(model(x,None),y,atol=0,rtol=0)
            self.assertFalse(torch.allclose(model(x,baseline),expected))

    def test_joint_ssl_backbone_gradients(self):
        for spectral in (False,True):
            model=EndToEndOnset(32,2,spectral,0.).train()
            x=torch.randn(8,3,256)*50;other=torch.randn_like(x);donor=torch.randn_like(x)
            swap=torch.tensor([True,False,False,False,True,False,False,False])
            loss,_=model.ssl_loss(x,other,donor,1.,swap);loss.backward()
            for name,parameter in model.named_parameters():
                if name.startswith(('identity','onset')):continue
                self.assertIsNotNone(parameter.grad,name)
                self.assertTrue(torch.isfinite(parameter.grad).all(),name)
            self.assertGreater(float(model.tokenizer.cnn[0].weight.grad.abs().sum()),0.)
            self.assertGreater(float(model.blocks[0].time.self_attn.in_proj_weight.grad.abs().sum()),0.)
            self.assertGreater(float(model.blocks[0].channel.self_attn.in_proj_weight.grad.abs().sum()),0.)


if __name__=='__main__':unittest.main()
