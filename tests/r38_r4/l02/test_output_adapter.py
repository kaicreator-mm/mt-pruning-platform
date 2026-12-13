import unittest
import torch
from output_adapter import OutputAdapter, matched_pair

class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.x = torch.randn(2, 7, 16)
        self.a, self.b = matched_pair(16, 4, 23)
    def test_zero_identity(self):
        self.assertTrue(torch.equal(self.a(self.x), self.x))
    def test_disabled_identity(self):
        with torch.no_grad(): self.a.up.weight.fill_(1)
        self.assertIs(self.a(self.x, enabled=False), self.x)
    def test_matched_capacity_and_start(self):
        self.assertEqual(sum(p.numel() for p in self.a.parameters()), 128)
        for a,b in zip(self.a.parameters(),self.b.parameters()):
            self.assertTrue(torch.equal(a,b)); self.assertNotEqual(a.data_ptr(),b.data_ptr())
    def test_rng_preserved(self):
        before = torch.random.get_rng_state().clone()
        matched_pair(16,4,99)
        self.assertTrue(torch.equal(before,torch.random.get_rng_state()))
    def test_gradient_and_update(self):
        opt=torch.optim.AdamW(self.a.parameters(),lr=.01,weight_decay=0)
        loss=self.a(self.x).square().mean(); loss.backward()
        self.assertGreater(float(self.a.up.weight.grad.norm()),0)
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in self.a.parameters()))
        opt.step(); self.assertFalse(torch.equal(self.a(self.x),self.x))
        self.assertTrue(torch.equal(self.b(self.x),self.x))
    def test_prefix_local(self):
        with torch.no_grad(): self.a.up.weight.normal_()
        altered=self.x.clone();altered[:,4:]+=10
        self.assertTrue(torch.equal(self.a(self.x)[:,:4],self.a(altered)[:,:4]))
    def test_half_output_dtype(self):
        x=self.x.half(); self.assertEqual(self.a(x).dtype,x.dtype)
        self.assertTrue(torch.equal(self.a(x),x))
    def test_bad_rank(self):
        for r in (0,17): self.assertRaises(ValueError,OutputAdapter,16,r)
    def test_checkpoint(self):
        with torch.no_grad(): self.a.up.weight.normal_()
        self.b.load_state_dict(self.a.state_dict()); self.assertTrue(torch.equal(self.a(self.x),self.b(self.x)))
if __name__=='__main__':unittest.main()
