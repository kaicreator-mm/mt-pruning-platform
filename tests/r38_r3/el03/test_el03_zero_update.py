import unittest
import torch
from test_cached_generation import Model,decode
from loop_window import LoopWindow
from matched_loop import WindowAdapter
from el03_zero_update import zero_update_witness,storage
class Test(unittest.TestCase):
    def test_full_reference_zero_update(self):
        torch.manual_seed(101)
        m=Model(torch.float32); w=LoopWindow((3,3),'router'); b=WindowAdapter()
        with torch.no_grad(): b.b.fill_(.2)
        b.requires_grad_(False).eval()
        old=[storage(z) for z in (m,w,b)]; checks=[]
        got=zero_update_witness(m,w,b,decode,[1,2,3],1,atol=4e-4,rtol=4e-4,check_resource=lambda:checks.append(1))
        self.assertEqual(got['logical_slots'],49);self.assertEqual(got['observations'],4)
        self.assertEqual(got['optimizer_updates'],0);self.assertEqual(got['free_generation_requests'],0)
        self.assertGreater(got['gradient_norms']['adapters.3.router.B'],0)
        self.assertEqual(old,[storage(z) for z in (m,w,b)])
        self.assertTrue(all(p.grad is None for p in w.parameters()))
        self.assertEqual(len(checks),3)
    def test_unqualified_inputs(self):
        m=Model(torch.float32);w=LoopWindow((3,3),'router');b=WindowAdapter()
        for ids,start in (([1],0),([1,17],1),([1,2],2),([1,2],1)):
            with self.assertRaises(ValueError):
                zero_update_witness(m,w,b,decode,ids,start,atol=4e-4,rtol=4e-4,check_resource=lambda:self.fail('resource check'))
if __name__=='__main__':unittest.main()

