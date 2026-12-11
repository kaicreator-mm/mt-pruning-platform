import unittest
import torch
from memory import *

class Tests(unittest.TestCase):
    def test_causal_prefix_and_incremental(self):
        t=[10,20,30,EOS,40,50,60];s=[0,0,0,0,0,1,1]
        full,h=addresses(t,s)
        self.assertEqual(addresses(t[:3],s[:3])[0],full[:3])
        a,p=addresses(t[:2],s[:2]);b,q=addresses(t[2:5],s[2:5],p);c,r=addresses(t[5:],s[5:],q)
        self.assertEqual(a+b+c,full);self.assertEqual(r,h)
        self.assertEqual(full[4],addresses([40],[0])[0][0])
        self.assertEqual(full[5],addresses([50],[1])[0][0])
    def test_address_partitions_and_boundary(self):
        a,_=addresses([0,VOCAB-1,EOS,11],[0,0,0,0])
        for row in a:
            self.assertTrue(all(o<=v<o+n for v,o,n in zip(row,OFFSETS,SIZES)))
        self.assertEqual(a,addresses([0,VOCAB-1,EOS,11],[0,0,0,0])[0])
        self.assertNotEqual(a,addresses([0,VOCAB-1,EOS,11],[0,0,0,0],seed=8)[0])
        for bad in (-1,VOCAB,True):
            with self.assertRaises(ValueError):addresses([bad],[0])
        with self.assertRaises(ValueError):addresses([1],[0],History((EOS,),0))
    def test_zero_identity_effective_table_gradient(self):
        m=Memory();h=torch.randn(1,3,HIDDEN)
        ix=torch.tensor([addresses([1,2,3],[0,0,0])[0]])
        y=m(h,ix);self.assertTrue(torch.equal(y,h))
        y.square().mean().backward()
        self.assertTrue(torch.isfinite(m.table.grad).all())
        self.assertGreater(m.table.grad.norm().item(),0)
        self.assertEqual(torch.count_nonzero(m.key.grad).item(),0)
        self.assertEqual(torch.count_nonzero(m.value.grad).item(),0)
        self.assertEqual(torch.count_nonzero(m.query_scale.grad).item(),0)
        self.assertEqual(torch.count_nonzero(m.table).item(),0)
    def test_context_gate_gradient_nonzero_fixture(self):
        m=Memory()
        ix=torch.tensor([addresses([1,2,3],[0,0,0])[0]])
        # Artificial nonzero table values, not learned state or optimizer update.
        with torch.no_grad():m.table[ix.unique()]=.03
        h=torch.randn(1,3,HIDDEN);y=m(h,ix)
        self.assertFalse(torch.equal(y,h))
        y.square().mean().backward()
        for p in (m.key,m.value,m.query_scale,m.table):
            self.assertTrue(torch.isfinite(p.grad).all());self.assertGreater(p.grad.norm().item(),0)
        self.assertTrue(torch.equal(m(h,ix,mode='off'),h))
        self.assertFalse(torch.equal(m(h,ix,mode='shuffled'),y))
    def test_full_vs_incremental_output(self):
        m=Memory();t=[1,2,EOS,3,4];s=[0,0,0,0,1];a,_=addresses(t,s)
        with torch.no_grad():m.table[torch.tensor(a).unique()]=.02
        h=torch.randn(1,5,HIDDEN);full=m(h,torch.tensor([a]))
        p=History();out=[]
        for j in range(5):
            ix,p=addresses(t[j:j+1],s[j:j+1],p);out.append(m(h[:,j:j+1],torch.tensor([ix])))
        torch.testing.assert_close(full,torch.cat(out,1),atol=2e-6,rtol=2e-6)
    def test_parameter_and_byte_accounting(self):
        m=Memory();a=accounting();p=sum(x.numel() for x in m.parameters())
        self.assertEqual(p,3147776);self.assertEqual(a['parameters'],p)
        self.assertEqual(sum(x.numel()*x.element_size() for x in m.parameters()),a['fp32_weights'])
        self.assertEqual(a['mixed_training_state_conservative'],p*18)
        self.assertEqual(a['minimum_deploy_reclaim_fp16'],6295552)
    def test_reject_cross_partition_and_mode(self):
        m=Memory();h=torch.zeros(1,1,HIDDEN);ix=torch.tensor([[[0,0,16384,49152]]])
        with self.assertRaisesRegex(ValueError,'partition'):m(h,ix)
        with self.assertRaisesRegex(ValueError,'mode'):m(h,ix,mode='unknown')
    def test_head_mixing_breaks_old_offset_relation(self):
        for seed in (20261211,8):
            for j,k,n in ((0,1,8192),(2,3,32768)):
                rows=[addresses([10,10,t],[0,0,0],seed=seed)[0][-1] for t in range(64)]
                delta={(r[k]-OFFSETS[k]-r[j]+OFFSETS[j])%n for r in rows}
                self.assertGreater(len(delta),2)
    def test_review_collision_witnesses_and_address_identity(self):
        self.assertEqual(ADDRESS_ID,"ng02-blake2b64-keyed-le-v2")
        for a,b,j in (([10,0],[10,8192],0),([10,10,0],[10,10,32768],2)):
            ra=addresses(a,[0]*len(a))[0][-1]
            rb=addresses(b,[0]*len(b))[0][-1]
            self.assertNotEqual(ra[j:j+2],rb[j:j+2])
