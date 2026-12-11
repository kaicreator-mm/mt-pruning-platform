import unittest
import torch
from test_cached_generation import Model,decode
from loop_window import LoopWindow
from matched_loop import WindowAdapter
from route_storage_witness import witness_router_window,validate_route
from el03_zero_update import zero_update_witness,storage

class Tests(unittest.TestCase):
    def setup(self):
        torch.manual_seed(101);m=Model(torch.float32);w=LoopWindow((3,3),'router');b=WindowAdapter()
        with torch.no_grad():b.b.fill_(.2)
        b.requires_grad_(False).eval()
        return m,w,b
    def test_actual_route_storage_and_cache_witness(self):
        m,w,b=self.setup();before=storage(m)
        def original(t):
            x=m.emb[t]
            for block in m.blocks:x=block(x)
            return m.norm(x)
        r=zero_update_witness(m,w,b,decode,[1,2,3],1,atol=4e-4,rtol=4e-4,check_resource=lambda:None,baseline_hidden=original)
        self.assertEqual(r['route_storage']['unique_physical_banks'],3)
        self.assertEqual(r['route_storage']['shared_ffn_calls'],2)
        self.assertEqual(set(r['route_storage']['visits']),{'3:0','3:1'})
        self.assertTrue(all(a['routed_assignments']==24 for a in r['route_storage']['visits'].values()))
        self.assertEqual(set(r['window_kv_slot_errors']),{'3:0','3:1'})
        self.assertEqual(before,storage(m))
        self.assertFalse(m.blocks[3].n2._forward_hooks)
        for k in ('gate','up','down','shared'):self.assertFalse(getattr(m.blocks[3].mlp,k)._forward_pre_hooks)
    def test_reject_tampered_weight_and_route(self):
        m,w,b=self.setup();x=m.emb[[1,2]];a=w.adapters['3'].router;moe=m.blocks[3].mlp
        ids,weights=a(x,moe.router,moe.bias,visit=1)
        with self.assertRaisesRegex(ValueError,'weight mismatch'):validate_route(x,moe,a,1,ids,weights+.1)
        with self.assertRaisesRegex(ValueError,'ID mismatch'):validate_route(x,moe,a,1,(ids+1)%64,weights)
    def test_reject_aliased_bank_and_cleanup(self):
        m,w,b=self.setup();m.blocks[3].mlp.up.packed=m.blocks[3].mlp.gate.packed
        with self.assertRaisesRegex(ValueError,'aliased expert banks'):witness_router_window(w,m,m.emb[[1,2]].unsqueeze(0),b)
        self.assertFalse(m.blocks[3].n2._forward_hooks)
