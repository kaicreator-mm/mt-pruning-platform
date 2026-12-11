import unittest
import torch
from test_cached_generation import Model,decode
from matched_loop import WindowAdapter
from four_arm_witness import four_arm_witness,ARMS
from el03_zero_update import storage

class Tests(unittest.TestCase):
    def setup(self):
        torch.manual_seed(101);m=Model(torch.float32);b=WindowAdapter()
        with torch.no_grad():b.b.fill_(.2)
        b.requires_grad_(False).eval()
        def original(t):
            x=m.emb[t]
            for block in m.blocks:x=block(x)
            return m.norm(x)
        return m,b,original
    def test_four_arm_independent_gradients_and_matching(self):
        m,b,original=self.setup();before=(storage(m),storage(b));checks=[]
        r=four_arm_witness(m,b,decode,[1,2,3],1,seed=7,atol=4e-4,rtol=4e-4,check_resource=lambda:checks.append(1),baseline_hidden=original)
        self.assertEqual(tuple(r['arms']),ARMS)
        self.assertEqual([v['logical_slots'] for v in r['arms'].values()],[48,49,49,49])
        self.assertEqual([v['active_parameters'] for v in r['arms'].values()],[0,0,8448,8448])
        p,l=(r['arms'][a] for a in ARMS[2:])
        self.assertEqual(p['initial_sidecar_sha256'],l['initial_sidecar_sha256'])
        for a in (p,l):
            self.assertGreater(a['gradient_norms']['adapters.3.router.B'],0)
            self.assertEqual(a['route_storage']['unique_physical_banks'],3)
            self.assertEqual(set(a['window_kv_slot_errors']),{'3:0','3:1'})
            self.assertEqual(a['original_bridge_max_abs'],0)
        self.assertEqual(before,(storage(m),storage(b)))
        self.assertEqual(r['optimizer_updates'],0);self.assertEqual(r['free_generation_requests'],0)
        self.assertGreater(len(checks),4)
    def test_missing_reference_fails_before_resource(self):
        m,b,_=self.setup()
        with self.assertRaisesRegex(ValueError,'mandatory reference'):
            four_arm_witness(m,b,decode,[1,2],1,seed=7,atol=4e-4,rtol=4e-4,check_resource=lambda:self.fail('resource'),baseline_hidden=None)
