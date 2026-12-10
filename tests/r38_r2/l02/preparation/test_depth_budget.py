import unittest
from depth_budget import DepthBudget, require_prefix_complete


class Tests(unittest.TestCase):
    def test_matched_schedule(self):
        for window in (1,4):
            for n in (2,3,4):
                r=DepthBudget(window,n,4096,1,8,128,2).summary()
                extra=window*(n-1)
                self.assertEqual(r['logical_slots'],48+extra)
                self.assertEqual(r['routed_expert_visits_per_token'],8*(47+extra))
                self.assertEqual(r['extra_kv_payload_bytes'],extra*16*1024**2)
                self.assertEqual(r['total_kv_payload_bytes'],r['base_kv_payload_bytes']+r['extra_kv_payload_bytes'])
    def test_linear_payload(self):
        a=DepthBudget(4,3,1024,1,8,128,2).summary()
        b=DepthBudget(4,3,2048,2,8,128,2).summary()
        self.assertEqual(b['total_kv_payload_bytes'],4*a['total_kv_payload_bytes'])
    def test_prefix_policy(self):
        self.assertTrue(require_prefix_complete([3,3,3],3))
        for schedule in ([2,3],[3,2,3],[],[3.0]):
            with self.assertRaises(ValueError):require_prefix_complete(schedule,3)
    def test_layout_fail_closed(self):
        for args in ((0,2,1,1,8,128,2),(4,5,1,1,8,128,2),(48,2,1,1,8,128,2),(4,2,0,1,8,128,2)):
            with self.assertRaises(ValueError):DepthBudget(*args)

if __name__=='__main__':unittest.main()
