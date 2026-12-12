import unittest,json,subprocess
from unittest.mock import patch
from types import SimpleNamespace
import admission_wait as w
from test_recovery_policy import snap,Clock
l=SimpleNamespace(LEASE='/fixture/lease',legacy_lease_json=json.loads)
class Tests(unittest.TestCase):
    def test_adapter_normal(self):
        a=snap();a.pop('gpu_free_mib')
        with patch.object(w.subprocess,'check_output',side_effect=[json.dumps(a),'0, 16145, 16384','']):
            s=w.snapshot(l)
        self.assertEqual(w.resource_blockers(s),[])
    def test_competing_process(self):
        a=snap();a.pop('gpu_free_mib')
        with patch.object(w.subprocess,'check_output',side_effect=[json.dumps(a),'329, 15816, 16384','123']):
            s=w.snapshot(l)
        self.assertEqual(w.resource_blockers(s),['gpu_used_mib','gpu_compute_apps'])
    def test_wait_same_invocation(self):
        c=Clock();e=[];it=iter([snap(gpu_compute_apps=1),snap()])
        s=w.wait_gate(l,30,e.append,clock=c.now,sleep=c.sleep,probe=lambda:next(it))
        self.assertEqual(s['gpu_used_mib'],0)
        self.assertEqual(c.t,10)
        self.assertEqual(e[0]['blockers'],['gpu_compute_apps'])
    def test_total_deadline(self):
        c=Clock();e=[]
        with self.assertRaises(TimeoutError):
            w.wait_gate(l,25,e.append,clock=c.now,sleep=c.sleep,probe=lambda:snap(locks_all_free=0))
        self.assertEqual(c.t,25)
        self.assertEqual(e[-1]['event'],'DEFERRED_RESOURCE')
    def test_read_timeout(self):
        with patch.object(w.subprocess,'check_output',side_effect=subprocess.TimeoutExpired('status',20)):
            with self.assertRaises(w.TransientReadError):w.snapshot(l)
    def test_malformed(self):
        a=snap();a.pop('gpu_free_mib')
        with patch.object(w.subprocess,'check_output',side_effect=[json.dumps(a),'N/A, 16145, 16384','']):
            with self.assertRaises(ValueError):w.snapshot(l)
