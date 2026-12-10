import sys,unittest
from unittest.mock import patch
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/'scripts/r38_r2/l01/reference_eval'))
import parity_driver_v2 as d
import test_parity_driver as prior
class TestV2(unittest.TestCase):
    def test_fixed_caps_and_first_failure(self):
        cases=prior.TestDriver().cases();seen=[]
        def invoke(slot,case,ids,cap):
            seen.append(slot);return [4]*cap,'LENGTH',sum(len(ids)+i for i in range(cap))
        x=d.execute_cases(cases,invoke)
        self.assertEqual((x['invocations'],x['reserved_decisions']),(6,68))
        self.assertEqual((1+x['invocations'],17+x['reserved_decisions']),(7,85))
        seen.clear()
        def fail(slot,*_):seen.append(slot);raise RuntimeError('refusal')
        with self.assertRaises(RuntimeError):d.execute_cases(cases,fail)
        self.assertEqual(seen,[1])
    def test_cpu_boundary_rejects_model_import(self):
        with patch.object(sys,'executable',str(d.SYSTEM_PYTHON)):
            d.cpu_boundary()
            with patch.dict(sys.modules,{'torch':object()}):
                with self.assertRaises(ValueError):d.cpu_boundary()
        with patch.object(sys,'executable',str(d.PYTHON)):
            with self.assertRaises(ValueError):d.cpu_boundary()
    def test_child_result_validates_scope(self):
        inputs=[dict(arm=a,group=g,direction=di,prompt=[1]*n,checkpoint_sha256='a'*64,fit_token_sha256='b'*64) for (a,g,di),n in zip(d.CASES,(150,54))]
        # Synthetic prefixes cannot impersonate the sealed actual fit identities.
        with self.assertRaises(ValueError):d.checked_preflight(dict(runtime_sha256=d.RUNTIME_PIN,inputs=inputs))
        with self.assertRaises(ValueError):d.checked_preflight(dict(runtime_sha256='wrong',inputs=inputs))
        inputs[0]['group']='other'
        with self.assertRaises(ValueError):d.checked_preflight(dict(runtime_sha256=d.RUNTIME_PIN,inputs=inputs))

    def test_guard_does_not_ignore_busy(self):
        idle='{"lease":null,"locks_all_free":1,"gpu_used_mib":0,"gpu_compute_apps":0,"mt_procs":0}'
        with patch.object(sys,'executable',str(d.SYSTEM_PYTHON)),patch.object(d,'file_hash',return_value=d.LEASE_PIN),patch.object(d.subprocess,'check_output',return_value=idle):
            self.assertEqual(d.guard_idle()['mt_procs'],0)
        for busy in (idle.replace('"mt_procs":0','"mt_procs":1'),idle.replace('"gpu_used_mib":0','"gpu_used_mib":1'),idle.replace('"locks_all_free":1','"locks_all_free":0')):
            with patch.object(sys,'executable',str(d.SYSTEM_PYTHON)),patch.object(d,'file_hash',return_value=d.LEASE_PIN),patch.object(d.subprocess,'check_output',return_value=busy):
                with self.assertRaises(ValueError):d.guard_idle()
