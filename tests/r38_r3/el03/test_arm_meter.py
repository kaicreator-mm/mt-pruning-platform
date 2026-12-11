import time,unittest
from arm_meter import ArmMeter,EXPECTED
from packed_entry import ResourceGuard
from test_packed_entry import FakeCuda
class Cuda(FakeCuda):
    def reset_peak_memory_stats(self):self.r=11500;self.a=10500
class Tests(unittest.TestCase):
    def test_exact_counts_and_peak_epochs(self):
        c=Cuda()
        g=ResourceGuard(c,lambda:True,reserved_limit_mib=15000,deadline_monotonic=time.monotonic()+30)
        for arm in EXPECTED:
            m=ArmMeter(arm,g)
            c.r=12500 if arm=='SINGLE' else 11900
            for name,n in EXPECTED[arm].items():
                for _ in range(n):m.call(name,lambda:None)
            r=m.finish()
            self.assertEqual(r['operations'],EXPECTED[arm])
            self.assertEqual(r['resource']['peak_reserved_mib'],c.r)
        self.assertEqual(g.overall()['peak_reserved_mib'],12500)
    def test_fail_before_extra_operation(self):
        m=ArmMeter('SINGLE',lambda:None)
        m.call('reference',lambda:None)
        with self.assertRaisesRegex(ValueError,'operation budget'):m.call('reference',lambda:self.fail('extra work'))
        with self.assertRaisesRegex(ValueError,'operation coverage'):m.finish()
