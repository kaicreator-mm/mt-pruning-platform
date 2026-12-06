import importlib.util, pathlib, unittest, copy
p=pathlib.Path(__file__).with_name('i36_broad_eval.py')
spec=importlib.util.spec_from_file_location('broad',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class Test(unittest.TestCase):
    def base(self):
        v=dict(held_full_fact_recovery=['pair1'],fact_protection=['fact1'],fact_regression_or_hold=[],role_regression_or_hold=[],advance_broad_eval=True)
        return {'ce':copy.deepcopy(v),'contrast':copy.deepcopy(v)}
    def test_both_and_one(self):
        b=self.base();self.assertEqual(m.choose(b),['ce','contrast'])
        b['ce'].update(held_full_fact_recovery=[],advance_broad_eval=False)
        self.assertEqual(m.choose(b),['contrast'])
    def test_none(self):
        b=self.base();b['ce'].update(held_full_fact_recovery=[],advance_broad_eval=False);b['contrast'].update(fact_regression_or_hold=['fact1'],advance_broad_eval=False)
        self.assertEqual(m.choose(b),[])
    def test_false_summary(self):
        b=self.base();b['ce']['role_regression_or_hold']=['role1']
        with self.assertRaises(AssertionError):m.choose(b)
    def test_empty_protection(self):
        b=self.base();b['ce'].update(fact_protection=[],advance_broad_eval=False)
        self.assertEqual(m.choose(b),['contrast'])
    def test_bilateral_quality(self):
        z={d:0 for d in m.DIRS};self.assertTrue(m.quality_gate(m.GATES,z,z))
        self.assertFalse(m.quality_gate({'zh-my':80,'my-zh':21.134},z,z))
        self.assertFalse(m.quality_gate({'zh-my':39.068,'my-zh':80},z,z))
        self.assertFalse(m.quality_gate(m.GATES,{'zh-my':0,'my-zh':1},z))
        with self.assertRaises(AssertionError):m.quality_gate({'zh-my':float('nan'),'my-zh':80},z,z)
if __name__=='__main__':unittest.main(verbosity=2)
