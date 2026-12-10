import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/'scripts/r38_r2/l01/reference_eval'))
from parity_driver import execute_cases
class TestDriver(unittest.TestCase):
    def cases(self):return [dict(arm='FUSION_OFF',group='fixture1',prompt=[1]*150),dict(arm='L15_18_LOOP',group='fixture2',prompt=[2]*54)]
    def test_complete_fixed_cap(self):
        seen=[]
        def invoke(slot,case,ids,cap):
            seen.append((slot,cap))
            return [4]*cap,'LENGTH',sum(len(ids)+i for i in range(cap))
        r=execute_cases(self.cases(),invoke)
        self.assertEqual(r['status'],'PASS_TWO_FIXED_BOUNDARY_WITNESSES')
        self.assertEqual(r['reserved_decisions'],68)
        self.assertEqual(seen,list(enumerate([17,16,1,17,16,1],1)))
    def test_stop_first_across_cases(self):
        seen=[]
        def invoke(slot,case,ids,cap):
            seen.append(slot)
            return [4 if slot==1 else 5]*cap,'LENGTH',sum(len(ids)+i for i in range(cap))
        r=execute_cases(self.cases(),invoke)
        self.assertEqual(r['status'],'HOLD_WITNESS')
        self.assertEqual(seen,[1,2])
    def test_refusal_no_retry(self):
        seen=[]
        def invoke(slot,*_):
            seen.append(slot);raise RuntimeError('lease refusal')
        with self.assertRaises(RuntimeError):execute_cases(self.cases(),invoke)
        self.assertEqual(seen,[1])
    def test_early_eos_stops_all(self):
        seen=[]
        def invoke(slot,case,ids,cap):
            seen.append(slot)
            return [],'EOS',len(ids)
        r=execute_cases(self.cases(),invoke)
        self.assertEqual(r['status'],'HOLD_WITNESS')
        self.assertEqual(seen,[1,2])
