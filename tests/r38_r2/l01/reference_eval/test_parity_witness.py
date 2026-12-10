import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/'scripts/r38_r2/l01/reference_eval'))
from parity_witness import compare
class TestWitness(unittest.TestCase):
    def greedy(self,ids,n,eos):
        return [5]*n,'LENGTH',sum(len(ids)+i for i in range(n))
    def test_boundary(self):
        x=compare([1,2],self.greedy,self.greedy,clock=lambda:0)
        self.assertEqual(x['status'],'PASS_BOUNDARY_WITNESS')
        self.assertEqual(x['full_decisions'],17)
    def test_early_eos(self):
        x=compare([1],lambda *_:([],'EOS',1),lambda *_:([],'EOS',1),clock=lambda:0)
        self.assertEqual(x['status'],'HOLD_NO_BOUNDARY')
    def test_mismatch(self):
        invocations=[]
        def bad(ids,n,eos):
            invocations.append(n)
            return [6]*n,'LENGTH',sum(len(ids)+i for i in range(n))
        x=compare([1],self.greedy,bad,clock=lambda:0)
        self.assertEqual(x['status'],'HOLD_PARITY_MISMATCH')
        self.assertEqual(invocations,[16])
    def test_stop_mismatch_before_tail(self):
        invocations=[]
        def bad(ids,n,eos):
            invocations.append(n)
            return [5]*n,'LENGTH',sum(len(ids)+i for i in range(n))
        x=compare([1],lambda *_:([5]*3,'EOS',10),bad,clock=lambda:0)
        self.assertEqual(x['status'],'HOLD_PARITY_MISMATCH')
        self.assertEqual(invocations,[16])
    def test_early_eos_with_matching_tokens(self):
        invocations=[]
        def split(ids,n,eos):
            invocations.append(n)
            return [5]*15,'EOS',sum(len(ids)+i for i in range(16))
        x=compare([1,2],lambda ids,n,eos:([5]*15,'EOS',sum(len(ids)+i for i in range(16))),split,clock=lambda:0)
        self.assertEqual(x['status'],'HOLD_NO_BOUNDARY')
        self.assertEqual(invocations,[16])
    def test_eos_exactly_decision_17(self):
        invocations=[]
        def split(ids,n,eos):
            invocations.append((ids,n))
            return self.greedy(ids,n,eos) if n==16 else ([],'EOS',len(ids))
        x=compare([1,2],lambda ids,n,eos:([5]*16,'EOS',sum(len(ids)+i for i in range(17))),split,clock=lambda:0)
        self.assertEqual(x['status'],'PASS_BOUNDARY_WITNESS')
        self.assertEqual(invocations,[([1,2],16),([1,2]+[5]*16,1)])
    def test_visit_mismatch_before_tail(self):
        invocations=[]
        def bad(ids,n,eos):
            invocations.append(n)
            tokens,stop,calls=self.greedy(ids,n,eos)
            return tokens,stop,calls+1
        x=compare([1,2],self.greedy,bad,clock=lambda:0)
        self.assertEqual(x['status'],'HOLD_PARITY_MISMATCH')
        self.assertEqual(invocations,[16])
