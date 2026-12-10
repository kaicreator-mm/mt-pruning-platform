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
        x=compare([1],self.greedy,lambda ids,n,eos:([6]*n,'LENGTH',sum(len(ids)+i for i in range(n))),clock=lambda:0)
        self.assertEqual(x['status'],'HOLD_PARITY_MISMATCH')
