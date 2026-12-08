import pathlib,sys,unittest
ROOT=pathlib.Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'scripts/r38_r2/t01'))
from run_predicate_witness import classify
from parse_predicate_trace import decode
from test_dispatch_trace import fixture,F,O
SUB='PRED subgraph=1 names=ffn_gate-47,ffn_up-47,ffn_swiglu-47 ops=MUL_MAT,MUL_MAT,GLU'
class Predicate(unittest.TestCase):
 def test_observed_capture_replay(self):
  a=decode(fixture([SUB,'PRED shape=1','PRED range=1','PRED mmvf=1']+F,'replay'))
  self.assertEqual(classify(a,'FUSED_MMVF3'),'ELIGIBLE')
  a=decode(fixture([SUB,'PRED shape=1','PRED overlap dst=ffn_swiglu-47 src=ffn_norm-47 consumer=ffn_gate-47 src_slot=1','PRED range=0']+O,'replay'))
  self.assertEqual(classify(a,'ORDINARY'),'MEMORY_RANGE')
 def test_reject_stage_and_no_overclaim(self):
  a=decode(fixture([SUB.replace('subgraph=1','subgraph=0')]+O,'direct'));self.assertEqual(classify(a,'ORDINARY'),'SUBGRAPH')
  a=decode(fixture(['PRED subgraph=0 names=ffn_gate-47,other,ffn_up-47 ops=MUL_MAT,ADD,MUL_MAT']+O,'direct'));self.assertEqual(classify(a,'ORDINARY'),'PATTERN')
  a=decode(fixture([SUB,'PRED shape=1','PRED range=0']+O,'direct'))
  with self.assertRaises(AssertionError):classify(a,'ORDINARY')
if __name__=='__main__':unittest.main()
