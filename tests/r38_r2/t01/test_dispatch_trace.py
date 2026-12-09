import pathlib,sys,unittest
ROOT=pathlib.Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'scripts/r38_r2/t01'))
from parse_dispatch_trace import decode,disposition,SELECT
P='R38T01 '
F=['FUSED_MMVF3 up=ffn_up-47 gate=ffn_gate-47 glu=ffn_swiglu-47']+[f'FUSED_RANGE node={x} count=3 first=ffn_up-47 last=ffn_swiglu-47' for x in ('ffn_up-47','ffn_gate-47','ffn_swiglu-47')]+['ORDINARY node=ffn_shared_out-47 op=MUL_MAT cols=1']
O=[f'ORDINARY node={x} op=MUL_MAT cols=1' for x in ('ffn_up-47','ffn_gate-47','ffn_swiglu-47','ffn_shared_out-47')]
def fixture(route,mode):
 lines=[]
 if mode=='replay':lines+=['GRAPH_BEGIN graph=1 capture=1']+route+['CAPTURE_LAUNCH handle=0x123 chunk=0','GRAPH_END']
 for r,s,p,n in sorted(SELECT):
  lines+=[f'DECODE_BEGIN {r} {s} {p} {n}']
  lines+=(['GRAPH_BEGIN graph=1 capture=0','REPLAY_LAUNCH handle=0x123','GRAPH_END'] if mode=='replay' else ['GRAPH_BEGIN graph=0 capture=0']+route+['GRAPH_END'])
  lines+=[f'DECODE_END {r} {s} {p} {n}']
 return [P+x for x in lines]
class Trace(unittest.TestCase):
 def test_fused_and_replay(self):
  for mode in ('direct','replay'):self.assertEqual({r['route'] for r in decode(fixture(F,mode))},{'FUSED_MMVF3'})
 def test_ordinary(self):
  self.assertEqual({r['route'] for r in decode(fixture(O,'replay'))},{'ORDINARY'})
 def test_ambiguity_and_parity(self):
  got={str(i):str(i) for i in range(325)};bad=dict(got);bad['0']='other'
  rows=decode(fixture(F,'direct'))
  self.assertEqual(disposition(got,got,rows),'ACTUAL_HOST_DISPATCH_ROUTE_OBSERVED')
  self.assertEqual(disposition(bad,got,rows),'HOLD_OBSERVER_PARITY')
  self.assertEqual(disposition(got,got,decode(fixture([], 'direct'))),'HOLD_ROUTE_UNKNOWN')
 def test_unknown_handle(self):
  l=fixture(F,'replay');l=[x.replace('REPLAY_LAUNCH handle=0x123','REPLAY_LAUNCH handle=0x456') for x in l]
  with self.assertRaises(AssertionError):decode(l)
if __name__=='__main__':unittest.main()
