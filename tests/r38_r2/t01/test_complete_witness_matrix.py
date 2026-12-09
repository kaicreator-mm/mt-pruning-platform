import pathlib,json,sys,unittest
R=pathlib.Path(__file__).resolve().parents[3];sys.path.insert(0,str(R/'scripts/r38_r2/t01'))
from compare_route_audit import normalize,compare,parse,SELECT,TARGET
def node(n,s=1,i=0,op='MUL_MAT',stream=0):return f'{s}|{i}|{stream}|{n}|{op}|768|1|1|1|0'
def events(fused):return [node('before')]+[node(n,3 if fused else 1,i if fused else 0,'GLU' if i==2 else 'MUL_MAT') for i,n in enumerate(TARGET)]+[node('after')]
def trace(fused):
 a=[]
 for j,(r,s,p,n) in enumerate(sorted(SELECT)):
  a.append(f'R38T01 DECODE_BEGIN {r} {s} {p} {n}')
  if j==0:
   a.append('R38T01 GRAPH_BEGIN graph=1 capture=1')
   a.extend('R38T01 ROUTE '+e for e in events(fused))
   a.extend(['R38T01 CAPTURE_LAUNCH handle=0x10 chunk=0','R38T01 GRAPH_END'])
  else:a.extend(['R38T01 GRAPH_BEGIN graph=1 capture=0','R38T01 REPLAY_LAUNCH handle=0x10','R38T01 GRAPH_END'])
  a.append(f'R38T01 DECODE_END {r} {s} {p} {n}')
 return a
class Matrix(unittest.TestCase):
 def test_matrix(self):
  x=json.loads((R/'docs/research/r38-r2/t01/complete-witness-delta/matrix.json').read_text())
  a=x['configurations'];self.assertEqual(len(a),29);self.assertEqual(len({z['id'] for z in a}),29)
  self.assertEqual(x['consumed']+len(a),38);self.assertFalse(x['execution_authorized'])
  self.assertEqual(sum(z['observer']=='local_callback' for z in a),5)
 def test_target_only(self):
  a,b=parse(trace(False)),parse(trace(True));self.assertEqual(compare(a,b,True)['status'],'PASS_HOST_ROUTE_SCOPE')
  self.assertEqual(len(compare(a,b,True)['changed_target_batches']),6)
  self.assertEqual(compare(a,b,False)['status'],'HOLD_ROUTE_DIFFERENCE')
  z=events(True);z[-1]=node('after',stream=1)
  self.assertEqual(compare(a,{k:normalize(z) for k in SELECT},True)['status'],'HOLD_ROUTE_DIFFERENCE')
 def test_unknown(self):
  with self.assertRaises(AssertionError):normalize(events(True)[:-2])
  with self.assertRaises(AssertionError):parse([s.replace('handle=0x10','handle=0x11') if 'REPLAY' in s else s for s in trace(False)])
