import unittest
from i43_span_partition import partition,interaction
EOS=120025
class TestPartition(unittest.TestCase):
 def test_exact_and_conservation(self):
  table={1:'前',2:'退',3:'货',4:'后'};dec=lambda ids:''.join(table[i] for i in ids)
  r=partition([1,2,3,4,EOS],[-1,-2,-3,-4], '前退货后',1,3,dec,1)
  self.assertEqual(r['parts'],{'lead':0,'local_window':-3,'suffix':-3,'eos':-4});self.assertTrue(r['exact_boundaries'])
 def test_crossing(self):
  table={1:'前',2:' 退',3:'货。',4:'后'};dec=lambda ids:''.join(table[i] for i in ids)
  r=partition([1,2,3,4,EOS],[-1,-2,-3,-4], '前 退货。后',2,4,dec,1)
  self.assertEqual(r['boundary_overhang_chars'],[1,1]);self.assertEqual(r['window_text'],' 退货。')
 def test_burmese_byte_prefix(self):
  b='前 မြန်မာ 后'.encode(); ids=list(b); dec=lambda x:bytes(x).decode('utf-8',errors='replace'); text=b.decode(); n=len('前 '.encode());r=partition(ids+[EOS],[-.1]*(len(ids)+1-n),text,2,7,dec,n)
  self.assertEqual(r['window_text'],'မြန်မာ'[:5]);self.assertTrue(r['exact_boundaries'])
 def test_bad_prefix(self):
  with self.assertRaises(ValueError):partition([1,2,EOS],[-1,-2], 'ab',0,1,lambda x:''.join('ab'[i-1] for i in x),1)
 def test_nonfinite(self):
  with self.assertRaises(ValueError):partition([1,2,EOS],[-1,float('nan')], 'ab',1,2,lambda x:''.join('ab'[i-1] for i in x),1)
 def test_interaction(self):
  dec=lambda x:''.join('abc'[i-1] for i in x)
  def p(k):return partition([1,2,3,EOS],[-k,-2,-1], 'abc',1,2,dec,1)
  r=interaction({'correct':p(4),'contrast':p(3)},{'correct':p(1),'contrast':p(3)})
  self.assertEqual(r['source_interaction']['local_window'],3)
  with self.assertRaises(ValueError):interaction({'correct':p(4),'contrast':p(3)},{'correct':dict(p(1),window_text='x'),'contrast':p(3)})
if __name__=='__main__':unittest.main()
