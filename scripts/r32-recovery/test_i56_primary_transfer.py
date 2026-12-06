import unittest
from i56_primary_transfer import valid_mask,common_slots,ROUTE
class Test(unittest.TestCase):
 def test_identity(self):self.assertEqual(common_slots(list(range(64)),list(range(64))),[(i,i) for i in range(64)])
 def test_shift(self):self.assertEqual(common_slots(list(range(64)),list(range(1,65))),[(i,i-1) for i in range(1,64)])
 def test_duplicate(self):
  with self.assertRaises(AssertionError):common_slots([1]*64,list(range(64)))
 def test_mask(self):
  m={str(i):list(range(64)) for i in range(1,48)};valid_mask(m);m['47'][-1]=128
  with self.assertRaises(AssertionError):valid_mask(m)
 def test_route(self):
  for s in ['blk.1.exp_probs_b','blk.47.ffn_down_exps.weight','blk.12.ffn_gate_inp.weight']:self.assertTrue(ROUTE.fullmatch(s))
  for s in ['blk.0.exp_probs_b','blk.48.ffn_gate_inp.weight','blk.1.ffn_gate_shexp.weight','blk.2.attn_q.weight']:self.assertFalse(ROUTE.fullmatch(s))
if __name__=='__main__':unittest.main()
