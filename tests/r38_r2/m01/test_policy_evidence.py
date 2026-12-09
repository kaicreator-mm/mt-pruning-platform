import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/'scripts/r38_r2/m01'))
from analyze_policy_evidence import run,rank,rho
class TestPolicyEvidence(unittest.TestCase):
 def test_rank_ties(self):self.assertEqual(rank([5,1,1]),[2,.5,.5])
 def test_rho(self):self.assertAlmostEqual(rho([1,2,3],[3,2,1]),-1)
 def test_constant(self):self.assertIsNone(rho([1,1],[1,2]))
 def test_actual(self):
  r=run(Path.cwd());self.assertEqual(len(r['strata']),8);self.assertEqual(r['moe_layer_direction_phase_cells'],188);self.assertEqual(r['policy_candidates_executed'],0);self.assertTrue(all(x['pass_count']==0 for x in r['historical_actual_topk_negative']))
if __name__=='__main__':unittest.main()
