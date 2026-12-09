import sys,json,unittest
from pathlib import Path
root=Path.cwd();sys.path.insert(0,str(root/'scripts/r38_r2/l01/eval_candidate'))
from qualification_plan import build,digest,PLAN_SHA,ROLE_SHA
class TestScope(unittest.TestCase):
 def test_bound_and_identity(self):
  p=root/'.agent/execution/R38-R2-L01/bounded-plan.json';r=root/'docs/research/r38-r1/a01/final-research-contract.json'
  self.assertEqual(digest(p),PLAN_SHA);self.assertEqual(digest(r),ROLE_SHA)
  scope=build(json.loads(p.read_text()),json.loads(r.read_text()))
  self.assertEqual(scope,json.loads((root/'docs/research/r38-r2/l01/eval-candidate/forced-prefix-plan.json').read_text()))
  self.assertEqual((scope['case_count'],scope['max_full_forwards'],scope['max_cached_appends'],scope['max_comparisons']),(12,48,84,72))
  self.assertEqual(scope['max_new_generation_requests'],0)
  self.assertEqual(scope['max_optimizer_updates'],0)
  self.assertEqual(scope['abs_logit_max'],.002)
  self.assertEqual({x['direction'] for x in scope['fit']},{'my-zh','zh-my'})
 def test_fail_closed_missing_fit(self):
  p=json.loads((root/'.agent/execution/R38-R2-L01/bounded-plan.json').read_text());r=json.loads((root/'docs/research/r38-r1/a01/final-research-contract.json').read_text())
  r['rows']=[x for x in r['rows'] if x['group']!=p['fit_schedule'][0]['groups'][0]['group']]
  with self.assertRaises(AssertionError):build(p,r)
