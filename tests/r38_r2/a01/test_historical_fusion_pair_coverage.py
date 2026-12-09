import json,pathlib,unittest
D=pathlib.Path(__file__).resolve().parents[3]/'docs/research/r38-r2/a01'
class Coverage(unittest.TestCase):
 def test_exact_scope(self):
  x=json.loads((D/'historical-fusion-pair-coverage.json').read_text())
  self.assertEqual(x['fit_groups'],110)
  self.assertEqual([r['row_count'] for r in x['receipts']],[8,40,40])
  self.assertEqual([r['source_hash_direction_matches'] for r in x['receipts']],[0,0,0])
  self.assertEqual([r['plan_has_exact_fusion'] for r in x['receipts']],[False,True,False])
  self.assertEqual(x['new_same_prefix_pairs_established']+x['new_model_runs']+x['new_teacher_calls']+x['new_updates'],0)
  self.assertEqual(x['teacher_correctness'],'NOT_ESTABLISHED')
