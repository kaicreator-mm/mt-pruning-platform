import json,pathlib,unittest
D=pathlib.Path(__file__).resolve().parents[3]/'docs/research/r38-r2/a01'
class Crosswalk(unittest.TestCase):
 def test_scope(self):
  x=json.loads((D/'teacher-fit-metadata-crosswalk.json').read_text())
  self.assertEqual(x['matched_fit_id_count'],110)
  for d in ('zh-my','my-zh'):
   self.assertEqual(x['direction_counts'][d]['teacher_id_direction_model_matches'],55)
   self.assertEqual(x['direction_counts'][d]['missing'],0)
  self.assertEqual(x['request_input_equivalence'],'NOT_ESTABLISHED')
  self.assertEqual(x['teacher_correctness'],'NOT_ESTABLISHED')
  self.assertEqual(x['paired_fusion_same_prefix_states'],'NOT_ESTABLISHED')
  self.assertEqual(x['new_teacher_calls']+x['new_model_runs']+x['new_updates'],0)
