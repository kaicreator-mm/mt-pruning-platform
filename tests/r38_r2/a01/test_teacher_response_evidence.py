import json,pathlib,unittest
D=pathlib.Path(__file__).resolve().parents[3]/'docs/research/r38-r2/a01'
class ResponseEvidence(unittest.TestCase):
 def test_actual(self):
  x=json.loads((D/'teacher-response-evidence.json').read_text())
  self.assertEqual(x['primary_groups'],110);self.assertEqual(x['repeat_requests'],1)
  a=list(x['direction_counts'].values());self.assertEqual([v['primary_complete'] for v in a],[55,55])
  self.assertEqual(sum(v.get('distillation_target_exact',0) for v in a),56)
  self.assertEqual(sum(v.get('human_target_exact',0) for v in a),54)
  self.assertEqual(x['teacher_correctness'],'NOT_ESTABLISHED')
  self.assertEqual(x['new_model_runs']+x['new_teacher_calls']+x['new_updates'],0)
