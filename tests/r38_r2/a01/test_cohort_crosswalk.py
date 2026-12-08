import json,pathlib,unittest,hashlib
D=pathlib.Path(__file__).resolve().parents[3]/'docs/research/r38-r2/a01'
class Crosswalk(unittest.TestCase):
 def test_scope(self):
  p=D/'actual-cohort-crosswalk-input.json';x=json.loads((D/'cohort-crosswalk-wave3.json').read_text())
  self.assertEqual(x['input_sha256'],hashlib.sha256(p.read_bytes()).hexdigest())
  self.assertEqual(x['technical_fit_groups'],4);self.assertEqual(x['technical_fit_positions'],103)
  self.assertEqual(x['technical_fit_directions'],{'my-zh':2,'zh-my':2})
  self.assertTrue(x['historical_match_status'].startswith('NOT_ESTABLISHED'))
  self.assertEqual(x['new_teacher_calls']+x['new_model_runs']+x['new_training_updates'],0)
if __name__=='__main__':unittest.main()
