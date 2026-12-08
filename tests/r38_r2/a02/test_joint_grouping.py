import json,pathlib,unittest,hashlib
D=pathlib.Path(__file__).resolve().parents[3]/'docs/research/r38-r2/a02'
class Joint(unittest.TestCase):
 def test_scope_and_counts(self):
  x=json.loads((D/'talpco-joint-grouping.json').read_text())
  self.assertEqual(x['receipt_sha256'],hashlib.sha256((D/'talpco-quarantine-result.json').read_bytes()).hexdigest())
  self.assertEqual(x['candidate_aligned_rows'],1371)
  self.assertEqual(x['language_metrics']['myn']['joint_components_after'],1358)
  self.assertLessEqual(x['joint_components'],1358)
  self.assertEqual(sum(int(k)*v for k,v in x['joint_component_sizes'].items()),1371)
  self.assertEqual(sum(x['joint_component_sizes'].values()),x['joint_components'])
  self.assertEqual(x['new_fit_groups_admitted']+x['new_eval_groups_admitted']+x['new_model_calls']+x['new_updates']+x['held_raw_access'],0)
if __name__=='__main__':unittest.main()
