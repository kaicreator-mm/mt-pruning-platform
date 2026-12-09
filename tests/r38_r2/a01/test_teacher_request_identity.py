import json,pathlib,hashlib,unittest
D=pathlib.Path(__file__).resolve().parents[3]/'docs/research/r38-r2/a01'
class Identity(unittest.TestCase):
 def test_actual(self):
  p=D/'teacher-fit-request-identity.json';x=json.loads(p.read_text())
  self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),'168aa20c25d23eed91de1d81ffeaa894db4ed54d241dc41226d1247a48dc945b')
  self.assertEqual(len({r['id'] for r in x['records']}),110);self.assertEqual(len(x['records']),111)
  self.assertEqual(x['direction_groups'],{'zh-my':55,'my-zh':55})
  self.assertEqual(x['request_prompt_identity'],'EXACT_SAME_SOURCE_PROMPT_IDS')
  self.assertEqual(x['teacher_correctness'],'NOT_ESTABLISHED')
  self.assertEqual(x['new_teacher_calls']+x['new_model_runs']+x['new_updates'],0)
