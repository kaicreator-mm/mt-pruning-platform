import hashlib,json,pathlib,unittest
D=pathlib.Path(__file__).resolve().parents[3]/'docs/research/r38-r2/a02'
class TokenIntegrity(unittest.TestCase):
 def test_scope(self):
  x=json.loads((D/'talpco-token-annotation-integrity.json').read_text())
  self.assertEqual(x['receipt_sha256'],hashlib.sha256((D/'talpco-quarantine-result.json').read_bytes()).hexdigest())
  self.assertEqual(x['raw_ids'],1372);self.assertEqual(x['ordered_id_boundaries'],1372)
  self.assertEqual(sum(x['counts'].values()),1372)
  self.assertEqual(x['counts']['raw_malformed'],1)
  self.assertEqual(len(x['mismatch_ids']),x['counts'].get('normalized_mismatch',0))
  self.assertEqual(x['new_fit_groups_admitted']+x['new_eval_groups_admitted']+x['new_model_calls']+x['new_updates'],0)
