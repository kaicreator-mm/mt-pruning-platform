import pathlib,json,unittest
D=pathlib.Path(__file__).resolve().parents[3]/'docs/research/r38-r2/a02'
class Quarantine(unittest.TestCase):
 def test_scope(self):
  x=json.loads((D/'talpco-quarantine-result.json').read_text())
  self.assertEqual(x['raw_aligned_ids'],1372);self.assertEqual(x['malformed_ids'],['3045'])
  self.assertEqual(x['valid_nonempty_rows'],1371)
  self.assertEqual(x['distinct_normalized_myanmar_sentences']+x['duplicate_excess_rows'],1371)
  self.assertEqual(sum(x['myanmar_normalized_character_buckets'].values()),1371)
  self.assertEqual(x['new_fit_groups_admitted'],0);self.assertEqual(x['new_eval_groups_admitted'],0)
  self.assertFalse(x['index_built']);self.assertEqual(x['new_model_requests'],0)
if __name__=='__main__':unittest.main()
