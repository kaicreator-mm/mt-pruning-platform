import hashlib,json,pathlib,unittest
D=pathlib.Path(__file__).resolve().parents[3]/'docs/research/r38-r2/a02'
class Census(unittest.TestCase):
 def test_actual(self):
  p=D/'fit-and-quarantine-census.json';x=json.loads(p.read_text())
  self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),'1fb3deb3fc50e3498c74782a905536ad1a5d8e6dc464e12aba415a416aa0fd7e')
  self.assertEqual(x['fit_reconstruction']['fit_verified'],110)
  for r in x['fit_direction_stats'].values():
   self.assertEqual(r['groups'],55);self.assertEqual(r['nfc_changes'],34)
  self.assertEqual(x['candidate_exact_near_components'],1358)
  self.assertEqual(sum(int(k)*v for k,v in x['candidate_component_size_histogram'].items()),1371)
  self.assertEqual(x['candidate_vs_110_fit_near_rows'],0)
  self.assertEqual(x['held_raw_rows_consumed'],0)
  self.assertEqual(x['new_fit_groups_admitted']+x['new_eval_groups_admitted']+x['new_model_requests']+x['new_updates'],0)
if __name__=='__main__':unittest.main()
