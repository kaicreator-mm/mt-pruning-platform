import json,pathlib,unittest,hashlib
ROOT=pathlib.Path(__file__).resolve().parents[3];D=ROOT/'docs/research/r38-r2/a02'
class Capacity(unittest.TestCase):
 def test_partition(self):
  x=json.loads((D/'alt-group-capacity.json').read_text())
  self.assertEqual(x['official_train_groups'],1698)
  self.assertEqual(x['partition_counts'],{'PRIOR_N01_ROLE_QUARANTINE':96,'PRIOR_COMMON_EVAL_QUARANTINE':96,'PRIOR_RESERVE_NOT_CONFIRMED_UNUSED':76,'PRIOR_UNUSED_JOINT_RESERVE_NOT_TRAINING':18})
  self.assertEqual(sum(x['partition_counts'].values()),286)
  self.assertEqual(x['new_eligible_fit_groups'],0);self.assertEqual(x['new_eligible_final_groups'],0)
  for n,h in x['source_hashes'].items():self.assertEqual(hashlib.sha256((ROOT/'docs/research'/n).read_bytes()).hexdigest(),h)
 def test_rights(self):
  x=json.loads((D/'source-rights-wave2.json').read_text());s={r['id']:r for r in x['sources']}
  self.assertEqual(s['ALT_parallel']['license_declared'],'CC-BY-4.0')
  self.assertEqual(s['Myanmar_ALT_treebank']['license_declared'],'CC-BY-NC-SA-4.0')
  self.assertTrue(s['Myanmar_ALT_treebank']['role'].startswith('QUARANTINE'))
  self.assertEqual(len(s['TALPCo']['actual_file_metadata']),6)
  self.assertEqual(x['new_raw_rows_read'],0);self.assertEqual(x['new_fit_groups_admitted'],0)
if __name__=='__main__':unittest.main()
