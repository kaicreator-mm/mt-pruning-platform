import json,pathlib,unittest
D=pathlib.Path(__file__).resolve().parents[3]/'docs/research/r38-r1/a01'
class WaveWitness(unittest.TestCase):
 def test_exact_scope(self):
  x=json.loads((D/'wave01-overlap-result.json').read_text())
  self.assertEqual(len(x['files']),10)
  self.assertEqual(sum(i['rows'] for i in x['files']),4000)
  self.assertTrue(all(v['wave01_sources']==2000 and v['omni_rows']==988 and v['tico_representatives']==30 for v in x['stats'].values()))
 def test_no_collisions_not_admission(self):
  x=json.loads((D/'wave01-overlap-result.json').read_text())
  self.assertEqual(x['collision_group_count'],0)
  self.assertEqual(x['tico_known_r37_raw_hash_collisions'],[])
  self.assertIn('NOT_ADMISSION',x['status'])
if __name__=='__main__':unittest.main()
