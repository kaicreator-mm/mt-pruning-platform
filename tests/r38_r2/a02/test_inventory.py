import importlib.util,json,pathlib,unittest
ROOT=pathlib.Path(__file__).resolve().parents[3]
p=ROOT/'scripts/r38_r2/a02/inventory.py';s=importlib.util.spec_from_file_location('inventory',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
class Inventory(unittest.TestCase):
 def test_actual_reproduction(self):
  x=m.audit(ROOT/'docs/research/r38-r1');y=json.loads((ROOT/'docs/research/r38-r2/a02/metadata-inventory.json').read_text());self.assertEqual(x,y)
  self.assertEqual(sum(v['rows'] for v in x['roles'].values()),254)
  self.assertEqual(x['fit']['my-zh']['response_tokens'],906);self.assertEqual(x['fit']['zh-my']['response_tokens'],7579)
  self.assertEqual(x['new_admitted_groups'],0);self.assertEqual(x['new_raw_rows_read'],0)
 def test_role_boundaries(self):
  x=m.audit(ROOT/'docs/research/r38-r1')
  self.assertEqual(len(x['cross_role_checks']),15)
  self.assertEqual(x['fit_only_ngram_support']['my-zh']['2']['other_group_hits'],105)
  self.assertEqual(x['fit_only_ngram_support']['zh-my']['3']['other_group_hits'],6759)
  self.assertEqual(x['final_panel_admitted'],0)
if __name__=='__main__':unittest.main()
