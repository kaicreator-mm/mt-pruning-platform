import importlib.util,json,pathlib,unittest
ROOT=pathlib.Path(__file__).resolve().parents[3];D=ROOT/'docs/research/r38-r1/n01'
spec=importlib.util.spec_from_file_location('index',ROOT/'scripts/r38_r1/n01/engram_index.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class Index(unittest.TestCase):
 def test_numeric_equivalence(self):
  self.assertEqual(m.decimal_alias(' ၁၂၃'),m.decimal_alias(' １２３'));self.assertEqual(m.decimal_alias('123'),m.decimal_alias('၁၂၃'))
  self.assertNotEqual(m.decimal_alias(' 123'),m.decimal_alias('123'))
  self.assertIsNone(m.decimal_alias('၂၀၂၆年'));self.assertIsNone(m.decimal_alias('မြန်မာ'))
 def test_causal_prefix(self):
  a={1:'D:1',7:'D:1'};self.assertEqual(m.keys([2,1,3],a),m.keys([2,7,3],a))
  self.assertEqual(m.keys([9,2,1,3],a),m.keys([2,1,3],a));self.assertEqual(m.keys([1],a),{})
  self.assertNotEqual(m.keys([2,1,4],a),m.keys([2,1,3],a))
 def test_partition_ranges(self):
  layout={2:8192,3:32768};k=('T:1','T:2','T:3');r=[m.partitioned_index(k[-n:],n,h,layout) for n in m.ORDERS for h in range(2)]
  self.assertTrue(0<=r[0]<8192 and 8192<=r[1]<16384 and 16384<=r[2]<49152 and 49152<=r[3]<81920)
  self.assertEqual(r,[m.partitioned_index(k[-n:],n,h,layout) for n in m.ORDERS for h in range(2)])
 def test_bad_key(self):
  with self.assertRaises(ValueError):m.index(('T:1',),2,0,8)
 def test_actual_census(self):
  a=json.loads((D/'fit-census-result.json').read_text());b=json.loads((D/'fit-census-partitioned-result.json').read_text())
  self.assertIsNone(a['chosen_layout']);self.assertEqual(a['overall'],b['overall'])
  self.assertEqual(b['source_fit_groups'],110);self.assertEqual(b['source_evaluation_rows_consumed'],0)
  self.assertEqual(b['prefix_causality_checks'],21047)
  self.assertEqual(b['direction_stats']['my-zh']['counts']['response_tokens'],906);self.assertEqual(b['direction_stats']['zh-my']['counts']['response_tokens'],7579)
 def test_layout_actual(self):
  x=json.loads((D/'fit-census-partitioned-result.json').read_text());p=x['chosen_layout'];self.assertEqual(p['rows_per_partition_by_order'],{'2':8192,'3':32768})
  self.assertEqual(p['total_rows']*p['embedding_dim_per_row'],p['table_parameters']);self.assertEqual(p['table_weight_bytes'],2*p['table_parameters'])
  self.assertTrue(all(h['recurring_collision_fraction']<=.1 for a in x['partitioned_collision'].values() for h in a['heads']))
  self.assertEqual(sum(a['joint_collision_keys'] for a in x['partitioned_collision'].values()),0)
  self.assertGreater(sum(h['recurring_contaminated_keys'] for a in x['partitioned_collision'].values() for h in a['heads']),0)
if __name__=='__main__':unittest.main()
