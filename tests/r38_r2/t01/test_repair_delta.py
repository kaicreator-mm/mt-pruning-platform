import json,pathlib,unittest
D=pathlib.Path(__file__).resolve().parents[3]/'docs/research/r38-r2/t01/repair-delta'
class RepairDelta(unittest.TestCase):
 def test_budget(self):
  x=json.loads((D/'proposed-cap-delta.json').read_text())
  self.assertEqual(x['status'],'PROPOSED_NOT_ACTIVE')
  self.assertEqual(x['previous_cap'],x['consumed'])
  self.assertEqual(x['diagnostic']['max_configurations'],len(x['diagnostic']['arms']))
  self.assertEqual(x['repair']['max_configurations'],len(x['repair']['arms']))
  self.assertEqual(x['proposed_cumulative_cap'],x['consumed']+len(x['diagnostic']['arms'])+len(x['repair']['arms']))
  self.assertEqual(x['repair']['max_candidates'],1)
  self.assertEqual(x['new_optimizer_updates']+x['new_free_generation_requests'],0)
  self.assertTrue(x['product_gates_unchanged'] and x['negative_results_retained'])
if __name__=='__main__':unittest.main()
