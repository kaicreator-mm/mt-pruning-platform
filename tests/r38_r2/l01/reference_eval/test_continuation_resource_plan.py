import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/'scripts/r38_r2/l01/reference_eval'))
from continuation_resource_plan import groups
class TestResourceGrouping(unittest.TestCase):
    def test_exact_fixed_coverage(self):
        for p in (45,150,215):
            for v in (376,384,408):
                row=dict(prompt_tokens=p,routed_expert_visits_per_token=v)
                g=groups(row)
                self.assertEqual(g[0]['start_decision'],0)
                self.assertEqual(g[-1]['end_decision_exclusive'],640)
                self.assertEqual(sum(x['segments'] for x in g),40)
                self.assertTrue(all(x['scenario_seconds']<=9000.000001 for x in g))
                self.assertTrue(all(a['end_decision_exclusive']==b['start_decision'] for a,b in zip(g,g[1:])))
                self.assertEqual(g,groups(row))
    def test_invalid(self):
        with self.assertRaises(ValueError):groups(dict(prompt_tokens=1409,routed_expert_visits_per_token=376))
        with self.assertRaises(ValueError):groups(dict(prompt_tokens=150,routed_expert_visits_per_token=376),17)
    def test_scenario_not_request_cap_change(self):
        r=dict(prompt_tokens=215,routed_expert_visits_per_token=408)
        self.assertEqual(sum(x['segments'] for x in groups(r,128)),8)
        self.assertEqual(sum(x['segments'] for x in groups(r)),40)
