import sys,unittest,tempfile
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path.cwd()/'scripts/r38_r2/l01/reference_eval'))
import grouped_driver as d
class TestGroupedDriver(unittest.TestCase):
    def test_cpu_import_and_identity(self):
        self.assertNotIn('torch',sys.modules);self.assertNotIn('run_packed',sys.modules)
        for a,v in [('L15_18_LOOP',408),('L3_LOOP',384),('FUSION_OFF',376)]:
            self.assertEqual(d.identity(dict(arm=a,lease_groups=[]))['routed_expert_visits_per_token'],v)
    def test_missing_exact_admission_no_dispatch(self):
        with patch.object(d.base,'comment',return_value='VERDICT=ACCEPT_SCOPED'):
            with self.assertRaises(ValueError):d.admit(1)
    def test_config_matches_frozen_source_metadata(self):
        with patch.object(d,'CODE',Path.cwd()/'docs/research/r38-r2/l01/final-training'):
            r=d.config();self.assertEqual(len(r['rows']),192)
            self.assertEqual(r['maximum_planned_lease_groups'],962)
    def test_terminal_missing_and_chain_incomplete_hold(self):
        with tempfile.TemporaryDirectory() as t:
            with patch.object(d,'CTRL',Path(t)),patch.object(d,'OUT',Path(t)):
                with self.assertRaises(ValueError):d.final_reconcile({},[],1,None)

    def test_only_display_hours_are_normalized(self):
        a=dict(rows=[dict(lease_groups=[dict(scenario_seconds=300.1)])],scenarios=[dict(scenario_hours=34.618684531111114)])
        b=dict(rows=a['rows'],scenarios=[dict(scenario_hours=34.61868453111113)])
        self.assertEqual(d.plan_projection(a),d.plan_projection(b))
        b['rows']=[dict(lease_groups=[dict(scenario_seconds=300.100001)])]
        self.assertNotEqual(d.plan_projection(a),d.plan_projection(b))

    def test_metric_pin_and_drift(self):
        self.assertEqual(d.identity(dict(arm='FUSION_OFF',lease_groups=[]))['metric_sha256'],d.METRIC_PIN)
        fixture={'metric_sha256':d.METRIC_PIN,'identity':{'versions':{'numpy':'2.2.6','sacrebleu':'2.6.0'}}}
        with patch.object(d,'file_hash',return_value=d.METRIC_META_SHA),patch.object(d,'read',return_value=fixture),patch.object(d,'sha',return_value=d.METRIC_PIN):
            with patch.object(d.subprocess,'check_output',return_value=b'{"metric_sha256":"wrong","chrf2pp":99}'):
                with self.assertRaises(ValueError):d.metric_call('test','test')
            with patch.object(d.subprocess,'check_output',return_value=b'{"metric_sha256":"wrong"}'):
                with self.assertRaises(ValueError):d.metric_call()
            with patch.object(d.subprocess,'check_output',return_value=__import__('json').dumps(dict(metric_sha256=d.METRIC_PIN,chrf2pp=99)).encode()):
                self.assertEqual(d.metric_call('test','test')['chrf2pp'],99)
