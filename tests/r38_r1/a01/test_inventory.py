import importlib.util, pathlib, unittest
ROOT=pathlib.Path(__file__).resolve().parents[3]
spec=importlib.util.spec_from_file_location('r38_inventory',ROOT/'scripts/r38_r1/a01/inventory.py')
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
class TestInventory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.a=mod.audit(ROOT)
    def test_history(self):self.assertEqual(self.a['historical_ledger']['count'],305)
    def test_fit_counts(self):self.assertEqual(self.a['fit']['direction'],{'zh-my':55,'my-zh':55})
    def test_old_eval_excluded(self):self.assertEqual(self.a['old_evaluation']['rows'],96);self.assertFalse(any(self.a['old_evaluation']['overlap_with_old_fit'].values()))
    def test_no_automatic_admission(self):self.assertFalse(any(self.a['new_data'].values()));self.assertIn('NOT_NEW_DATA_ADMISSION',self.a['status'])
    def test_native_identity_is_historical(self):self.assertEqual(len(self.a['baseline_reference']['native']['hashes']),9);self.assertIn('NOT_RUN',self.a['baseline_reference']['status'])
    def test_reserve_not_claimed(self):self.assertLessEqual(self.a['old_reserve']['unassigned_after_exact_old_fit_eval_exclusion'],self.a['old_reserve']['count'])
if __name__=='__main__':unittest.main()
