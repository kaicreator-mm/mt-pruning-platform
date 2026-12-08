import json,pathlib,unittest
R=pathlib.Path(__file__).resolve().parents[3]
class Slot(unittest.TestCase):
 def setUp(self):self.x=json.loads((R/'docs/research/r38-r1/m01/slot-memory-result.json').read_text())
 def test_actual_map(self):
  m=self.x['mapping'];self.assertEqual(len(m['remaining_original_ids']),63);self.assertEqual(len(set(m['remaining_original_ids'])),63)
  self.assertNotIn(m['removed_original_id'],m['remaining_original_ids'])
  self.assertEqual(set(m['old_to_new_slot'].values()),set(range(63)));self.assertNotIn(str(m['removed_slot']),m['old_to_new_slot'])
 def test_actual_scope(self):
  self.assertEqual(self.x['source_groups'],16);self.assertEqual(self.x['positions'],48);self.assertEqual(len(self.x['raw_hashes']),16)
  self.assertEqual(self.x['current_fit_or_eval_rows_consumed'],0)
  self.assertLessEqual(self.x['decomposition_relative_closure'],1e-6)
 def test_memory_vs_mean(self):
  for d in ('zh-my','my-zh'):
   s=self.x['direction_results'][d];self.assertFalse(s['local_gate']);self.assertAlmostEqual(s['source_balanced_errors']['memory_error'],s['source_balanced_errors']['mean_error'])
   self.assertEqual(s['active_groups'],8);self.assertEqual(s['cross_group_hit_groups'],8)
 def test_no_fake_admission(self):
  self.assertEqual(self.x['status'],'ACTUAL_ONE_SLOT_MIGRATION_NO_SUPPORTED_MEMORY_SIGNAL')
  self.assertEqual(self.x['training'],'NOT_RUN');self.assertEqual(self.x['physical_remove_export'],'NOT_RUN')
if __name__=='__main__':unittest.main()
