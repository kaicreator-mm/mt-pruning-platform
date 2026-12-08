import json,pathlib,unittest
from mtpruning.r38_r1.quant.layout import aligned,q8_bytes,plan
R=pathlib.Path(__file__).resolve().parents[3]
class Layout(unittest.TestCase):
 def setUp(self):self.x=json.loads((R/'docs/research/r38-r1/x01/value-q8-result.json').read_text())
 def test_blocks(self):
  self.assertEqual(q8_bytes([2048,512]),1114112);self.assertEqual(aligned(33,32),64)
  with self.assertRaises(ValueError):q8_bytes([31,512])
 def test_full_native_rows(self):
  x=self.x;self.assertEqual(len(x['rows']),48);self.assertEqual(x['changed_tensors'],48)
  self.assertTrue(all(len(r['native_q8_sha256'])==64 and len(r['source_f16_sha256'])==64 and 0<=r['relative_weight_l2']<.01 for r in x['rows']))
  self.assertEqual(sum(r['old_bytes']-r['new_bytes'] for r in x['rows']),x['projected_saving_bytes'])
 def test_untouched(self):
  x=self.x;self.assertEqual(len(x['layout']['tensors']),766);self.assertEqual(sum(r['changed'] for r in x['layout']['tensors']),48)
  for r in x['layout']['tensors']:
   if r['changed']:self.assertTrue(r['name'].endswith('.attn_v.weight'));self.assertEqual((r['old_type'],r['new_type']),(1,8))
   else:self.assertEqual(r['old_bytes'],r['new_bytes']);self.assertEqual(r['old_type'],r['new_type'])
 def test_alignment_and_file_prediction(self):
  x=self.x;self.assertEqual(x['aligned_payload_before']-x['aligned_payload_after'],47185920)
  self.assertEqual(x['old_file_bytes']-x['projected_same_metadata_file_bytes'],47185920)
  self.assertFalse(x['full_model_written']);self.assertEqual(x['model_execution'],'NOT_RUN')
if __name__=='__main__':unittest.main()
