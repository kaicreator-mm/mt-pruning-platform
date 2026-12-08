import json,pathlib,sys,unittest
ROOT=pathlib.Path(__file__).resolve().parents[3];D=ROOT/'docs/research/r38-r1/n02'
sys.path.insert(0,str(ROOT/'scripts/r38_r1/n02'))
from read_packed_witness import run
class Evidence(unittest.TestCase):
 def test_actual_raw(self):
  self.assertEqual(run(D),json.loads((D/'packed-gradient-result.json').read_text()))
 def test_native_hash(self):
  x=json.loads((D/'hash-vector-result.json').read_text())
  self.assertEqual(x['vectors'],1036);self.assertTrue(x['all_equal']);self.assertEqual(x['native_model_runtime'],'NOT_RUN')
 def test_limits(self):
  x=run(D);self.assertEqual(x['native_runtime'],'NOT_RUN');self.assertEqual(x['model_quality'],'NOT_RUN')
  self.assertEqual(x['asset_bytes']['table_fp16']+x['asset_bytes']['projection_and_gate_f32'],7413764)
if __name__=='__main__':unittest.main()
