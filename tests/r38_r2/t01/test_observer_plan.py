import hashlib,importlib.util,json,pathlib,unittest
ROOT=pathlib.Path(__file__).resolve().parents[3]
D=ROOT/'docs/research/r38-r2/t01';S=ROOT/'scripts/r38_r2/t01/prepare_dispatch_observer.py'
spec=importlib.util.spec_from_file_location('observer',S);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class Observer(unittest.TestCase):
 def test_pin_and_plan(self):
  p=json.loads((D/'observer-plan.json').read_text())
  self.assertEqual(p['source_sha256'],m.PIN)
  self.assertEqual(p['generator_sha256'],hashlib.sha256(S.read_bytes()).hexdigest())
  self.assertEqual(p['patch_sha256'],hashlib.sha256((D/'dispatch-observer.patch').read_bytes()).hexdigest())
  self.assertEqual(len(p['baseline_arms'])+len(p['prospective_arms']),6)
  self.assertEqual(p['new_model_runs'],0)
  self.assertTrue(p['status'].endswith('NOT_COMPILED_OR_RUN'))
  with self.assertRaises(ValueError):m.change(b'wrong source')
 def test_additive_only(self):
  p=(D/'dispatch-observer.patch').read_text().splitlines()
  self.assertFalse(any(x.startswith('-') and not x.startswith('---') for x in p))
  added='\n'.join(x[1:] for x in p if x.startswith('+') and not x.startswith('+++'))
  for tag in ('FUSED_MMVF3','FUSED_RANGE','ORDINARY'):self.assertIn(tag,added)
  for bad in ('cudaDeviceSynchronize','cudaStreamSynchronize','ggml_set_output','ggml_set_op_params','GGML_CUDA_DISABLE_FUSION'):self.assertNotIn(bad,added)
if __name__=='__main__':unittest.main()
