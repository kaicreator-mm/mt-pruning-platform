import pathlib as P,sys,json,tempfile,unittest,subprocess
R=P.Path(__file__).resolve().parents[3];sys.path.insert(0,str(R/'scripts/r38_r2/t01'))
from repair_arm_runtime import monitor,log_controls,expected_batches
from dispatch_repaired_arm import admission
class Proc:
 def __init__(self,n=3):self.n=n;self.returncode=None;self.terminated=False
 def poll(self):
  self.n-=1
  if self.n<=0:self.returncode=0
  return self.returncode
 def terminate(self):self.terminated=True;self.n=0;self.returncode=-15
 def wait(self,timeout):return self.returncode
class ArmRuntime(unittest.TestCase):
 def test_watchdog(self):
  a=Proc();self.assertEqual(monitor(a,sample=lambda:11000,sleep=lambda _:None)['peak_sampled_mib'],11000)
  a=Proc(10)
  with self.assertRaisesRegex(RuntimeError,'VRAM'):monitor(a,sample=lambda:16385,sleep=lambda _:None)
  self.assertTrue(a.terminated)
  a=Proc(10)
  def fail():raise ValueError('bad GPU sample')
  with self.assertRaises(ValueError):monitor(a,sample=fail,sleep=lambda _:None)
  self.assertTrue(a.terminated)
 def test_causal_and_kv_controls(self):
  cfg={'arm':'loop_trained','mode':'trained','full_context':True,'observer':'none'}
  lines=[f'llama_kv_cache: layer {i:3}: dev = CUDA0' for i in range(52)]+['llama_kv_cache:      CUDA0 KV buffer size =   208.00 MiB','MAX_CONTEXT 2048 complete']+[f'R38_CAUSAL_PASS {i} 16 32' for i in range(4)]+['PASS']
  with tempfile.TemporaryDirectory() as t:
   p=P.Path(t)/'log';p.write_text('\n'.join(lines));self.assertEqual(log_controls(p,cfg)['logical_kv_layers'],52)
   p.write_text('\n'.join(lines[1:]))
   with self.assertRaises(AssertionError):log_controls(p,cfg)
 def test_no_prospective_activation(self):
  with self.assertRaisesRegex(RuntimeError,'HOLD'):admission(None,{'status':'PARTIAL_EXECUTABLE_BINDING_NOT_ADMISSION'},{'status':'ACTIVE_EXACT_REVIEWED_DELTA'})
 def test_batch_coverage(self):
  p={'rows':[{'tokens':32}]*4}
  a=expected_batches(p,False);b=expected_batches(p,True)
  self.assertEqual(len(a),152);self.assertEqual(len(b)-len(a),64)
