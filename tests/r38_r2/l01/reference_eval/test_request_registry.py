import json,sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/'scripts/r38_r2/l01/reference_eval'))
from request_registry import Registry,schedule,ARMS
from segments import sha
def plan():
    return dict(max_new_generation_requests=192,arms=[{'id':a} for a in ARMS],eval_roles={r:[dict(group=f'{r}-{i}',direction='my-zh' if i<8 else 'zh-my',request_sha256=sha([r,i])) for i in range(16)] for r in ('calibration','selection')})
class TestRegistry(unittest.TestCase):
    def setUp(self):
        self.t=tempfile.TemporaryDirectory();self.root=Path(self.t.name)/'eval';self.p=plan();self.pin=sha(self.p)
        self.r=Registry(self.root,self.p,self.pin);self.rows=schedule(self.p)
        self.pins={k:'a'*64 for k in ('role_sha256','base_sha256','checkpoint_sha256','runtime_sha256','decoder_sha256','tokenizer_sha256','reference_code_sha256')};self.pins['plan_sha256']=self.pin
        self.prompt=[1,2,3];self.releases=[]
    def tearDown(self):self.t.cleanup()
    def run_segment(self,prior,row=None,greedy=None,lease='l1',batch='b1',pins=None):
        return self.r.run_next(prior,sha(prior),self.releases,row or self.rows[0],self.prompt,pins or self.pins,lease,batch,greedy or (lambda ids,n,eos:([4]*n,'LENGTH',len(ids))),lambda ids:','.join(map(str,ids)),lambda _:55.,lambda:0)
    def release(self,l='l1',b='b1'):
        self.releases.append(dict(unit=l,batch=b,event='release',project='mt-pruning-platform',rc=0,tree_terminated=True))
    def test_budget_and_role_order(self):
        self.assertEqual(len(self.rows),192)
        self.assertTrue(all(x['role']=='calibration' for x in self.rows[:96]))
        self.assertTrue(all(x['role']=='selection' for x in self.rows[96:]))
        prior=self.r.snapshot()
        with self.assertRaises(ValueError):self.run_segment(prior,self.rows[96])
        self.assertFalse(self.root.exists())
    def test_resume_exact_prefix_and_release(self):
        prior=self.r.snapshot();x=self.run_segment(prior)
        self.assertEqual(x['completed'],0)
        self.assertNotIn('prediction_tokens',json.dumps(x))
        with self.assertRaises(ValueError):self.run_segment(x,lease='l2',batch='b2')
        self.release()
        def callback(ids,n,eos):
            self.assertEqual(ids,self.prompt+[4]*16)
            return [8],'EOS',123
        y=self.run_segment(x,greedy=callback,lease='l2',batch='b2')
        self.assertEqual(y['completed'],1)
        self.assertNotIn('prediction_tokens',json.dumps(y))
        self.release('l2','b2')
        z=self.run_segment(y,row=self.rows[1],greedy=lambda *_:([],'EOS',1),lease='l3',batch='b3')
        self.assertEqual(z['completed'],2)
    def test_valid_shaped_edit_rejected(self):
        x=self.run_segment(self.r.snapshot());self.release()
        f=self.root/'001/segments/001.result.json';v=json.loads(f.read_text());v['tokens'][0]=5;f.write_text(json.dumps(v))
        with self.assertRaises(ValueError):self.run_segment(x,lease='l2',batch='b2')
    def test_incomplete_no_retry(self):
        def fail(*_):raise RuntimeError('fixture')
        with self.assertRaises(RuntimeError):self.run_segment(self.r.snapshot(),greedy=fail)
        with self.assertRaises(ValueError):self.r.snapshot()
    def test_checkpoint_identity_and_duplicate_release(self):
        x=self.run_segment(self.r.snapshot());self.release()
        with self.assertRaises(ValueError):self.run_segment(x,pins={**self.pins,'checkpoint_sha256':'b'*64},lease='l2',batch='b2')
        self.release()
        with self.assertRaises(ValueError):self.run_segment(x,lease='l2',batch='b2')

    def test_cross_request_identity_and_lease_reuse(self):
        x=self.run_segment(self.r.snapshot(),greedy=lambda *_:([],'EOS',1));self.release()
        for pins,lease,batch in [({**self.pins,'runtime_sha256':'b'*64},'l2','b2'),(self.pins,'l1','b2'),(self.pins,'l2','b1')]:
            with self.assertRaises(ValueError):self.run_segment(x,row=self.rows[1],pins=pins,lease=lease,batch=batch)
        self.assertFalse((self.root/'002').exists())
    def test_preflight_rejects_resume_drift_before_callback(self):
        x=self.run_segment(self.r.snapshot());self.release()
        with self.assertRaises(ValueError):
            self.r.preflight(x,sha(x),self.releases,self.rows[0],self.prompt,{**self.pins,'checkpoint_sha256':'b'*64},'l2','b2')
        self.assertFalse((self.root/'001/002.lease-attempt.json').exists())
