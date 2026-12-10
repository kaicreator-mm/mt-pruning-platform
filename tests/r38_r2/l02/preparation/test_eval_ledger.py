import io
import tempfile
import unittest
from pathlib import Path
import torch
from training_ledger import TrainingLedger, canonical, sha
from eval_ledger import EvalLedger


class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.training={};arms={}
        for arm in ('control','depth3'):
            l=TrainingLedger(self.root/arm,{'arm':arm},['a'*64],create=True)
            a=torch.nn.Linear(1,1);o=torch.optim.AdamW(a.parameters());i=l.reserve();a(torch.ones(1,1)).sum().backward();o.step();l.finish(i,a,o,{})
            self.training[arm]=l;arms[arm]={'ledger_identity':l.identity,'checkpoint_sha256':l.scan()[0][-1]['checkpoint_sha256']}
        self.rows={str(i):dict(group=str(i),role=r,direction=d,ids=[i+1,2],reference='private-reference') for i,(r,d) in enumerate((('selection','zh-my'),('calibration','my-zh'),('selection','my-zh'),('calibration','zh-my')))}
        self.plan=dict(arms=arms,fit_groups=['fit0'],groups={k:{'role':v['role'],'direction':v['direction'],'row_sha256':sha(canonical(v))} for k,v in self.rows.items()})
        self.l=EvalLedger(self.root/'eval',self.plan,sha(canonical(self.plan)),create=True)
    def tearDown(self):self.tmp.cleanup()
    def generate(self,arm,ck,ids):
        self.assertIsInstance(ids,list);self.assertEqual(torch.load(io.BytesIO(ck),weights_only=True)['identity'],self.training[arm].identity)
        return dict(tokens=[1],text='private-prediction',stop='EOS',decisions=2,routed_expert_calls=123)
    def run_next(self,**kw):
        args=dict(training=self.training,rows=self.rows,generate=self.generate,score=lambda p,r:25.);args.update(kw);return self.l.run_next(**args)
    def test_full_panel_private_and_order(self):
        done=[self.run_next() for _ in range(8)]
        self.assertEqual([r['role'] for r in done],['calibration']*4+['selection']*4)
        self.assertEqual(len({(r['arm'],r['group']) for r in done}),8)
        self.assertNotIn('private-prediction',str(done));self.assertNotIn('private-reference',str(done))
        self.assertEqual(len(self.l.scan()[0]),8)
        with self.assertRaises(ValueError):self.run_next()
    def test_integrated_candidate_generation(self):
        from candidate_forward import Candidate
        from matched_loop import WindowAdapter
        from test_packed_loss import setup, decode
        from packed_generate import generate
        from matched_step import matched_step
        m,a,_,row=setup();m.eval()
        training={};arms={}
        for arm,axis,visits in (('control','control',2),('depth3','depth',3)):
            c=Candidate(WindowAdapter,a.state_dict(),axis=axis,visits=visits)
            o=torch.optim.AdamW(c.parameters(),lr=.001,weight_decay=0)
            l=TrainingLedger(self.root/('actual-'+arm),{'arm':arm},['b'*64],create=True)
            i=l.reserve()
            from packed_loss import make_loss
            fit=[row,{**row,'group':'fit-other','direction':'my-zh','ids':[2,4,5,6,8]}]
            metrics=matched_step(m,c,o,fit,make_loss(decode,(15,18),width=8,vocab=17))
            l.finish(i,c,o,metrics);training[arm]=l
            arms[arm]={'ledger_identity':l.identity,'checkpoint_sha256':l.scan()[0][-1]['checkpoint_sha256']}
        plan={**self.plan,'arms':arms,'fit_groups':[row['group'],'fit-other']}
        l=EvalLedger(self.root/'actual-eval',plan,sha(canonical(plan)),create=True)
        def invoke(arm,ck,ids):
            c=Candidate(WindowAdapter,a.state_dict(),axis='control' if arm=='control' else 'depth',visits=2 if arm=='control' else 3)
            c.load_state_dict(torch.load(io.BytesIO(ck),weights_only=True)['adapter'],strict=True);c.eval()
            p=generate(m,c,decode,(15,18),ids,n_predict=3,eos=0,context_limit=16,width=8,vocab=17)
            return {**p,'text':' '.join(map(str,p['tokens']))}
        results=[l.run_next(training,self.rows,invoke,lambda p,r:0.) for _ in range(8)]
        self.assertEqual(len(results),8);self.assertTrue(all(r['decisions']>=1 and r['routed_expert_calls']>0 for r in results))
        self.assertEqual(len(l.scan()[0]),8)

    def test_incomplete_training_and_row_drift(self):
        with self.assertRaises(ValueError):self.run_next(training={'control':self.training['control']})
        self.rows['1']['ids'][0]=99
        with self.assertRaises(ValueError):self.run_next()
        self.assertEqual(self.l.scan()[0],[])
    def test_consumed_failure(self):
        def fail(*args):raise RuntimeError('generation failed')
        with self.assertRaises(RuntimeError):self.run_next(generate=fail)
        with self.assertRaisesRegex(ValueError,'HOLD'):self.run_next()
    def test_private_tamper(self):
        self.run_next();(self.root/'eval'/'0001'/'private.json').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'receipt binding'):self.l.scan()
    def test_role_overlap_and_plan_pin(self):
        bad={**self.plan,'fit_groups':['1']}
        with self.assertRaisesRegex(ValueError,'overlap'):EvalLedger(self.root/'bad',bad,sha(canonical(bad)),create=True)
        with self.assertRaisesRegex(ValueError,'plan digest'):EvalLedger(self.root/'bad',self.plan,'0'*64,create=True)

if __name__=='__main__':unittest.main()
