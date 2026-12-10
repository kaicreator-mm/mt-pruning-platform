import tempfile
from pathlib import Path
import unittest
import torch
from torch import nn
from matched_loop import WindowAdapter
from test_execution_manifest import fixture
from execution_manifest import compile_manifest
from execution_session import ExecutionSession
from training_ledger import canonical,sha

class Block(nn.Module):
    def forward(self,x):return x*1.001+0.001

class Model(nn.Module):
    def __init__(self):
        super().__init__();self.blocks=nn.ModuleList(Block() for _ in range(48));self.norm=nn.Identity()
        self.register_buffer('emb',torch.randn(17,2048));self.register_buffer('head',torch.randn(17,2048)*.01);self.emb_kind='fixture'
    def logits(self,x):return x@self.head.T

class Tests(unittest.TestCase):
    def setUp(self):
        self.t=tempfile.TemporaryDirectory();self.addCleanup(self.t.cleanup);self.root=Path(self.t.name)
        torch.manual_seed(7);a=WindowAdapter();self.model=Model();self.ck=self.root/'22.pt'
        with torch.no_grad():a.g.fill_(.1);a.b.fill_(.2)
        torch.save(dict(plan_sha256='a'*64,arm='L15_18_LOOP',update=22,adapter=a.state_dict()),self.ck)
        r,_,p,self.fit,self.schedules,self.ev=fixture();r['baseline']['checkpoint_sha256']=sha(self.ck.read_bytes());p['checkpoint_sha256']=r['baseline']['checkpoint_sha256'];p['receipt_sha256']=sha(canonical(r))
        self.m=compile_manifest(r,p['receipt_sha256'],p,self.fit,self.schedules,self.ev)
        self.s=dict(predecessor_plan_sha256='a'*64,model_sha256='b'*64,lr=.001,seed=42,vocab=17,n_predict=2,eos=0,context_limit=16)
        self.checks=0
    def check(self):self.checks+=1
    def session(self,create=False,settings=None):
        s=self.s if settings is None else settings
        return ExecutionSession(self.root/'run',self.m,sha(canonical(self.m)),s,sha(canonical(s)),self.ck,self.model,WindowAdapter,lambda x,k:x,lambda ts:' '.join(map(str,ts)),create=create)
    def test_complete_session_and_reopen(self):
        x=self.session(True)
        for a in self.m['arms']:self.assertEqual(x.train(a,self.schedules,self.fit,updates=1,check_resource=self.check)['end'],1)
        x=self.session();out=[x.evaluate_next(self.ev,lambda h,r:0.,check_resource=self.check) for _ in range(8)]
        self.assertEqual(len(out),8);self.assertEqual(len({(r['arm'],r['group']) for r in out}),8);self.assertTrue(all(r['routed_expert_calls']>0 for r in out));self.assertGreater(self.checks,8)
        with self.assertRaises(ValueError):x.evaluate_next(self.ev,lambda h,r:0.,check_resource=self.check)
    def test_settings_drift(self):
        self.session(True)
        with self.assertRaisesRegex(ValueError,'session identity'):self.session(settings={**self.s,'lr':.01})
    def test_resource_failure_before_attempt(self):
        x=self.session(True);a=next(iter(self.m['arms']))
        def stop():raise RuntimeError('resource denied')
        with self.assertRaises(RuntimeError):x.train(a,self.schedules,self.fit,updates=1,check_resource=stop)
        self.assertFalse((x.root/a).exists())
    def test_evaluation_requires_all_arms(self):
        x=self.session(True);a=next(iter(self.m['arms']));x.train(a,self.schedules,self.fit,updates=1,check_resource=self.check)
        with self.assertRaises(FileNotFoundError):x.evaluate_next(self.ev,lambda h,r:0.,check_resource=self.check)
        self.assertFalse((x.root/'eval').exists())

if __name__=='__main__':unittest.main()
