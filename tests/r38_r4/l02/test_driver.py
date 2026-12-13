import hashlib,json,tempfile,unittest
from pathlib import Path
import torch
from torch import nn
from driver import run,TRAINABLE

class Adapter(nn.Module):
    def __init__(self):
        super().__init__();self.down=nn.Linear(8,2,bias=False);self.up=nn.Linear(2,8,bias=False);nn.init.zeros_(self.up.weight)
    def forward(self,x):return x+self.up(self.down(x))
class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9);self.emb=nn.Embedding(16,8).requires_grad_(False);self.head=nn.Linear(8,16).requires_grad_(False)
        a,b=Adapter(),Adapter();b.load_state_dict(a.state_dict());self.adapters=dict(zip(TRAINABLE,(a,b)))
        self.rows={};i=0
        for k,n in [('train',6),('probe',2),('generation',1)]:
            self.rows[k]=[]
            for d in ('my-zh','zh-my'):
                for _ in range(n):
                    i+=1;self.rows[k].append(dict(ids=[1,2,3,4,5,6],start=3,direction=d,group=str(i),token_record_sha256=str(i)))
        self.pin=self.frozen();self.tmp=tempfile.TemporaryDirectory();self.out=Path(self.tmp.name)/'run'
    def tearDown(self):self.tmp.cleanup()
    def frozen(self):return hashlib.sha256(b''.join(p.detach().numpy().tobytes() for m in (self.emb,self.head) for p in m.parameters())).hexdigest()
    def hidden(self,arm,a,ids,training):
        x=self.emb(ids).unsqueeze(0)
        if 'REPEAT' in arm and arm!='NONREPEAT_ADAPTER':x=x*.95
        return a(x) if a is not None else x
    def run_it(self,**kw):
        cfg=dict(guard=lambda:None,frozen_identity=self.frozen,expected_frozen=self.pin,eos=0,cap=2);cfg.update(kw)
        return run(self.out,self.rows,self.adapters,self.hidden,self.head,lambda r,new:{'toy_score':len(new)},**cfg)
    def test_end_to_end(self):
        q=self.run_it();self.assertEqual(q['totals'],dict(update_attempts=24,confirmed_updates=24,generation_attempts=8,scored_generations=8));self.assertEqual(len(list(self.out.glob('*/*.pt'))),6);self.assertEqual(self.frozen(),self.pin);self.assertFalse(q['promotion_eligible'])
        for arm in TRAINABLE:self.assertNotEqual(float(self.adapters[arm].up.weight.norm().detach()),0)
    def test_role_overlap(self):
        self.rows['probe'][0]['group']=self.rows['train'][0]['group'];self.assertRaises(ValueError,self.run_it);self.assertFalse(self.out.exists())
    def test_nonmatched(self):
        with torch.no_grad():self.adapters[TRAINABLE[1]].down.weight.add_(1)
        self.assertRaises(ValueError,self.run_it)
    def test_no_replay(self):
        self.out.mkdir();self.assertRaises(FileExistsError,self.run_it)
    def test_failed_terminal(self):
        original=self.hidden
        def hidden(arm,a,ids,training):
            if training:raise RuntimeError('fixture failure')
            return original(arm,a,ids,training)
        self.hidden=hidden;self.assertRaises(RuntimeError,self.run_it);q=json.loads((self.out/'terminal.json').read_text());self.assertEqual(q['status'],'FAILED_NO_REPLAY');self.assertEqual(q['totals']['update_attempts'],1);self.assertEqual(q['totals']['confirmed_updates'],0)
if __name__=='__main__':unittest.main()
