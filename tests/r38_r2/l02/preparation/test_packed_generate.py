import unittest
import torch
from matched_loop import WindowAdapter,window_forward
from candidate_forward import Candidate
from test_packed_loss import setup,decode
from packed_generate import generate


def original(m,a,ids,n,eos):
    out=[];calls=0
    with torch.no_grad():
        for _ in range(n):
            prefix=ids+out;x=torch.tensor([prefix]);obs={}
            y=window_forward(m,m.emb[x],a,dict(window=(15,18),mode='sequential_shared_block'),observe=obs)
            token=int(m.logits(y[:,-1:]).argmax(-1).item());calls+=obs['routed_expert_calls_per_token']*len(prefix)
            if token==eos:return out,'EOS',calls
            out.append(token)
    return out,'LENGTH',calls


def fixture():
    m,a,c,row=setup();m.eval();c.eval()
    return m,a,c,row['ids']


def run(m,c,ids,**kw):
    args=dict(n_predict=4,eos=0,context_limit=16,width=8,vocab=17);args.update(kw)
    return generate(m,c,decode,(15,18),ids,**args)


class Tests(unittest.TestCase):
    def test_exact_l01_control(self):
        m,a,c,ids=fixture()
        for eos in (0,1,2):
            out=run(m,c,ids,eos=eos);expected=original(m,a,ids,4,eos)
            self.assertEqual((out['tokens'],out['stop'],out['routed_expert_calls']),expected)
            self.assertEqual(out['decisions'],len(out['tokens'])+int(out['stop']=='EOS'))
    def test_eos_and_length(self):
        m,a,c,ids=fixture();checks=[]
        m.logits=lambda x: torch.zeros(1,1,17)
        out=run(m,c,ids,check_resource=lambda:checks.append(1));self.assertEqual(out,dict(tokens=[],stop='EOS',decisions=1,routed_expert_calls=408*len(ids)));self.assertEqual(len(checks),1)
        out=run(m,c,ids,eos=1);self.assertEqual(out['tokens'],[0]*4);self.assertEqual(out['stop'],'LENGTH');self.assertEqual(out['routed_expert_calls'],408*sum(len(ids)+i for i in range(4)))
    def test_depth_and_resource_failure(self):
        m,a,c,ids=fixture();c=Candidate(WindowAdapter,a.state_dict(),axis='depth',visits=3).eval()
        m.logits=lambda x: torch.zeros(1,1,17)
        out=run(m,c,ids);self.assertEqual(out['routed_expert_calls'],440*len(ids))
        def fail():raise RuntimeError('resource gate')
        with self.assertRaisesRegex(RuntimeError,'resource gate'):run(m,c,ids,check_resource=fail)
    def test_invalid_budget_and_logits(self):
        m,a,c,ids=fixture()
        for change in ({'n_predict':0},{'context_limit':5},{'eos':17}):
            with self.assertRaises(ValueError):run(m,c,ids,**change)
        with self.assertRaises(ValueError):run(m,c,[17])
        c.train()
        with self.assertRaises(ValueError):run(m,c,ids)
        c.eval();m.logits=lambda x:torch.full((1,1,17),float('nan'))
        with self.assertRaises(ValueError):run(m,c,ids)

if __name__=='__main__':unittest.main()
