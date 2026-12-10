import copy, unittest
import torch
from torch import nn
from matched_step import matched_step


def fixture():
    model=nn.Linear(3,3,bias=False); model.requires_grad_(False)
    adapter=nn.Linear(3,3,bias=False)
    rows=[dict(group=str(i),role='fit',direction=d,x=torch.tensor([[1.,2.,float(i+1)]])) for i,d in enumerate(('zh-my','my-zh','zh-my','my-zh'))]
    return model,adapter,rows


def loss(m,a,r):
    return (a(m(r['x']))-.2).square().mean()


class Tests(unittest.TestCase):
    def test_update_matches_reference(self):
        m,a,rows=fixture();b=copy.deepcopy(a); opt=torch.optim.AdamW(a.parameters(),lr=.001); ref=torch.optim.AdamW(b.parameters(),lr=.001)
        base=m.weight.detach().clone(); out=matched_step(m,a,opt,rows,loss)
        torch.stack([loss(m,b,r) for r in rows]).mean().backward();torch.nn.utils.clip_grad_norm_(b.parameters(),1.);ref.step()
        torch.testing.assert_close(a.weight,b.weight,atol=1e-7,rtol=1e-6)
        self.assertTrue(torch.equal(base,m.weight));self.assertEqual(out['groups'],4);self.assertEqual(int(opt.state[a.weight]['step']),1)
    def test_reject_roles_balance_duplicates(self):
        m,a,rows=fixture();o=torch.optim.SGD(a.parameters(),lr=.01)
        for bad in ([{**rows[0],'role':'selection'},*rows[1:]],rows[:3],[rows[0],rows[1],rows[0],rows[3]]):
            with self.assertRaises(ValueError):matched_step(m,a,o,bad,loss)
    def test_optimizer_and_freeze(self):
        m,a,rows=fixture();o=torch.optim.SGD([*a.parameters(),*m.parameters()],lr=.01)
        with self.assertRaises(ValueError):matched_step(m,a,o,rows,loss)
        m.requires_grad_(True);o=torch.optim.SGD(a.parameters(),lr=.01)
        with self.assertRaises(ValueError):matched_step(m,a,o,rows,loss)
    def test_nonfinite_before_update(self):
        m,a,rows=fixture();o=torch.optim.AdamW(a.parameters(),lr=.01);before=a.weight.detach().clone()
        with self.assertRaises(ValueError):matched_step(m,a,o,rows,lambda m,a,r:loss(m,a,r)*float('nan'))
        self.assertTrue(torch.equal(a.weight,before));self.assertFalse(o.state)
    def test_opposed_directions(self):
        m,a,rows=fixture();o=torch.optim.SGD(a.parameters(),lr=.01)
        out=matched_step(m,a,o,rows,lambda m,a,r:a.weight.sum()*(1 if r['direction']=='zh-my' else -1))
        self.assertAlmostEqual(out['direction_cosine'],-1.);self.assertEqual(out['preclip_grad_norm'],0.)

if __name__=='__main__':unittest.main()
