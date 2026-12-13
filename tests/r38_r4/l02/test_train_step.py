import hashlib,unittest,torch
from torch import nn
from train_step import step

class Adapter(nn.Module):
    def __init__(self):
        super().__init__();self.down=nn.Linear(8,2,bias=False);self.up=nn.Linear(2,8,bias=False);nn.init.zeros_(self.up.weight)
    def forward(self,x):return x+self.up(self.down(x))
class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42);self.a=Adapter();self.emb=nn.Embedding(16,8).requires_grad_(False);self.head=nn.Linear(8,16).requires_grad_(False)
        self.ids=torch.arange(8);self.opt=torch.optim.SGD(self.a.parameters(),lr=.1);self.pin=self.frozen()
    def frozen(self):return hashlib.sha256(b''.join(p.detach().numpy().tobytes() for m in (self.emb,self.head) for p in m.parameters())).hexdigest()
    def run_step(self,**kwargs):
        x=dict(guard=lambda:None,frozen_identity=self.frozen,expected_frozen=self.pin);x.update(kwargs)
        return step(self.a,self.opt,lambda ids:self.a(self.emb(ids).unsqueeze(0)),self.head,self.ids,3,**x)
    def test_zero_init_gradients(self):
        p=self.run_step();self.assertEqual(p['gradient_norms']['down.weight'],0);self.assertGreater(p['gradient_norms']['up.weight'],0);self.assertEqual(self.pin,self.frozen())
    def test_real_updates(self):
        vals=[self.run_step()['loss'] for _ in range(4)];self.assertLess(vals[-1],vals[0]);self.assertEqual(self.pin,self.frozen());self.assertTrue(all(p.grad is None for p in self.head.parameters()))
    def test_wrong_optimizer(self):
        self.opt=torch.optim.SGD([self.a.up.weight],lr=.1);self.assertRaises(ValueError,self.run_step)
    def test_guard_before_update(self):
        before=self.a.up.weight.detach().clone();calls=[]
        def guard():
            calls.append(1)
            if len(calls)==2:raise RuntimeError('test guard')
        self.assertRaises(RuntimeError,self.run_step,guard=guard);self.assertTrue(torch.equal(before,self.a.up.weight))
    def test_frozen_drift(self):
        self.assertRaises(RuntimeError,self.run_step,expected_frozen='wrong')
    def test_zero_gradient(self):
        with torch.no_grad():self.a.down.weight.zero_()
        self.assertRaises(ValueError,self.run_step)
if __name__=='__main__':unittest.main()
