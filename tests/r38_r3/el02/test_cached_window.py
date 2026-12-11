import unittest
import torch
from loop_window import LoopWindow
from matched_loop import WindowAdapter
from test_bridge_window import Model
from cached_window import CachedWindow

class Tests(unittest.TestCase):
    def setup_window(self,w,axis='combined',dtype=torch.float32):
        torch.manual_seed(9);m=Model(w);a=LoopWindow(w,axis);bridge=WindowAdapter();bridge.b.data.fill_(.2)
        for layer in a.adapters.values():
            if layer.attention is not None:layer.attention.deltas['k'].B.data.fill_(.001);layer.attention.deltas['v'].B.data.fill_(.001)
            if layer.router is not None:layer.router.B.data.fill_(.001)
        if dtype==torch.float16:
            for l in range(w[0],w[1]+1):
                b=m.blocks[l]
                for name in ('q','k','v','o'):getattr(b,name).to(dtype=dtype)
        x=torch.randn(1,5,2048).to(dtype)*.1
        return m,a,bridge,x
    def full(self,m,a,b,x,repeat=True,specialize=True):
        # Only the loop window, no outside layers or final normalization.
        def visit(t,j):
            for l in range(a.window[0],a.window[1]+1):t=a.adapters[str(l)](m.blocks[l],t,visit=j,enabled=specialize)
            return t
        u=visit(x,0);return b.branch(x,u,visit,'sequential_shared_block',repeat)[0]
    def test_chunk_and_token_parity(self):
        for w,axis in (((3,3),'combined'),((15,18),'router')):
            m,a,b,x=self.setup_window(w,axis);c=CachedWindow(a,m,b,max_tokens=5)
            expected=self.full(m,a,b,x);actual=torch.cat([c.append(x[:,:2])]+[c.append(x[:,i:i+1]) for i in range(2,5)],1)
            torch.testing.assert_close(actual,expected,atol=3e-4,rtol=3e-4)
            self.assertEqual(c.position,5);self.assertEqual(len(c.kv),2*(w[1]-w[0]+1));self.assertTrue(all(k.shape==(1,4,5,128) for k,v in c.kv.values()))
            self.assertFalse(torch.equal(c.kv[(w[0],0)][0],c.kv[(w[0],1)][0]))
    def test_fp16_and_disabled_policy(self):
        m,a,b,x=self.setup_window((3,3),dtype=torch.float16)
        for repeat,specialize in ((True,True),(True,False),(False,False)):
            c=CachedWindow(a,m,b,max_tokens=5,repeat=repeat,specialize=specialize);y=torch.cat([c.append(x[:,:3]),c.append(x[:,3:])],1)
            torch.testing.assert_close(y,self.full(m,a,b,x,repeat,specialize),atol=.008,rtol=.008)
            self.assertEqual(len(c.kv),2 if repeat else 1)
    def test_rewind_reset_and_drift(self):
        m,a,b,x=self.setup_window((3,3));c=CachedWindow(a,m,b,max_tokens=5);c.append(x);c.rewind(2)
        self.assertEqual(c.position,2);self.assertTrue(all(k.shape[2]==2 for k,v in c.kv.values()));new=x[:,2:]*.5
        torch.testing.assert_close(c.append(new),self.full(m,a,b,torch.cat([x[:,:2],new],1))[:,2:],atol=3e-4,rtol=3e-4)
        with torch.no_grad():a.adapters['3'].router.B.add_(.001)
        with self.assertRaisesRegex(ValueError,'binding drift'):c.rewind(2)
        c.reset();self.assertEqual(c.kv,{});torch.testing.assert_close(c.append(x),self.full(m,a,b,x),atol=3e-4,rtol=3e-4)
    def test_atomic_failure(self):
        m,a,b,x=self.setup_window((3,3));c=CachedWindow(a,m,b,max_tokens=5);c.append(x[:,:2]);old=c.kv;pos=c.position
        with self.assertRaises(ValueError):c.append(torch.full_like(x[:,:1],float('nan')))
        with self.assertRaises(ValueError):c.append(x)
        def fail(*args,**kwargs):raise RuntimeError('injected second visit failure')
        layer=a.adapters['3'].router;original=layer.forward;layer.forward=fail
        try:
            with self.assertRaisesRegex(RuntimeError,'injected'):c.append(x[:,2:3])
        finally:layer.forward=original
        self.assertIs(c.kv,old);self.assertEqual(c.position,pos);c.append(x[:,2:]);self.assertEqual(c.position,5)

if __name__=='__main__':unittest.main()
