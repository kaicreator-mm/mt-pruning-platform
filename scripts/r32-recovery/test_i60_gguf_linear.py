import unittest,torch
from i60_gguf_linear import decode,FrozenLinear
class Test(unittest.TestCase):
 def blocks(self,kind,n=3):
  torch.manual_seed(127);b=torch.randint(0,256,(n,144 if kind=='Q4_K' else 210),dtype=torch.uint8)
  h=torch.tensor([.125]*n,dtype=torch.float16).view(torch.uint8).reshape(n,2)
  if kind=='Q4_K':b[:,:2]=h;b[:,2:4]=h
  else:b[:,208:]=h
  return b
 def test_q4_simple(self):
  b=torch.zeros((1,144),dtype=torch.uint8);b[:,:2]=torch.tensor([1.],dtype=torch.float16).view(torch.uint8);b[:,4:8]=1;b[:,12:16]=1;b[:,16:]=0x21
  z=decode(b,'Q4_K',torch.float32).reshape(8,32)
  self.assertTrue(torch.equal(z[:,0],torch.tensor([1.,2.]*4)))
 def test_q6_simple(self):
  b=torch.zeros((1,210),dtype=torch.uint8);b[:,208:]=torch.tensor([1.],dtype=torch.float16).view(torch.uint8);b[:,192:208]=1
  self.assertTrue(torch.equal(decode(b,'Q6_K',torch.float32),torch.full((1,256),-32.)))
 def test_backward(self):
  for kind in ('Q4_K','Q6_K'):
   b=self.blocks(kind);m=FrozenLinear(b,kind);x=torch.randn(2,256,requires_grad=True);g=torch.randn(2,3)
   y=m(x);y.backward(g);w=decode(b,kind,torch.float32)
   self.assertTrue(torch.equal(y,x.detach()@w.T));self.assertTrue(torch.equal(x.grad,g@w));self.assertEqual(len(list(m.parameters())),0)
 def test_multiblock(self):
  for kind in ('Q4_K','Q6_K'):
   b=self.blocks(kind,6);self.assertTrue(torch.equal(decode(b.reshape(2,-1),kind,torch.float32),decode(b,kind,torch.float32).reshape(2,-1)))
 def test_no_dense_saved(self):
  b=self.blocks('Q4_K');x=torch.randn(2,256,requires_grad=True);saved=[]
  with torch.autograd.graph.saved_tensors_hooks(lambda t:(saved.append((t.dtype,t.numel())) or t),lambda t:t):
   FrozenLinear(b,'Q4_K')(x).sum().backward()
  self.assertEqual(saved,[(torch.uint8,b.numel())])
if __name__=='__main__':unittest.main()
