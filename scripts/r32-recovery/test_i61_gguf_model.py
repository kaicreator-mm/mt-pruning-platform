import unittest,torch,numpy as np
from i61_gguf_model import Store,Dense,Norm,Bank
class Tensor:
 def __init__(self,name,shape,data,kind):
  self.name=name;self.shape=np.array(shape[::-1]);self.data=data;self.tensor_type=type('Kind',(),{'name':kind})()
class Test(unittest.TestCase):
 def test_store(self):
  a=np.arange(8,dtype=np.float16).reshape(2,4);s=Store([Tensor('w',(2,4),a,'F16')],'cpu')
  w,_=s.get('w',('F16',),(2,4));self.assertTrue(torch.equal(w,torch.from_numpy(a)));self.assertEqual(s.bytes,16)
  with self.assertRaises(AssertionError):s.get('w',('F16',),(2,4))
 def test_shape(self):
  s=Store([Tensor('w',(2,4),np.zeros((2,4),np.float16),'F16')],'cpu')
  with self.assertRaises(AssertionError):s.get('w',('F16',),(4,2))
 def test_dense(self):
  s=Store([Tensor('w',(2,4),np.ones((2,4),np.float16),'F16')],'cpu')
  m=Dense(s,'w',(2,4),True);x=torch.ones(1,4,dtype=torch.float16,requires_grad=True);y=m(x);self.assertTrue(torch.equal(y,torch.full((1,2),4.,dtype=torch.float16)));y.sum().backward();self.assertIsNotNone(m.B.grad);self.assertIsNone(m.weight.grad)
 def test_norm(self):
  s=Store([Tensor('n',(4,),np.ones(4,np.float32),'F32')],'cpu')
  m=Norm(s,'n',4);y=m(torch.ones(1,4,dtype=torch.float16));self.assertTrue(torch.equal(y,torch.ones_like(y)));self.assertEqual(m.weight.dtype,torch.float32)
if __name__=='__main__':unittest.main()
