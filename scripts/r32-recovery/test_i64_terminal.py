import unittest
import numpy as np
from i64_export import preserve_zero_delta,validate_steps
from i64_eval import verify_request
class Test(unittest.TestCase):
 def fixture(self):
  rows=[];schedule=[];terms=[]
  for s in range(1,19):
   r=[dict(id=f'{s}-{i}',direction=('zh-my' if i%2==0 else 'my-zh'),role=('replay' if i==3 else 'fit'),response_start=2,input_ids=[1,2,3]) for i in range(4)];rows+=r
   schedule.append(dict(step=s,ids=[x['id'] for x in r],weights=[.25]*4))
   terms.append(dict(step=s,grad_norm=1.,rows=[dict(id=x['id'],direction=x['direction'],role=x['role'],prompt_tokens=2,target_tokens=1,nll=.5,weight=.25) for x in r]))
  return dict(rows=rows,schedule=schedule),terms
 def test_valid(self):validate_steps(*self.fixture())
 def test_incomplete(self):
  p,t=self.fixture()
  with self.assertRaises(AssertionError):validate_steps(p,t[:-1])
 def test_wrong_token(self):
  p,t=self.fixture();t[0]['rows'][0]['target_tokens']=2
  with self.assertRaises(AssertionError):validate_steps(p,t)
 def test_wrong_weight(self):
  p,t=self.fixture();t[0]['rows'][0]['weight']=.5
  with self.assertRaises(AssertionError):validate_steps(p,t)
 def test_request(self):
  a=dict(prompt=[1,2],temperature=0,top_k=1);verify_request(a,a,[1,2])
  with self.assertRaises(AssertionError):verify_request(dict(a,top_k=2),a,[1,2])
 def test_signed_zero(self):
  w=np.array([-0.,1.,2.],dtype=np.float16);z=np.array([0.,1.,3.],dtype=np.float16);zero=np.array([0.,1.,2.],dtype=np.float16)
  out,n,k=preserve_zero_delta(w,zero,z,np.array([0.,0.,1.],dtype=np.float32))
  self.assertEqual((n,k),(1,2));self.assertEqual(out.view(np.uint16)[0],0x8000);self.assertEqual(out[2],3)
 def test_nonzero_discrepancy(self):
  w=np.array([1.],dtype=np.float16)
  with self.assertRaises(AssertionError):preserve_zero_delta(w,np.array([2.],dtype=np.float16),w,np.array([0.],dtype=np.float32))
 def test_all_zero(self):
  w=np.array([-0.,0.,-1.,1.],dtype=np.float16);zero=w+np.zeros_like(w)
  z,n,k=preserve_zero_delta(w,zero,zero,np.zeros(4,dtype=np.float32));self.assertEqual(z.tobytes(),w.tobytes());self.assertEqual(k,4)
if __name__=='__main__':unittest.main()
