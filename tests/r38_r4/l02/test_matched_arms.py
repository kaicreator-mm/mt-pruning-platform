import unittest
from matched_arms import schedule,execute,ARMS
class Param:
    requires_grad=True
class Block:
    def __init__(self,i):self.i=i;self.o=object();self.params=[]
    def __call__(self,x):return x+[(self.i,'base')]
    def parameters(self):return self.params
class Wrapped:
    adapter=object();projection=object()
def adapt(block,x,a):return x+[(block.i,'adapted')]
class Tests(unittest.TestCase):
    def setUp(self):self.bs=[Block(i) for i in range(48)];self.a=object()
    def test_counts(self):
        for arm,n,k in zip(ARMS,(48,49,48,49),(0,0,1,1)):
            s=schedule(arm,23);self.assertEqual(len(s),n);self.assertEqual(sum(v.adapted for v in s),k)
    def test_repeat_second_only(self):
        s=schedule('REPEAT_ADAPTER',23);self.assertEqual([(v.visit,v.adapted) for v in s if v.layer==23],[(0,False),(1,True)])
    def test_nonrepeat_first_only(self):
        s=schedule('NONREPEAT_ADAPTER',23);self.assertEqual([(v.visit,v.adapted) for v in s if v.layer==23],[(0,True)])
    def test_actual_call_order(self):
        x=execute(self.bs,[],'REPEAT_ADAPTER',23,self.a,adapted_forward=adapt)
        self.assertEqual(x[23:25],[(23,'base'),(23,'adapted')]);self.assertEqual(sum(k=='adapted' for _,k in x),1)
    def test_baseline_and_bare(self):
        for arm,n in [('BASE',48),('BARE_REPEAT',49)]:
            x=execute(self.bs,[],arm,23);self.assertEqual(len(x),n);self.assertTrue(all(k=='base' for _,k in x))
    def test_replay_bound_closures(self):
        stored=[]
        def replay(f,x):
            stored.append((f,x));return f(x)
        execute(self.bs,[],'REPEAT_ADAPTER',23,self.a,adapted_forward=adapt,replay=replay)
        self.assertEqual([f(x)[-1] for f,x in stored[23:25]],[(23,'base'),(23,'adapted')])
    def test_reject_wrapped(self):
        self.bs[23].o=Wrapped();self.assertRaises(ValueError,execute,self.bs,[],'BASE',23)
    def test_reject_trainable_base(self):
        self.bs[3].params=[Param()];self.assertRaises(ValueError,execute,self.bs,[],'BASE',23)
    def test_reject_alias(self):
        self.bs[1]=self.bs[0];self.assertRaises(ValueError,execute,self.bs,[],'BASE',23)
    def test_adapter_mismatch(self):
        self.assertRaises(ValueError,execute,self.bs,[],'BASE',23,self.a)
        self.assertRaises(ValueError,execute,self.bs,[],'REPEAT_ADAPTER',23)
if __name__=='__main__':unittest.main()
