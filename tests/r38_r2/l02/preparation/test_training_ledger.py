import copy
from pathlib import Path
import tempfile
import unittest
import torch
from training_ledger import TrainingLedger


class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)/'run'
        self.binding={'plan':'p','arm':'a'};self.schedule=['a'*64,'b'*64]
        self.l=TrainingLedger(self.root,self.binding,self.schedule,create=True)
        self.a=torch.nn.Linear(3,2);self.o=torch.optim.AdamW(self.a.parameters(),lr=.01)
    def tearDown(self): self.tmp.cleanup()
    def update(self,a,o):
        o.zero_grad();a(torch.randn(1,3)).square().mean().backward();o.step()
    def complete(self):
        i=self.l.reserve();self.update(self.a,self.o);self.l.finish(i,self.a,self.o,{'loss':1.});return i
    def test_resume_exact(self):
        self.complete();b=copy.deepcopy(self.a);o=torch.optim.AdamW(b.parameters(),lr=.01)
        self.update(self.a,self.o)
        r=TrainingLedger(self.root,self.binding,self.schedule);self.assertEqual(r.restore(b,o),1)
        self.update(b,o);self.assertTrue(all(torch.equal(x,y) for x,y in zip(self.a.parameters(),b.parameters())))
        self.assertEqual(r.reserve(),2);r.finish(2,b,o,{'loss':2.});self.assertEqual(len(r.scan()[0]),2)
        with self.assertRaises(ValueError):r.reserve()
    def test_consumed_partial(self):
        self.l.reserve()
        with self.assertRaisesRegex(ValueError,'HOLD'):self.l.reserve()
        with self.assertRaisesRegex(ValueError,'HOLD'):self.l.restore(self.a,self.o)
    def test_tampered_checkpoint(self):
        self.complete();(self.root/'0001'/'checkpoint.pt').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'result binding'):self.l.scan()
    def test_identity_and_gap(self):
        with self.assertRaises(ValueError):TrainingLedger(self.root,{'arm':'b'},self.schedule)
        (self.root/'0002').mkdir()
        with self.assertRaisesRegex(ValueError,'noncontiguous'):self.l.scan()
    def test_duplicate_finish(self):
        self.complete()
        with self.assertRaises(ValueError):self.l.finish(1,self.a,self.o,{})

if __name__=='__main__':unittest.main()
