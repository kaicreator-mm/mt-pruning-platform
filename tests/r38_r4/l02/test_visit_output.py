import unittest
import torch
from output_adapter import matched_pair
from visit_output import OutputBoundary, VisitPolicy

class Tests(unittest.TestCase):
    def setUp(self):
        self.a,self.b=matched_pair(16,4,7)
        self.h=torch.randn(1,5,16); self.o=torch.randn_like(self.h)
    def test_zero_and_visit(self):
        x=OutputBoundary(self.a,VisitPolicy(23,0)); x.begin()
        self.assertTrue(torch.equal(x.residual(self.h,self.o,layer=23,visit=0),self.h+self.o));x.finish()
    def test_only_selected_projection(self):
        with torch.no_grad(): self.a.up.weight.fill_(1)
        x=OutputBoundary(self.a,VisitPolicy(23,0))
        self.assertTrue(torch.equal(x.residual(self.h,self.o,layer=22,visit=0),self.h+self.o))
        self.assertTrue(torch.equal(x.residual(self.h,self.o,layer=23,visit=1),self.h+self.o))
        self.assertTrue(torch.equal(x.residual(self.h,self.o,layer=23,visit=0),self.h+self.a(self.o)));x.finish()
    def test_duplicate_missing(self):
        x=OutputBoundary(self.a,VisitPolicy(23,0));self.assertRaises(ValueError,x.finish)
        x.residual(self.h,self.o,layer=23,visit=0)
        self.assertRaises(ValueError,x.residual,self.h,self.o,layer=23,visit=0)
    def test_disabled(self):
        x=OutputBoundary(self.a,VisitPolicy(23,0));x.residual(self.h,self.o,layer=23,visit=0,enabled=False);x.finish(enabled=False)
    def test_geometry(self):
        x=OutputBoundary(self.a,VisitPolicy(23,0));self.assertRaises(ValueError,x.residual,self.h,self.o[:,:2],layer=23,visit=0)
    def test_request_reset(self):
        x=OutputBoundary(self.a,VisitPolicy(23,0))
        for _ in range(2):
            x.begin();x.residual(self.h,self.o,layer=23,visit=0);x.finish()
if __name__=='__main__':unittest.main()
