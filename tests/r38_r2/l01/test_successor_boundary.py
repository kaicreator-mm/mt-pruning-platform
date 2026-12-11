import unittest
from dataclasses import replace
from successor_boundary import Boundary, metadata, digest, canonical, DEADLINE

class Tests(unittest.TestCase):
    def setUp(self):
        self.b=Boundary()
        self.args=dict(index=66,slot=67,planned_segments=4,planned_decisions=64,current_request_decisions=0,elapsed=30890,now=DEADLINE-3600)
    def test_import_no_double_reservation(self):
        b=self.b.reserve(**self.args)
        self.assertEqual((b.reserved_requests,b.leases),(67,67))
        c=b.record(planned_segments=4,planned_decisions=64,segments=3,decisions=40,terminal=True)
        self.assertEqual((c.completed,c.segments,c.decisions),(66,273,3930))
        args=self.args|dict(index=67,slot=68)
        self.assertEqual(c.reserve(**args).reserved_requests,68)
    def test_partial_same_request(self):
        b=self.b.reserve(**self.args).record(planned_segments=4,planned_decisions=64,segments=4,decisions=64,terminal=False)
        c=b.reserve(**(self.args|dict(slot=68,current_request_decisions=64)))
        self.assertEqual((c.completed,c.reserved_requests,c.leases),(65,67,68))
    def test_bad_entry(self):
        for change in [dict(index=65),dict(slot=66),dict(now=DEADLINE),dict(elapsed=604800),dict(elapsed=0),dict(planned_decisions=65),dict(current_request_decisions=600),dict(planned_segments=0)]:
            with self.subTest(change=change),self.assertRaises(ValueError):self.b.reserve(**(self.args|change))
    def test_budget_exhaustion(self):
        for b in [replace(self.b,segments=7678),replace(self.b,decisions=122850),replace(self.b,leases=258)]:
            with self.subTest(b=b),self.assertRaises(ValueError):b.reserve(**(self.args|dict(slot=b.leases+1)))
    def test_record_rejects_overrun_and_missing_reservation(self):
        for b,s,d in [(self.b,1,1),(self.b.reserve(**self.args),5,64),(self.b.reserve(**self.args),2,33)]:
            with self.subTest(b=b,s=s,d=d),self.assertRaises(ValueError):b.record(planned_segments=4,planned_decisions=64,segments=s,decisions=d,terminal=True)
    def test_pending_binding(self):
        b=self.b.reserve(**self.args)
        with self.assertRaises(ValueError):b.reserve(**(self.args|dict(slot=68)))
        with self.assertRaises(ValueError):b.record(planned_segments=3,planned_decisions=48,segments=2,decisions=30,terminal=True)
        c=b.record(planned_segments=4,planned_decisions=64,segments=4,decisions=64,terminal=False)
        with self.assertRaises(ValueError):c.record(planned_segments=4,planned_decisions=64,segments=1,decisions=1,terminal=True)
        with self.assertRaises(ValueError):c.reserve(**(self.args|dict(slot=68)))
    def test_metadata_exact_bytes(self):
        i={'index':66,'test':'synthetic'}
        raw=canonical(dict(identity=i,limit=640,eos=120025,vocab=120832,max_segment=16))
        kw=dict(byte_pin=digest(raw),identity_pin=digest(canonical(i)))
        self.assertEqual(metadata(raw,i,**kw),raw)
        for bad,identity in [(raw+b' ',i),(raw,dict(index=65,test='synthetic'))]:
            with self.assertRaises(ValueError):metadata(bad,identity,**kw)
        with self.assertRaises(ValueError):metadata(raw,i)

if __name__=='__main__':unittest.main()
