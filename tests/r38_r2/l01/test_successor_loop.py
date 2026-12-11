import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from successor_boundary import canonical, digest, DEADLINE
from successor_journal import Journal
from successor_loop import run_remaining


def fixture():
    return {'rows':[dict(index=i,lease_groups=[dict(start_decision=0,end_decision_exclusive=16,segments=1),
        dict(start_decision=16,end_decision_exclusive=640,segments=39)]) for i in range(1,193)]}


class Backend:
    def __init__(self):
        self.calls=[];self.requests=[];self.guards=[];self.final=None
        self.fail=None;self.drift=False;self.partial=False;self.bad=False
    def authority(self,pin):return 'b'*64 if self.drift else 'a'*64
    def guard(self,state,row,gi):self.guards.append((row['index'],gi))
    def open_request(self,row,*,imported):self.requests.append((row['index'],imported))
    def execute_reconciled(self,row,gi,group,slot,attempt):
        i=row['index'];self.calls.append((i,gi,slot))
        if slot==self.fail:raise RuntimeError('fixture worker failed')
        terminal=not(self.partial and i==66 and gi==0)
        return dict(index=i,slot=slot,group_index=gi,attempt_sha=attempt,terminal=terminal,
            segments=1,decisions=16 if not terminal and not self.bad else 3,
            seal_sha='c'*64,release_sha='d'*64)
    def final_reconcile(self,state):self.final=state


class Tests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup)
        with patch('successor_journal.metadata'):
            self.j=Journal(Path(tmp.name)/'v4',b'fixture',{'index':66},admission_sha='a'*64)
        self.p=fixture();self.pin=digest(canonical(self.p));self.b=Backend()
    def run_loop(self):return run_remaining(self.j,self.p,plan_pin=self.pin,backend=self.b,elapsed=lambda:30890,now=lambda:DEADLINE-20000)
    def test_complete_127(self):
        s=self.run_loop()
        self.assertEqual((s.completed,s.reserved_requests,s.leases,s.segments,s.decisions),(192,193,193,397,4271))
        self.assertEqual(self.b.calls,[(i,0,i+1) for i in range(66,193)])
        self.assertEqual(self.b.requests,[(i,i==66) for i in range(66,193)])
        self.assertEqual(self.b.final,s)
    def test_partial_same_request(self):
        self.b.partial=True;s=self.run_loop()
        self.assertEqual(self.b.calls[:3],[(66,0,67),(66,1,68),(67,0,69)])
        self.assertEqual((s.completed,s.reserved_requests,s.leases),(192,193,194))
    def test_worker_failure_no_repeat(self):
        self.b.fail=68
        with self.assertRaises(RuntimeError):self.run_loop()
        self.assertEqual(self.b.calls,[(66,0,67),(67,0,68)])
        self.assertTrue(self.j.poisoned);self.assertIsNone(self.b.final)
        self.assertEqual(self.j.state.completed,66)
        self.assertTrue((self.j.root/'068.attempt.json').exists())
        self.assertFalse((self.j.root/'068.sealed.json').exists())
        with self.assertRaises(ValueError):self.run_loop()
    def test_partial_incomplete(self):
        self.b.partial=True;self.b.bad=True
        with self.assertRaises(ValueError):self.run_loop()
        self.assertEqual(self.b.calls,[(66,0,67)])
        self.assertTrue(self.j.poisoned)
    def test_authority_drift_before_open(self):
        self.b.drift=True
        with self.assertRaises(ValueError):self.run_loop()
        self.assertEqual(self.b.requests,[]);self.assertEqual(self.b.calls,[])
    def test_plan_drift(self):
        self.p['rows'][65]['index']=65
        with self.assertRaises(ValueError):self.run_loop()
        self.assertEqual(self.b.calls,[])
    def test_group_partition(self):
        self.p['rows'][65]['lease_groups'][1]['start_decision']=0
        self.pin=digest(canonical(self.p))
        with self.assertRaises(ValueError):self.run_loop()
        self.assertEqual(self.b.calls,[])
    def test_wall_reserve(self):
        with self.assertRaises(ValueError):run_remaining(self.j,self.p,plan_pin=self.pin,backend=self.b,elapsed=lambda:604800-100,now=lambda:DEADLINE-20000)
        self.assertEqual(self.b.calls,[])

if __name__=='__main__':unittest.main()
