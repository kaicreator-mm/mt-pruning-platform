import unittest
from recovery_policy import *
def snap(**kw):
    return dict(dict(gpu_used_mib=0,gpu_compute_apps=0,mt_procs=0,mt_active_units="",locks_all_free=1,lease=None,load1=1.0,free_bytes=20*1024**3,gpu_free_mib=16145),**kw)
class Clock:
    def __init__(self):self.t=0
    def now(self):return self.t
    def sleep(self,s):self.t+=s
class Tests(unittest.TestCase):
    def wait(self,states,seconds=30):
        c=Clock();events=[];it=iter(states)
        def probe():
            x=next(it)
            if isinstance(x,Exception):raise x
            return x
        result=wait_for_resources(probe,events.append,seconds=seconds,interval=10,clock=c.now,sleep=c.sleep)
        return result,events,c.t
    def test_v6_contention_recovers(self):
        r,e,t=self.wait([snap(gpu_used_mib=329,gpu_compute_apps=1),snap()])
        self.assertEqual((r,t),("READY_FOR_GUARD",10))
        self.assertEqual(e[0]["blockers"],["gpu_used_mib","gpu_compute_apps"])
    def test_lock_contention_recovers(self):
        self.assertEqual(self.wait([snap(locks_all_free=0),snap()])[0],"READY_FOR_GUARD")
    def test_insufficient_capacity_recovers(self):
        self.assertEqual(self.wait([snap(gpu_free_mib=14999),snap()])[0],"READY_FOR_GUARD")
    def test_busy_timeout_defers(self):
        r,e,t=self.wait([snap(gpu_compute_apps=1)]*4)
        self.assertEqual((r,t),("DEFERRED_RESOURCE",30))
        self.assertEqual(e[-1]["science_spend"],0)
    def test_transient_probe(self):
        self.assertEqual(self.wait([TransientReadError("TLS timeout"),snap()])[0],"READY_FOR_GUARD")
    def test_malformed_not_admitted(self):
        for s in (snap(gpu_free_mib=None),snap(gpu_compute_apps=False),snap(load1=float("nan"))):
            with self.assertRaises(ValueError):self.wait([s])
    def test_read_retry(self):
        c=Clock();e=[];n=iter([TransientReadError("timeout"),TransientReadError("503"),123])
        def read():
            x=next(n)
            if isinstance(x,Exception):raise x
            return x
        self.assertEqual(read_with_retry(read,e.append,sleep=c.sleep),123)
        self.assertEqual(c.t,7)
    def test_nontransient_not_retried(self):
        def read():raise ValueError("bad authority")
        with self.assertRaises(ValueError):read_with_retry(read,lambda e:None)
    def test_skip_blocked(self):
        entries=[dict(task="EL04",status="READY",command=["fixture"],exact_authority_verified=True,dependency_requirements={"EL03":["POSITIVE"]}),dict(task="independent",status="READY",command=["fixture"],exact_authority_verified=True,dependency_requirements={})]
        self.assertEqual(choose_next(entries,{"EL03":"HOLD"}),"independent")
        self.assertEqual(choose_next(entries,{"EL03":"POSITIVE"}),"EL04")
    def test_unauthorized_and_unprepared(self):
        self.assertIsNone(choose_next([dict(task="EL03",status="HOLD",command=None),dict(task="EL04",status="READY",command=["x"],dependency_requirements={})],{}))
    def test_no_duplicate_write(self):
        self.assertEqual(failure_action("AMBIGUOUS_WRITE"),"RECONCILE_EXISTING_RECEIPT_NO_REPOST")
    def test_resume_requires_both(self):
        for a,b in ((False,False),(True,False),(False,True)):
            self.assertEqual(failure_action("TRAINING_INTERRUPTED",checkpoint_verified=a,resume_authorized=b),"HOLD_TASK_CONTINUE_INDEPENDENT_WORK")
        self.assertEqual(failure_action("TRAINING_INTERRUPTED",checkpoint_verified=True,resume_authorized=True),"RESUME_AUTHORIZED_CHECKPOINT")
    def test_negative_retained(self):
        self.assertEqual(failure_action("QUALITY_NEGATIVE"),"RETAIN_NEGATIVE_SKIP_DEPENDENTS")
if __name__=="__main__":unittest.main()
