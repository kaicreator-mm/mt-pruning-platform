import sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/'scripts/r38_r2/l01/supervision'))
from finish_training import ARMS,remaining,run,predecessor
from source_batch_v4 import durable
from monitor import read
class TestFinish(unittest.TestCase):
    def test_scope(self):
        self.assertEqual(len(remaining(dict.fromkeys(ARMS,12))),25)
        self.assertEqual(len(remaining(dict.fromkeys(ARMS,14))),20)
        self.assertEqual(remaining(dict.fromkeys(ARMS,22)),[])
        with self.assertRaises(ValueError):remaining(dict.fromkeys(ARMS,13))
    def fixture(self,fail=False):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);counts=dict.fromkeys(ARMS,20);calls=[]
            def probe():
                n=sum(counts.values())
                return dict(status='IDLE_OR_OTHER_WORK',active_lease=None,other_lease=False,gpu_used_mib=0,pending=[],errors=[],evaluation='HOLD',kv='REJECTED_CONSUMED',planned_updates=110,verified_updates=n,attempted_updates=n,release_verified_updates=n,arms={k:dict(verified=v,attempted=v,latest_checkpoint_sha256='a'*64) for k,v in counts.items()})
            def launch(batch,arm,*paths):
                calls.append(arm)
                if fail:return 75
                counts[arm]+=2;return 0
            if fail:
                with self.assertRaises(ValueError):run(root,counts,probe,launch,clock=lambda:0)
                self.assertEqual(len(calls),1)
                self.assertEqual(read(root/'terminal.json')['status'],'HOLD_NO_REPLAY')
            else:
                run(root,counts,probe,launch,clock=lambda:0)
                self.assertEqual(len(calls),5)
                self.assertEqual(read(root/'terminal.json')['completed'],110)
    def test_complete(self):self.fixture()
    def test_stop(self):self.fixture(True)

    def test_predecessor_handoff(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);counts=dict.fromkeys(ARMS,12);pins=dict.fromkeys(ARMS,'a'*64)
            seg=dict(arm=ARMS[0],start=13,end=14,updates=2)
            cfg=dict(starting_counts=counts,starting_checkpoint_pins=pins,segments=[seg])
            def snap(c,p):
                n=sum(c.values())
                return dict(status='IDLE_OR_OTHER_WORK',active_lease=None,other_lease=False,gpu_used_mib=0,pending=[],errors=[],evaluation='HOLD',kv='REJECTED_CONSUMED',planned_updates=110,verified_updates=n,attempted_updates=n,release_verified_updates=n,arms={k:dict(verified=v,attempted=v,latest_checkpoint_sha256=p[k]) for k,v in c.items()})
            durable(root/'attempt.json',dict(config=cfg))
            durable(root/'01.attempt.json',dict(segment=seg,batch='test',before=snap(counts,pins)))
            after={**counts,ARMS[0]:14};newpins={**pins,ARMS[0]:'b'*64}
            durable(root/'01.result.json',dict(batch='test',rc=0,after=snap(after,newpins)))
            durable(root/'terminal.json',dict(status='PASS_FIXED_BATCH',completed=62,counts=after))
            self.assertEqual(predecessor(root,cfg,snap(after,newpins)),after)
            with self.assertRaises(ValueError):predecessor(root,cfg,snap(after,pins))
            (root/'01.result.json').unlink()
            with self.assertRaises(ValueError):predecessor(root,cfg,snap(after,newpins))
