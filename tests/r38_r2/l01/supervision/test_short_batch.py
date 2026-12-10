import sys,unittest,copy
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/'scripts/r38_r2/l01/supervision'))
import short_batch as b
def snapshot():
    counts=[10,10,10,2,2]
    return dict(status='IDLE_OR_OTHER_WORK',active_lease=None,other_lease=False,gpu_used_mib=0,pending=[],errors=[],evaluation='HOLD',kv='REJECTED_CONSUMED',planned_updates=110,verified_updates=34,release_verified_updates=34,attempted_updates=34,arms={k:dict(verified=n,attempted=n,latest_checkpoint_sha256='a'*64) for k,n in zip(b.ARMS,counts)})
class TestPlan(unittest.TestCase):
    def test_catchup(self):
        p=b.plan(snapshot())
        self.assertEqual([(x['arm'],x['start'],x['end']) for x in p['segments']],[(k,n,n+1) for n in (3,5,7) for k in ('L3_PAR','L3_RESIDUAL')])
        self.assertEqual(p['max_new_updates'],12);self.assertEqual(p['stop_starting_after_seconds'],1950)
    def test_fail_closed(self):
        for change in ({'pending':['x']},{'active_lease':'x'},{'other_lease':True},{'gpu_used_mib':100},{'release_verified_updates':32},{'evaluation':'READY'},{'status':'RUNNING'}):
            x=snapshot();x.update(change)
            with self.assertRaises(ValueError):b.plan(x)
    def test_cap(self):
        x=snapshot();x['arms']={k:dict(verified=22,attempted=22,latest_checkpoint_sha256='a'*64) for k in b.ARMS}
        for k in ('verified_updates','release_verified_updates','attempted_updates'):x[k]=110
        self.assertEqual(b.plan(x)['segments'],[])
