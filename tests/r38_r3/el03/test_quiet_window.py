import datetime as dt,hashlib,unittest
from quiet_window import TARGETS,REPO,OWNER,verify_window
def sha(s):return hashlib.sha256(s.encode()).hexdigest()
class Tests(unittest.TestCase):
    def fixture(self):
        start='2026-12-12T01:00:00Z';end='2026-12-12T03:30:00Z';head='a'*40;records={}
        f=['OUTPUT_LABEL=MT_PRUNING_R38_R3_EL03_V5_QUIET_WINDOW_CONFIRMED','STATUS=CONFIRMED_COOPERATIVE_WINDOW','OWNER_AUTHORITY='+str(OWNER),'EXACT_HEAD='+head,'START_UTC='+start,'END_UTC='+end]
        for n,(i,r) in TARGETS.items():
            b='\n'.join(['OUTPUT_LABEL=MT_PRUNING_R38_R3_EL03_V5_QUIET_WINDOW_ACK','STATUS=ACK_AVAILABLE','REQUEST_ID='+str(r),'START_UTC='+start,'END_UTC='+end,'GPU_DISPATCH=DEFER_NEW_GPU_DISPATCH_DURING_CONFIRMED_WINDOW','EXISTING_GPU_JOBS=DRAINED_OR_FINISH_BEFORE_START'])
            c=r+1;repo='kaicreator-mm/'+n
            records[(repo,'issues/comments/'+str(c))]=dict(id=c,body=b,issue_url='https://api.github.com/repos/'+repo+'/issues/'+str(i))
            f.append(n.upper().replace('-','_')+'_ACK='+str(c)+':'+sha(b))
        b='\n'.join(f);wid=OWNER+1
        records[(REPO,'issues/comments/'+str(wid))]=dict(id=wid,body=b,issue_url='https://api.github.com/repos/'+REPO+'/issues/127')
        return records,wid,sha(b),head
    def test_confirmed(self):
        r,i,s,h=self.fixture();v=verify_window(i,s,h,read=lambda a,b:r[a,b],now=dt.datetime(2026,12,12,1,5,tzinfo=dt.timezone.utc));self.assertEqual(len(v['acks']),3)
    def test_late(self):
        r,i,s,h=self.fixture()
        with self.assertRaises(ValueError):verify_window(i,s,h,read=lambda a,b:r[a,b],now=dt.datetime(2026,12,12,1,11,tzinfo=dt.timezone.utc))
    def test_missing_or_drift(self):
        r,i,s,h=self.fixture();k=next(k for k in r if k[0]!=REPO)
        r[k]['body']+='\nSTATUS=HOLD'
        with self.assertRaises(ValueError):verify_window(i,s,h,read=lambda a,b:r[a,b],now=dt.datetime(2026,12,12,1,5,tzinfo=dt.timezone.utc))
if __name__=='__main__':unittest.main()
