import sys,unittest,subprocess
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path.cwd()/'scripts/r38_r2/l01/reference_eval'))
import grouped_recovery_v3 as d

class RecoveryV3Test(unittest.TestCase):
    def test_frozen_boundary(self):
        for i,root in ((11,d.OLD_OUT),(12,d.V2_OUT),(19,d.V2_OUT),(20,d.OUT)):
            self.assertEqual(d.segment_dir({'index':i,'arm':'FUSION_OFF'}).root.parent.parent,root)
        self.assertEqual(d.ORIGINAL_DEADLINE,1797510014.8991466)
        self.assertGreaterEqual(d.INHERITED_WALL,d.OLD_WALL+d.V2_WALL)
        d.budget(d.INHERITED_WALL,20,20,21,288,completed=19)
        with self.assertRaises(ValueError): d.budget(d.INHERITED_WALL,400,20,21,288,completed=19)
    def test_bounded_read_retry(self):
        calls=[]; delays=[]
        def run(args,**kw):
            calls.append(args)
            return subprocess.CompletedProcess(args,1,b'',b'unexpected EOF') if len(calls)<3 else subprocess.CompletedProcess(args,0,b'{"ok":true}',b'')
        self.assertEqual(d.retry_get('branches/test',run=run,sleep=delays.append,clock=lambda:0),{'ok':True})
        self.assertEqual(delays,[2,5])
        self.assertEqual(len(calls),3)
        self.assertTrue(all(a[a.index('--method')+1]=='GET' for a in calls))
    def test_nontransient_and_malformed_fail_closed(self):
        for result,error in ((subprocess.CompletedProcess([],1,b'',b'HTTP 403'),subprocess.CalledProcessError),
                             (subprocess.CompletedProcess([],1,b'',b'HTTP 404'),subprocess.CalledProcessError),
                             (subprocess.CompletedProcess([],0,b'invalid json',b''),ValueError)):
            calls=[];delays=[]
            def run(*a,**kw): calls.append(a);return result
            with self.assertRaises(error): d.retry_get('branches/test',run=run,sleep=delays.append,clock=lambda:0)
            self.assertEqual(len(calls),1);self.assertEqual(delays,[])
    def test_exhaustion_and_deadline(self):
        calls=[];delays=[]
        def run(*a,**kw):calls.append(a);return subprocess.CompletedProcess(a[0],1,b'',b'unexpected EOF')
        with self.assertRaises(subprocess.CalledProcessError): d.retry_get('branches/test',run=run,sleep=delays.append,clock=lambda:0)
        self.assertEqual(len(calls),3);self.assertEqual(delays,[2,5])
        with self.assertRaises(ValueError): d.retry_get('branches/test',run=run,sleep=delays.append,clock=lambda:d.ORIGINAL_DEADLINE-10)
        self.assertEqual(len(calls),3)
    def test_missing_authority_rejected(self):
        with patch.object(d,'admit_v2',return_value={}),patch.object(d.base,'comment',return_value='not admission'):
            with self.assertRaises(ValueError): d.admit(123)
