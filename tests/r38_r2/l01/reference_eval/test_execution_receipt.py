import sys,tempfile,unittest,json
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/'scripts/r38_r2/l01/reference_eval'))
from execution_receipt import execute,seal
from segments import sha,read
class TestReceipt(unittest.TestCase):
    def setUp(self):
        self.t=tempfile.TemporaryDirectory();self.root=Path(self.t.name)/'receipt'
        self.prior=sha({'requests':[]});self.ident={'index':1,'arm':'fixture'}
        self.registry={'requests':[{'index':1,'identity_sha256':sha(self.ident)}],'completed':0}
        self.release=[dict(unit='l',batch='b',project='mt-pruning-platform',event='release',rc=0,tree_terminated=True)]
    def tearDown(self):self.t.cleanup()
    def work(self):
        self.assertTrue((self.root/'attempt.json').exists())
        return dict(lease='l',batch='b',provisional_registry=self.registry,memory=dict(peak_allocated_mib=1,peak_reserved_mib=2))
    def run_work(self,fn=None):
        return execute(self.root,self.ident,'l','b',self.prior,fn or self.work,clock=lambda:0)
    def test_release_and_no_replay(self):
        self.run_work()
        with self.assertRaises(ValueError):seal(self.root,self.registry,[])
        s=seal(self.root,self.registry,self.release)
        self.assertEqual(s['status'],'SEGMENT_RELEASE_VERIFIED')
        self.assertEqual(s['registry_sha256'],sha(self.registry))
        with self.assertRaises(FileExistsError):self.run_work()
        for r in ([{**self.release[0],'rc':1}],self.release*2):
            with self.assertRaises(ValueError):seal(self.root,self.registry,r)
    def test_failure_and_memory(self):
        def fail():
            raise RuntimeError('load failure')
        with self.assertRaises(RuntimeError):self.run_work(fail)
        self.assertEqual(read(self.root/'failure.json')['status'],'HOLD_NO_REPLAY')
        with self.assertRaises(ValueError):seal(self.root,self.registry,self.release)
    def test_memory_and_registry_drift(self):
        self.run_work()
        with self.assertRaises(ValueError):seal(self.root,{'requests':[]},self.release)
        p=self.root/'worker.json';w=read(p);w['memory']['peak_reserved_mib']=15001;p.write_text(json.dumps(w))
        with self.assertRaises(ValueError):seal(self.root,self.registry,self.release)
    def test_load_inclusive_time(self):
        t=iter((4,11))
        execute(self.root,self.ident,'l','b',self.prior,self.work,clock=lambda:next(t))
        self.assertEqual(seal(self.root,self.registry,self.release)['load_inclusive_wall_seconds'],7)
