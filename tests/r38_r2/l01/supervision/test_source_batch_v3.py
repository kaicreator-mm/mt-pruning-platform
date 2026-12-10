import sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/'scripts/r38_r2/l01/supervision'))
from source_batch_v3 import execute
from short_batch import plan
from monitor import read
from test_short_batch import snapshot
class TestSourceBatch(unittest.TestCase):
    def setUp(self):
        self.t=tempfile.TemporaryDirectory();self.root=Path(self.t.name)/'batch';self.x=snapshot()
        self.cfg=dict(batch_id='source-v3',starting_counts={k:v['verified'] for k,v in self.x['arms'].items()},segments=plan(self.x,segments=2)['segments'],starting_checkpoint_pins={k:v['latest_checkpoint_sha256'] for k,v in self.x['arms'].items()})
        self.launches=[]
    def tearDown(self):self.t.cleanup()
    def probe(self):return self.x
    def launch(self,batch,arm,*paths):
        self.launches.append(batch)
        for k in ('verified','attempted'):self.x['arms'][arm][k]+=2
        for k in ('verified_updates','release_verified_updates','attempted_updates'):self.x[k]+=2
        return 0
    def test_success_and_no_replay(self):
        self.assertEqual(execute(self.cfg,self.root,self.probe,self.launch),0)
        self.assertEqual(read(self.root/'terminal.json')['completed'],38)
        self.assertEqual(len(self.launches),2)
        with self.assertRaises(ValueError):execute(self.cfg,self.root,self.probe,self.launch)
    def test_failure_stops(self):
        def fail(*args):self.launches.append('failed');return 75
        with self.assertRaises(ValueError):execute(self.cfg,self.root,self.probe,fail)
        self.assertEqual(len(self.launches),1)
        self.assertEqual(read(self.root/'terminal.json')['status'],'HOLD_NO_REPLAY')
        self.assertFalse((self.root/'01.result.json').exists())
        with self.assertRaises(FileExistsError):execute(self.cfg,self.root,self.probe,self.launch)
    def test_resource_and_deadline(self):
        self.x['gpu_used_mib']=1
        with self.assertRaises(ValueError):execute(self.cfg,self.root,self.probe,self.launch)
        self.assertFalse(self.root.exists())
        self.x['gpu_used_mib']=0;t=iter((0,1950))
        self.assertEqual(execute(self.cfg,self.root,self.probe,self.launch,clock=lambda:next(t)),0)
        self.assertEqual(read(self.root/'terminal.json')['status'],'CLEAN_TIME_BOUND_STOP')
        self.assertEqual(len(self.launches),0)
