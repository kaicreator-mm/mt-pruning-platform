import argparse
import contextlib
import sys
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'scripts/r38_r4/l02'))
import l02_worker as w

class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.args=argparse.Namespace(run_dir=str(self.root/'run'),out='',mode='gpu',
            batch='new',allow_busy=False,max_minutes=40,timeout_s=100,cap=8,lr=.001,seed=1)
        self.out=self.root/'run.chain_receipt.json'
        self.hist=self.root/'history.ndjson'
        self.hist.write_bytes(b'')
        self.addCleanup(patch.stopall)
        patch.object(w,'LEASE_DIR',self.root).start()
        self.status=patch.object(w,'lease_status',return_value={'gpu_used_mib':0}).start()
        self.run=patch.object(w.subprocess,'run',side_effect=self.launch).start()
        self.bad=None
    def records(self):
        base=dict(batch='new',holder=w.HOLDER,project=w.PROJECT,kind='gpu',unit='lease-new')
        return [dict(base,event='acquire'),dict(base,event='release',rc=0,result='success',tree_terminated=True)]
    def launch(self,*a,**kw):
        self.assertTrue(self.out.exists())
        self.assertEqual(json.loads(self.out.read_text())['status'],'CONTROLLER_RESERVED')
        run=Path(self.args.run_dir); run.mkdir()
        totals=dict(update_attempts=24,confirmed_updates=24,generation_attempts=8,scored_generations=8)
        receipt=dict(batch='new',mode='gpu',terminal_status='DEVELOPMENT_TERMINAL',
                     promotion_eligible=False,totals=totals,checkpoints=6)
        records=self.records()
        if self.bad=='release': records=records[:1]
        if self.bad=='worker': receipt['batch']='old'
        if self.bad=='tree': records[1]['tree_terminated']=False
        if self.bad=='terminal': receipt['terminal_status']='FAILED_NO_REPLAY'
        (run/'worker_receipt.json').write_text(json.dumps(receipt))
        (run/'terminal.json').write_text(json.dumps(dict(status='DEVELOPMENT_TERMINAL',totals=totals)))
        with self.hist.open('a') as f:
            for r in records: f.write(json.dumps(r)+'\n')
        return argparse.Namespace(returncode=0)
    def execute(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return w.controller(self.args)
    def test_success(self):
        self.assertEqual(self.execute(),0)
        self.assertEqual(json.loads(self.out.read_text())['status'],'CHAIN_TERMINAL')
    def test_receipt_collision(self):
        self.out.write_text('old')
        with self.assertRaises(SystemExit): self.execute()
        self.run.assert_not_called()
        self.assertEqual(self.out.read_text(),'old')
    def test_custom_inside_run(self):
        self.args.out=str(Path(self.args.run_dir)/'bad.json')
        with self.assertRaises(SystemExit): self.execute()
        self.run.assert_not_called()
    def test_stale_batch(self):
        self.hist.write_text(json.dumps(self.records()[1])+'\n')
        with self.assertRaises(SystemExit): self.execute()
        self.run.assert_not_called()
    def test_unknown_gpu(self):
        self.status.return_value={'gpu_used_mib':None}
        with self.assertRaises(SystemExit): self.execute()
        self.run.assert_not_called()
    def test_missing_release(self):
        self.bad='release'
        self.assertNotEqual(self.execute(),0)
    def test_wrong_worker(self):
        self.bad='worker'
        self.assertNotEqual(self.execute(),0)
    def test_not_terminated(self):
        self.bad='tree'
        self.assertNotEqual(self.execute(),0)
    def test_failed_worker(self):
        self.bad='terminal'
        self.assertNotEqual(self.execute(),0)
    def test_guard_before_binding(self):
        import sys
        with patch.dict(sys.modules, {'torch':object(),'l02_eval':argparse.Namespace(CHAR_ORDER=6)}), \
             patch.object(w,'assert_pins'),patch.object(w,'build_target') as target, \
             patch.object(w,'guard_from_lease',return_value=lambda: (_ for _ in ()).throw(RuntimeError('lease'))):
            with self.assertRaisesRegex(RuntimeError,'lease'): w.worker(self.args)
            target.assert_not_called()

if __name__=='__main__': unittest.main()
