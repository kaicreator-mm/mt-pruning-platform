import json,tempfile,unittest
from pathlib import Path
from test_fit_witness_input import Tests as FitFixture
from fit_witness_input import validate_plan,ARMS
from bounded_witness_run import run_bound_rows

class Tests(unittest.TestCase):
    def test_complete_and_no_replay(self):
        p,c,f=FitFixture().setup()
        seen=[]
        def w(ids,start,**kw):
            seen.append((ids,start))
            return dict(status='TECHNICAL_WITNESS_ONLY_NOT_ACCEPTANCE',fit_tokens=len(ids),response_start=start,
                        arms={a:dict(optimizer_updates=0,free_generation_requests=0) for a in ARMS},
                        optimizer_updates=0,free_generation_requests=0)
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'run'
            args=dict(expected_plan_sha256=validate_plan(p),authenticate=lambda:True,check_resource=lambda:None,witness=w,output=out)
            self.assertEqual(run_bound_rows(p,c,f,**args),2)
            self.assertEqual(len(seen),2)
            terminal=json.loads((out/'terminal.json').read_text())
            self.assertEqual(terminal['status'],'COMPUTE_COMPLETE_RELEASE_UNVERIFIED')
            with self.assertRaises(FileExistsError):run_bound_rows(p,c,f,**args)
            self.assertEqual(len(seen),2)
    def test_failure_no_replay_and_no_fake_release(self):
        p,c,f=FitFixture().setup()
        def w(*args,**kwargs):raise RuntimeError('fixture failure')
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'run'
            args=dict(expected_plan_sha256=validate_plan(p),authenticate=lambda:True,check_resource=lambda:None,witness=w,output=out)
            with self.assertRaises(RuntimeError):run_bound_rows(p,c,f,**args)
            self.assertTrue((out/'000.attempt.json').exists())
            self.assertFalse((out/'000.result.json').exists())
            self.assertEqual(json.loads((out/'terminal.json').read_text())['status'],'HOLD_NO_REPLAY')
            with self.assertRaises(FileExistsError):run_bound_rows(p,c,f,**args)
    def test_reject_changed_plan_before_work(self):
        p,c,f=FitFixture().setup()
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'run'
            with self.assertRaisesRegex(ValueError,'plan digest mismatch'):
                run_bound_rows(p,c,f,expected_plan_sha256='0'*64,authenticate=lambda:True,
                    check_resource=lambda:self.fail('resource'),witness=lambda *a,**k:self.fail('witness'),output=out)
            self.assertFalse(out.exists())
