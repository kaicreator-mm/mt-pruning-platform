import json,tempfile,time,unittest
from pathlib import Path
from unittest.mock import patch,Mock
import torch
from test_fit_witness_input import Tests as FitFixture
from fit_witness_input import validate_plan,ARMS,PLAN
from technical_worker import run_worker,validate_bundle
from arm_meter import EXPECTED

class Tests(unittest.TestCase):
    def setup(self):
        p,c,f=FitFixture().setup()
        b=dict(plan=p,plan_sha256=validate_plan(p),required_context=2,fit_stage='/fixture/stage',fit_source='/fixture/prepare_inputs.py',
            assets={},bridge=dict(path='/fixture/bridge.pt',sha256='a'*64,plan_sha256=PLAN,arm='L3_LOOP'),reserved_limit_mib=15000)
        return b,c,f
    def test_auth_and_context_before_reservation(self):
        b,c,f=self.setup()
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'run'
            with self.assertRaisesRegex(ValueError,'admission missing'):
                run_worker(b,expected_bundle_sha256='0'*64,authenticate=lambda:False,lease_check=lambda:self.fail('lease'),deadline_monotonic=time.monotonic()+10,output=out)
            b['required_context']=3
            with self.assertRaisesRegex(ValueError,'context not covered'):
                validate_bundle(b)
            self.assertFalse(out.exists())
    def test_composition_and_no_replay(self):
        b,c,f=self.setup();events=[]
        model=Mock();model.emb=torch.zeros(1,1)
        def fit(*args):events.append('fit');return c,f
        def read(*args,**kw):events.append('bridge');return {}
        def load(*args,**kw):events.append('model');return model,None,Mock(return_value=dict(peak_reserved_mib=12000,peak_allocated_mib=11000),overall=lambda:dict(peak_reserved_mib=12000,peak_allocated_mib=11000))
        def freeze(*args,**kw):events.append('freeze');return object()
        def witness(m,bridge,decode,ids,start,**kw):
            events.append('witness')
            for arm in ARMS:
                kw['arm_event'](arm,'attempt',None)
                kw['arm_event'](arm,'result',dict(measurement=dict(resource_scope='ARM_CUDA_PEAK',operations=EXPECTED[arm],resource=dict(peak_allocated_mib=11000,peak_reserved_mib=12000),wall_seconds=.1)))
            return dict(status='TECHNICAL_WITNESS_ONLY_NOT_ACCEPTANCE',fit_tokens=len(ids),response_start=start,
                arms={a:dict(optimizer_updates=0,free_generation_requests=0) for a in ARMS},optimizer_updates=0,free_generation_requests=0)
        with tempfile.TemporaryDirectory() as d,patch('technical_worker.fit_only',side_effect=fit),patch('technical_worker.read_bridge',side_effect=read),patch('technical_worker.load_packed',side_effect=load),patch('technical_worker.freeze_bridge',side_effect=freeze),patch('technical_worker.four_arm_witness',side_effect=witness):
            out=Path(d)/'run';args=dict(expected_bundle_sha256=validate_bundle(b),authenticate=lambda:True,lease_check=lambda:True,deadline_monotonic=time.monotonic()+30,output=out)
            result=run_worker(b,**args)
            self.assertEqual(events,['fit','bridge','model','freeze','witness','witness'])
            self.assertEqual(result['status'],'COMPUTE_COMPLETE_RELEASE_UNVERIFIED')
            self.assertFalse(result['release_verified'])
            self.assertEqual(result['completed_rows'],2)
            self.assertEqual(len(list((out/'arms').glob('*.attempt.json'))),8)
            self.assertEqual(len(list((out/'arms').glob('*.result.json'))),8)
            self.assertEqual(json.loads((out/'terminal.json').read_text()),result)
            with self.assertRaises(FileExistsError):run_worker(b,**args)
            self.assertEqual(len(events),6)
    def test_load_failure_is_consumed(self):
        b,c,f=self.setup()
        with tempfile.TemporaryDirectory() as d,patch('technical_worker.fit_only',return_value=(c,f)),patch('technical_worker.read_bridge',return_value={}),patch('technical_worker.load_packed',side_effect=RuntimeError('fixture')):
            out=Path(d)/'run';args=dict(expected_bundle_sha256=validate_bundle(b),authenticate=lambda:True,lease_check=lambda:True,deadline_monotonic=time.monotonic()+30,output=out)
            with self.assertRaises(RuntimeError):run_worker(b,**args)
            t=json.loads((out/'terminal.json').read_text())
            self.assertEqual((t['status'],t['phase']),('HOLD_NO_REPLAY','model'))
            self.assertFalse(t['release_verified'])
            self.assertTrue((out/'attempt.json').exists())
            with self.assertRaises(FileExistsError):run_worker(b,**args)
