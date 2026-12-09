import json,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from contextlib import ExitStack
root=Path.cwd()
sys.path.insert(0,str(root/'scripts/r38_r2/l01/eval_candidate'))
import admission as a
import qualify_packed_kv as driver
from operation_ledger import OperationLedger

class TestAdmission(unittest.TestCase):
    def test_missing_receipt(self):
        with patch.object(a,'api',side_effect=RuntimeError('not found')):
            with self.assertRaises(RuntimeError):a.verify_live(123)
    def test_foreign_or_edited_receipt(self):
        x=dict(id=123,user={'id':1},issue_url='https://api.github.com/repos/'+a.REPO+'/issues/97',created_at='1',updated_at='1')
        with patch.object(a,'api',return_value=x):
            with self.assertRaises(ValueError):a.comment(123)
        x['user']['id']=a.OWNER;x['updated_at']='2'
        with patch.object(a,'api',return_value=x):
            with self.assertRaises(ValueError):a.comment(123)
    def test_local_authority_rejected(self):
        with patch.object(a,'comment',return_value={'body':'{"independent_receipt":"missing","controller_receipt":"missing"}'}):
            with self.assertRaises(ValueError):a.verify_live(123)
    def test_review_exact_fields(self):
        auth=dict(head='h',tree='t',scope_sha256='s',driver_sha256='d')
        f=dict(OUTPUT_LABEL=a.REVIEW_LABEL,ROLE='INDEPENDENT_NON_IMPLEMENTER',EXACT_HEAD='h',EXACT_TREE='t',SCOPE_SHA256='s',DRIVER_SHA256='d',VERDICT='ACCEPT_SCOPED',P0='0',P1='0',P2='0')
        body='\n'.join(k+'='+v for k,v in f.items())
        auth['review_body_sha256']=a.sha(body.encode());a.check_review({'body':body},auth)
        for k,v in [('VERDICT','HOLD'),('EXACT_HEAD','different'),('P1','1'),('SCOPE_SHA256','different')]:
            b='\n'.join(x+'='+ (v if x==k else y) for x,y in f.items())
            auth['review_body_sha256']=a.sha(b.encode())
            with self.assertRaises(ValueError):a.check_review({'body':b},auth)
    def test_stale_branch(self):
        auth=dict(schema='r38-r2-kv-exact-admission/v1',head='h',tree='t',scope_sha256='s',driver_sha256='d',review_id=456,review_body_sha256='x',claim_id=a.CLAIM,preflight_head=a.PREFLIGHT,preflight_tree=a.PREFLIGHT_TREE,integration=a.INTEGRATION,runtime_identity_sha256='r',checkpoint_pins={},execution_id=a.OUT.name,batch='r38-r2-l01-kv-forced-prefix-v1')
        with patch.object(a,'comment',return_value={'body':a.PREFIX+json.dumps(auth)}),patch.object(a,'api',return_value={'owner':{'id':a.OWNER}}),patch.object(a,'branch',return_value='stale'):
            with self.assertRaisesRegex(ValueError,'branch/head/tree drift'):a.verify_live(123)
    def test_driver_runtime_mismatch_stops_before_model_import(self):
        with tempfile.TemporaryDirectory() as t:
            code=root;out=Path(t)/'unused'
            with patch.object(driver,'CODE',code),patch.object(driver,'OUT',out),patch.object(driver,'verify_live',return_value=({'runtime_identity_sha256':'different'},{})),patch.object(driver,'identity_bytes',return_value=b'actual'):
                with self.assertRaisesRegex(ValueError,'runtime identity drift'):driver.run(123)
            self.assertFalse(out.exists())
    def test_alternate_output_and_consumed_reservation(self):
        with tempfile.TemporaryDirectory() as t:
            stage=Path(t);out=stage/'kv-forced-prefix-diagnostic-v1'
            with patch.object(a,'STAGE',stage),patch.object(a,'OUT',out):
                with self.assertRaises(ValueError):a.reserve({},'lease',stage=stage/'other')
                self.assertEqual(a.reserve({},'lease',stage=stage),out)
                self.assertTrue((out/'attempt.json').is_file())
                with self.assertRaises(FileExistsError):a.reserve({'different':True},'other',stage=stage)
                (out/'attempt.json').unlink()
                with self.assertRaises(FileExistsError):a.reserve({},'lease',stage=stage)
    def test_operation_cap_and_resource_failure(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);events=[]
            def snap():events.append('resource');return {'peak_reserved_mib':1}
            l=OperationLedger(p,{'full':1},snap)
            self.assertEqual(l.call('full','first',lambda:7),7)
            self.assertEqual(events,['resource','resource'])
            with self.assertRaises(ValueError):l.call('full','again',lambda:0)
            self.assertTrue((p/'op-001.result.json').is_file())
            def fail():raise ValueError('memory gate')
            m=OperationLedger(p,{'cached':1},fail);m.index=1
            with self.assertRaises(ValueError):m.call('cached','bad',lambda:self.fail('must not execute'))
            self.assertTrue((p/'op-002.attempt.json').is_file())
            self.assertFalse((p/'op-002.result.json').exists())
            self.assertEqual(m.calls['cached'],1)
    def test_operation_exception_preserves_attempt(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);l=OperationLedger(p,{'full':1},lambda:{})
            def fail():raise RuntimeError('failed operation')
            with self.assertRaises(RuntimeError):l.call('full','first',fail)
            self.assertTrue((p/'op-001.attempt.json').is_file())
            self.assertFalse((p/'op-001.result.json').exists())
            with self.assertRaises(ValueError):l.call('full','again',lambda:0)
