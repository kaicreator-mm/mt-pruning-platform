import base64,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import refusal_collect as c
import live_entry as l
from test_refusal import RAW

T=dict(batch='r38-r3-el03-v2-46b5bf5-once',unit='r38-r3-el03-v2-46b5bf5-once',holder='r38-r3-el03-controller')
UNIT=dict(returncode=1,properties=dict(LoadState='not-found',ActiveState='inactive',SubState='dead',MainPID='0',ControlPID='0'))
class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.h=self.root/'history';self.s=self.root/'state';self.w=self.root/'worker'
        self.h.write_bytes(b'{"batch":"old","event":"release"}\n');self.before=c.history_snapshot(self.h)
    def append(self,raw):
        with self.h.open('ab') as f:f.write(raw.encode()+b'\n')
    def collect(self,rc=75):
        with patch.object(c,'no_unit_or_worker',return_value=UNIT):return c.collect(T,self.w,self.h,self.s,self.before,UNIT,rc)
    def test_refusal_raw(self):
        self.append(RAW);r=self.collect();self.assertEqual(base64.b64decode(r['exact_raw_b64']),RAW.encode()+b'\n');self.assertFalse(r['release_verified']);self.assertEqual(r['scientific_result'],'NOT_RUN')
    def test_unrelated_valid(self):
        self.append('{"batch":"other","event":"acquire"}');self.append(RAW);self.assertEqual(self.collect()['status'],'PREWORKER_RESOURCE_REFUSED_NO_REPLAY')
    def test_ambiguous_suffix(self):
        self.append(RAW);self.append('{"batch":"other","batch":"'+T['batch']+'","event":"acquire"}')
        with self.assertRaises(ValueError):self.collect()
    def test_acquired_rc75(self):
        self.append(RAW);self.append(json.dumps(dict(batch=T['batch'],event='acquire')))
        with self.assertRaises(ValueError):self.collect()
    def test_prefix_drift(self):
        self.h.write_bytes(b'changed\n');self.append(RAW)
        with self.assertRaises(ValueError):self.collect()
    def test_partial_line(self):
        with self.h.open('ab') as f:f.write(RAW.encode())
        with self.assertRaises(ValueError):self.collect()
    def test_own_state(self):
        self.append(RAW);self.s.write_text(json.dumps(dict(batch=T['batch'])))
        with self.assertRaises(ValueError):self.collect()
    def test_unit_absent(self):
        from subprocess import CompletedProcess
        stdout='\n'.join(k+'='+v for k,v in UNIT['properties'].items())+'\n'
        with patch.object(c.subprocess,'run',return_value=CompletedProcess([],1,stdout,'')) as run:
            self.assertEqual(c.no_unit_or_worker(T,self.w),UNIT)
            self.assertEqual(run.call_args.args[0][:3],['systemctl','--user','show'])
        with patch.object(c.subprocess,'run',return_value=CompletedProcess([],0,stdout.replace('MainPID=0','MainPID=5'),'')):
            with self.assertRaises(ValueError):c.no_unit_or_worker(T,self.w)
        self.w.mkdir()
        with self.assertRaises(ValueError):c.no_unit_or_worker(T,self.w)
    def test_controller_refusal_no_release(self):
        from subprocess import CompletedProcess
        out=self.root/'out'
        ev=dict(status='PREWORKER_RESOURCE_REFUSED_NO_REPLAY',return_code=75)
        with patch.object(l,'check_interpreter'),patch.object(l,'authenticate',return_value=True),patch.object(l,'verify_stage',return_value=True),patch.object(l,'HISTORY',self.h),patch.object(l,'STATE',self.s),patch.object(l,'no_unit_or_worker',return_value=UNIT),patch.object(l.subprocess,'run',return_value=CompletedProcess([],75)),patch.object(l,'collect',return_value=ev),patch.object(l,'matching_release') as release:
            self.assertEqual(l.controller(T,self.root/'ticket','digest',out,resource_check=lambda:True,quick_check=lambda:[],deadline=float("inf"),record=lambda e:None),75);release.assert_not_called()
            terminal=json.loads((out/'controller-terminal.json').read_text());self.assertEqual(terminal['status'],ev['status']);self.assertEqual(terminal['authority_status'],'REAUTHENTICATED');self.assertEqual(terminal['local_evidence_sha256'],l.digest(out/'controller-local-evidence.json'))
    def test_controller_ambiguous_hold(self):
        from subprocess import CompletedProcess
        out=self.root/'out'
        with patch.object(l,'check_interpreter'),patch.object(l,'authenticate',return_value=True),patch.object(l,'verify_stage',return_value=True),patch.object(l,'HISTORY',self.h),patch.object(l,'STATE',self.s),patch.object(l,'no_unit_or_worker',return_value=UNIT),patch.object(l.subprocess,'run',return_value=CompletedProcess([],75)),patch.object(l,'collect',side_effect=ValueError('ambiguous')),patch.object(l,'matching_release') as release:
            with self.assertRaises(ValueError):l.controller(T,self.root/'ticket','digest',out,resource_check=lambda:True,quick_check=lambda:[],deadline=float("inf"),record=lambda e:None)
            release.assert_not_called();self.assertEqual(json.loads((out/'controller-terminal.json').read_text())['status'],'HOLD_NO_REPLAY')
    def test_controller_normal_release(self):
        from subprocess import CompletedProcess
        out=self.root/'out'
        t=dict(T,bundle_sha256='fixture')
        base=dict(**T,project='mt-pruning-platform',kind='gpu')
        a=dict(**base,event='acquire',max_minutes=120,gpu_used_mib=0)
        r=dict(**base,event='release',tree_terminated=True,control_pid='0',sub_state='exited',wall_ms=10,rc=0)
        status=dict(lease=None,locks_all_free=1,gpu_used_mib=0,gpu_compute_apps=0,mt_procs=0,mt_active_units='')
        def invoke(command):
            self.append(json.dumps(a,separators=(',',':')));self.append(json.dumps(r,separators=(',',':')))
            (out/'worker').mkdir()
            (out/'worker/terminal.json').write_text(json.dumps(dict(status='COMPUTE_COMPLETE_RELEASE_UNVERIFIED',bundle_sha256='fixture',completed_rows=2,observed_max_context=253)))
            return CompletedProcess(command,0)
        with patch.object(l,'check_interpreter'),patch.object(l,'authenticate',return_value=True),patch.object(l,'verify_stage',return_value=True),patch.object(l,'HISTORY',self.h),patch.object(l,'STATE',self.s),patch.object(l,'no_unit_or_worker',return_value=UNIT),patch.object(l.subprocess,'run',side_effect=invoke),patch.object(l.subprocess,'check_output',return_value=json.dumps(status)),patch.object(l,'collect') as collect:
            self.assertIsNone(l.controller(t,self.root/'ticket','digest',out,resource_check=lambda:True,quick_check=lambda:[],deadline=float("inf"),record=lambda e:None));collect.assert_not_called()
            self.assertEqual(json.loads((out/'controller-terminal.json').read_text())['status'],'ACTUAL_COMPUTE_AND_RELEASE_EVIDENCE_PENDING_INDEPENDENT_ACCEPTANCE')
    def test_refusal_evidence_before_tls_failure(self):
        from subprocess import CompletedProcess,CalledProcessError
        import hashlib
        out=self.root/'out'
        # Exact V4 archived refusal bytes, not reconstructed JSON.
        raw=base64.b64decode('eyJ0aW1lIjoiMjAyNi0xMi0xMVQxNToyMDoxM1oiLCJldmVudCI6ImFjcXVpcmVfcmVmdXNlZCIsImhvbGRlciI6InIzOC1yMy1lbDAzLWNvbnRyb2xsZXIiLCJiYXRjaCI6InIzOC1yMy1lbDAzLXY0LTc2MjQzOTQ0OTMtb25jZSIsImtpbmQiOiJncHUiLCJyZWFzb25zIjoiIkdQVV9CVVNZX09SX1VOS05PV04gdXNlZD0zMjlNaUIgYXBwcz0xIiIsImdwdV91c2VkX21pYiI6MzI5LCJncHVfYXBwcyI6MSwibXRfdW5pdHMiOiIiIiIsIm10X3Byb2NzIjowLCJsb2FkMSI6MC41Mn0K')
        self.assertEqual(hashlib.sha256(raw).hexdigest(),'4b1572f70e38752e005956793825c72af9c3ee264f2049e41387ec8d3a3fcdb3')
        t=dict(batch='r38-r3-el03-v4-7624394493-once',unit='r38-r3-el03-v4-7624394493-once',holder='r38-r3-el03-controller')
        def invoke(command):
            self.append(raw.decode().rstrip('\n'))
            return CompletedProcess(command,75)
        calls=0
        def auth(t):
            nonlocal calls
            calls+=1
            if calls<=2:return True
            local=json.loads((out/'controller-local-evidence.json').read_bytes())
            self.assertEqual(local['status'],'LOCAL_REFUSAL_EVIDENCE_AUTHORITY_PENDING')
            self.assertEqual(local['evidence']['exact_raw_sha256'],hashlib.sha256(raw).hexdigest())
            raise CalledProcessError(1,['gh','api','claim'])
        with patch.object(l,'check_interpreter'),patch.object(l,'authenticate',side_effect=auth),patch.object(l,'verify_stage',return_value=True),patch.object(l,'HISTORY',self.h),patch.object(l,'STATE',self.s),patch.object(l,'no_unit_or_worker',return_value=UNIT),patch.object(c,'no_unit_or_worker',return_value=UNIT),patch.object(l.subprocess,'run',side_effect=invoke):
            with self.assertRaises(CalledProcessError):l.controller(t,self.root/'ticket','digest',out,resource_check=lambda:True,quick_check=lambda:[],deadline=float("inf"),record=lambda e:None)
        local=json.loads((out/'controller-local-evidence.json').read_bytes())
        term=json.loads((out/'controller-terminal.json').read_bytes())
        self.assertEqual(term['status'],'HOLD_NO_REPLAY')
        self.assertEqual(term['return_code'],75)
        self.assertEqual(term['authority_status'],'NOT_CONFIRMED')
        self.assertEqual(term['local_evidence_sha256'],l.digest(out/'controller-local-evidence.json'))
        self.assertEqual(base64.b64decode(local['evidence']['exact_raw_b64']),raw)
        self.assertFalse(local['evidence']['worker_started'])
    def test_compute_evidence_before_tls_failure(self):
        from subprocess import CompletedProcess,CalledProcessError
        out=self.root/'out';t=dict(T,bundle_sha256='fixture')
        base=dict(**T,project='mt-pruning-platform',kind='gpu')
        a=dict(**base,event='acquire',max_minutes=120,gpu_used_mib=0)
        r=dict(**base,event='release',tree_terminated=True,control_pid='0',sub_state='exited',wall_ms=10,rc=0)
        status=dict(lease=None,locks_all_free=1,gpu_used_mib=0,gpu_compute_apps=0,mt_procs=0,mt_active_units='')
        def invoke(command):
            self.append(json.dumps(a,separators=(',',':')));self.append(json.dumps(r,separators=(',',':')))
            (out/'worker').mkdir()
            (out/'worker/terminal.json').write_text(json.dumps(dict(status='COMPUTE_COMPLETE_RELEASE_UNVERIFIED',bundle_sha256='fixture',completed_rows=2,observed_max_context=253)))
            return CompletedProcess(command,0)
        def failed():
            self.assertTrue((out/'controller-local-evidence.json').is_file())
            return CalledProcessError(1,['gh','api','claim'])
        calls=0
        def auth(t):
            nonlocal calls
            calls+=1
            if calls<=2:return True
            raise failed()
        with patch.object(l,'check_interpreter'),patch.object(l,'authenticate',side_effect=auth),patch.object(l,'verify_stage',return_value=True),patch.object(l,'HISTORY',self.h),patch.object(l,'STATE',self.s),patch.object(l,'no_unit_or_worker',return_value=UNIT),patch.object(l.subprocess,'run',side_effect=invoke),patch.object(l.subprocess,'check_output',return_value=json.dumps(status)):
            with self.assertRaises(CalledProcessError):l.controller(t,self.root/'ticket','digest',out,resource_check=lambda:True,quick_check=lambda:[],deadline=float("inf"),record=lambda e:None)
        self.assertEqual(json.loads((out/'controller-local-evidence.json').read_bytes())['status'],'LOCAL_COMPUTE_RELEASE_EVIDENCE_AUTHORITY_PENDING')
        term=json.loads((out/'controller-terminal.json').read_bytes())
        self.assertEqual(term['status'],'HOLD_NO_REPLAY');self.assertEqual(term['authority_status'],'NOT_CONFIRMED')
if __name__=='__main__':unittest.main()
