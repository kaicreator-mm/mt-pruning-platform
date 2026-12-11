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
        with patch.object(c.subprocess,'run',return_value=CompletedProcess([],1,stdout,'')):self.assertEqual(c.no_unit_or_worker(T,self.w),UNIT)
        with patch.object(c.subprocess,'run',return_value=CompletedProcess([],0,stdout.replace('MainPID=0','MainPID=5'),'')):
            with self.assertRaises(ValueError):c.no_unit_or_worker(T,self.w)
        self.w.mkdir()
        with self.assertRaises(ValueError):c.no_unit_or_worker(T,self.w)
    def test_controller_refusal_no_release(self):
        from subprocess import CompletedProcess
        out=self.root/'out'
        ev=dict(status='PREWORKER_RESOURCE_REFUSED_NO_REPLAY',return_code=75)
        with patch.object(l,'check_interpreter'),patch.object(l,'authenticate',return_value=True),patch.object(l,'verify_stage',return_value=True),patch.object(l,'HISTORY',self.h),patch.object(l,'STATE',self.s),patch.object(l,'no_unit_or_worker',return_value=UNIT),patch.object(l.subprocess,'run',return_value=CompletedProcess([],75)),patch.object(l,'collect',return_value=ev),patch.object(l,'matching_release') as release:
            self.assertEqual(l.controller(T,self.root/'ticket','digest',out),75);release.assert_not_called()
            self.assertEqual(json.loads((out/'controller-terminal.json').read_text()),ev)
    def test_controller_ambiguous_hold(self):
        from subprocess import CompletedProcess
        out=self.root/'out'
        with patch.object(l,'check_interpreter'),patch.object(l,'authenticate',return_value=True),patch.object(l,'verify_stage',return_value=True),patch.object(l,'HISTORY',self.h),patch.object(l,'STATE',self.s),patch.object(l,'no_unit_or_worker',return_value=UNIT),patch.object(l.subprocess,'run',return_value=CompletedProcess([],75)),patch.object(l,'collect',side_effect=ValueError('ambiguous')),patch.object(l,'matching_release') as release:
            with self.assertRaises(ValueError):l.controller(T,self.root/'ticket','digest',out)
            release.assert_not_called();self.assertEqual(json.loads((out/'controller-terminal.json').read_text())['status'],'HOLD_NO_REPLAY')
if __name__=='__main__':unittest.main()
