"""Focused regression for the actual deadline-crossing review findings.
All execution side effects mocked or in automatically cleaned temporary fixtures.
"""
import json,unittest,tempfile
from pathlib import Path
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch
import admission_wait as w
import source_local_agent as a
import live_entry as l
from test_recovery_policy import snap
import test_post_wait_authority as fixtures

class Deadline(unittest.TestCase):
    def test_every_settle_return_checks_deadline(self):
        for where in ('gate','authority','quick'):
            for expired in (900,901):
                with self.subTest(where=where,expired=expired):
                    clock=[0];seen=[]
                    def act(name,result):
                        seen.append(name)
                        if name==where:clock[0]=expired
                        return result
                    with self.assertRaises(TimeoutError):
                        w.settle(900,lambda e:None,gate=lambda:act('gate',snap()),reauth=lambda:act('authority',True),quick=lambda:act('quick',[]),clock=lambda:clock[0])
                    self.assertEqual(seen[-1],where)
    def test_quick_read_or_record_crossing_deadline(self):
        for where in ('read','record'):
            clock=[0]
            def read():
                if where=='read':clock[0]=901
                return snap()
            def record(e):
                if where=='record':clock[0]=901
            with self.assertRaises(TimeoutError):
                w.quick_blockers(None,900,record,clock=lambda:clock[0],probe=read)
    def agent(self,mode):
        f=fixtures.Agent();f.setUp()
        clock=[0]
        with tempfile.TemporaryDirectory() as d,ExitStack() as st:
            j,t,o=f.fixture(st,root=Path(d))
            st.enter_context(patch.object(a,'time',SimpleNamespace(monotonic=lambda:clock[0])))
            st.enter_context(patch.object(a,'exact_authority',return_value={'body':'review fixture'}))
            st.enter_context(patch.object(a,'unique_source'))
            st.enter_context(patch.object(a,'check_resources',return_value=snap()))
            def quick(**kw):
                if mode=='late_quick':clock[0]=901
                return []
            st.enter_context(patch.object(a,'check_resources_once',side_effect=quick))
            if mode=='late_reservation':
                settle=a.settle
                def late(*args,**kw):
                    r=settle(*args,**kw);clock[0]=901;return r
                st.enter_context(patch.object(a,'settle',side_effect=late))
            def post_fixture(*args):
                self.assertEqual(args[3],'DISPATCH_REQUEST')
                clock[0]=901
                return {'id':101,'body':'fixture request'}
            post=st.enter_context(patch.object(a,'post_event',side_effect=post_fixture))
            controller=st.enter_context(patch.object(l,'controller'))
            with self.assertRaises((ValueError,TimeoutError)):
                a.run(f.head,f.tree,123)
            controller.assert_not_called();self.assertFalse(t.exists());self.assertFalse(o.exists())
            if mode=='late_request':
                self.assertEqual(post.call_count,1)
                self.assertEqual(json.loads((j/'request.json').read_bytes())['id'],101)
                self.assertFalse((j/'claim.json').exists())
                self.assertEqual(json.loads((j/'terminal.json').read_bytes())['phase'],'claim')
            else:
                post.assert_not_called();self.assertFalse(j.exists())
    def test_late_quick_no_journal(self):self.agent('late_quick')
    def test_immediate_reservation_guard(self):self.agent('late_reservation')
    def test_late_request_receipt_preserved_no_claim(self):self.agent('late_request')
    def wrapper(self,mode):
        clock=[0]
        with tempfile.TemporaryDirectory() as d,ExitStack() as st:
            o=Path(d)/'out'
            st.enter_context(patch.object(l,'time',SimpleNamespace(monotonic=lambda:clock[0])))
            st.enter_context(patch.object(l,'check_interpreter'))
            st.enter_context(patch.object(l,'authenticate',return_value=True))
            st.enter_context(patch.object(l,'verify_stage',return_value=True))
            st.enter_context(patch.object(l,'history_snapshot',return_value=(b'',b'')))
            def unique(*args):
                if mode=='uniqueness':clock[0]=901
                return {}
            st.enter_context(patch.object(l,'no_unit_or_worker',side_effect=unique))
            durable=l.durable_json
            def write(path,value):
                durable(path,value)
                if Path(path).name=='controller-attempt.json':clock[0]=901
            if mode=='fsync':st.enter_context(patch.object(l,'durable_json',side_effect=write))
            run=st.enter_context(patch.object(l.subprocess,'run'))
            t=dict(batch=l.SUCCESSOR_BATCH,unit=l.SUCCESSOR_BATCH,holder='r38-r3-el03-controller')
            with self.assertRaisesRegex(ValueError,'admission deadline'):
                l.controller(t,'fixture',None,o,resource_check=lambda:snap(),quick_check=lambda:[],deadline=900,record=lambda x:None)
            run.assert_not_called()
            if mode=='uniqueness':self.assertFalse(o.exists())
            else:
                self.assertTrue((o/'controller-attempt.json').exists())
                self.assertEqual(json.loads((o/'controller-terminal.json').read_text())['status'],'HOLD_NO_REPLAY')
    def test_late_uniqueness_no_output_or_wrapper(self):self.wrapper('uniqueness')
    def test_late_fsync_no_wrapper(self):self.wrapper('fsync')
