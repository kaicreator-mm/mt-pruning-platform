import json,unittest,copy, tempfile
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import live_entry as l
import source_local_agent as a
class Tests(unittest.TestCase):
    def setUp(self):
        self.old=Path('v2-authoritative.json').read_bytes()
        self.raw=Path('v7-proposal.json').read_bytes()
        self.q=a.proposal(self.raw,self.old)
        self.head='a'*40;self.tree='b'*40
    def validate(self,q):
        # Test only, bind imported location to the reviewed source-stage path.
        with patch.object(l,'__file__',str(l.SUCCESSOR_STAGE/'live_entry.py')):
            return a.preclaim_ticket(q,self.head,self.tree,123,'c'*64)
    def test_complete_ticket_and_float(self):
        raw=self.validate(self.q);t=a.strict(raw)
        self.assertIs(type(t['bundle']['plan']['rtol']),float)
        self.assertIn(b'"rtol": 0.0',raw)
        self.assertEqual(t['claim_id'],0)
        self.assertEqual(a.validate_plan(t['bundle']['plan']),l.PLAN_SHA)
    def test_integer_regression(self):
        q=copy.deepcopy(self.q);q['bundle']['plan']['rtol']=0;q['bundle_sha256']=a.sha(a.canonical(q['bundle']))
        with self.assertRaises(ValueError):a.proposal(a.canonical(q),self.old)
        with self.assertRaises(ValueError):self.validate(q)
    def test_plan_or_caps_drift(self):
        for k,v in [('caps',dict(arms=5,rows=2,updates=0,free_generation=0)),('lease_minutes',121)]:
            q=copy.deepcopy(self.q);q[k]=v
            with self.assertRaises(ValueError):a.proposal(a.canonical(q),self.old)
    def test_stage_drift(self):
        q=copy.deepcopy(self.q);q['bundle']['fit_source']='/wrong';q['bundle_sha256']=a.sha(a.canonical(q['bundle']))
        with self.assertRaises(ValueError):a.proposal(a.canonical(q),self.old)
    def test_preclaim_ticket_is_inert(self):
        with patch.object(a,'api_post') as post,patch.object(l,'controller') as controller,patch.object(l,'authenticate') as auth:
            self.validate(self.q);post.assert_not_called();controller.assert_not_called();auth.assert_not_called()
    def test_exclusive_durable_ticket(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'ticket';a.durable_bytes(p,b'one')
            with self.assertRaises(FileExistsError):a.durable_bytes(p,b'two')
            self.assertEqual(p.read_bytes(),b'one')
    def run_fixture(self,mode):
        with tempfile.TemporaryDirectory() as d, ExitStack() as st:
            root=Path(d);journal=root/'journal';ticket=root/'ticket';out=root/'out'
            for name,value in [('JOURNAL',journal),('TICKET',ticket),('OUTPUT',out)]:
                st.enter_context(patch.object(a,name,value))
            st.enter_context(patch.object(l,'__file__',str(l.SUCCESSOR_STAGE/'live_entry.py')))
            st.enter_context(patch.object(l,'check_interpreter'))
            st.enter_context(patch.object(a,'DRAFT_ONLY',False))
            st.enter_context(patch.object(a.Path,'read_text',return_value='/user.slice/'+a.AGENT_UNIT+'.service'))
            st.enter_context(patch.object(a,'raw_git',side_effect=lambda path,head:self.old if head==a.V2_HEAD else self.raw))
            st.enter_context(patch.object(a,'exact_authority',return_value={'body':'review fixture'}))
            st.enter_context(patch.object(l,'verify_stage',return_value=True))
            st.enter_context(patch.object(a,'unique_source'))
            resource=st.enter_context(patch.object(a,'check_resources',return_value={'gpu_used_mib':0}))
            quick=st.enter_context(patch.object(a,'check_resources_once',return_value=[]))
            event=st.enter_context(patch.object(a,'post_event',side_effect=[{'id':101,'body':'request fixture'},{'id':102,'body':'claim fixture'}]))
            def execute(t,p,h,o,*,resource_check,quick_check,deadline,record):
                self.assertTrue(resource_check())
                self.assertEqual(quick_check(),[])
                self.assertTrue(deadline>0)
                self.assertEqual(a.sha(p.read_bytes()),h)
                self.assertEqual(t['claim_id'],102)
                self.assertTrue((journal/'invocation.json').exists())
                o.mkdir();(o/'controller-terminal.json').write_bytes(b'{}')
                return 0
            controller=st.enter_context(patch.object(l,'controller',side_effect=execute))
            if mode=='busy':
                resource.side_effect=ValueError('busy')
                with self.assertRaises(ValueError):a.run(self.head,self.tree,123)
                self.assertFalse(journal.exists());event.assert_not_called();controller.assert_not_called()
            elif mode=='ambiguous':
                event.side_effect=TimeoutError('ambiguous POST')
                with self.assertRaises(TimeoutError):a.run(self.head,self.tree,123)
                self.assertTrue((journal/'reservation.json').exists())
                self.assertEqual(json.loads((journal/'terminal.json').read_bytes())['phase'],'request')
                controller.assert_not_called();self.assertFalse(ticket.exists())
                with self.assertRaises(FileExistsError):a.run(self.head,self.tree,123)
                self.assertEqual(event.call_count,1)
            else:
                self.assertEqual(a.run(self.head,self.tree,123),0)
                self.assertEqual(event.call_count,2);controller.assert_called_once()
                self.assertEqual(resource.call_count,3)
                self.assertEqual(quick.call_count,3)
                self.assertEqual(json.loads((journal/'terminal.json').read_bytes())['status'],'CONTROLLER_RETURNED_NO_REPLAY')
                with self.assertRaises(FileExistsError):a.run(self.head,self.tree,123)
                self.assertEqual(event.call_count,2);controller.assert_called_once()
    def test_unbound_candidate_cannot_dispatch(self):
        with patch.object(a,'DRAFT_ONLY',True),patch.object(a,'api_post') as post:
            with self.assertRaisesRegex(ValueError,'unbound successor draft'):a.run(self.head,self.tree,123)
            post.assert_not_called()
    def test_source_local_single_invocation(self):self.run_fixture('success')
    def test_busy_preclaim_no_attempt(self):self.run_fixture('busy')
    def test_ambiguous_post_no_replay(self):self.run_fixture('ambiguous')
if __name__=='__main__':unittest.main()
