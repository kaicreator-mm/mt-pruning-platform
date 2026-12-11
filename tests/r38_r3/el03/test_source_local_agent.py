import json,unittest,copy, tempfile
from pathlib import Path
from unittest.mock import patch
import live_entry as l
import source_local_agent as a
class Tests(unittest.TestCase):
    def setUp(self):
        self.old=Path('v2-authoritative.json').read_bytes()
        self.raw=Path('v4-proposal.json').read_bytes()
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
if __name__=='__main__':unittest.main()
