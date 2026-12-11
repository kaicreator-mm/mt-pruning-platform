import json,unittest
from live_entry import legacy_lease_json,matching_release,claim_data
class Tests(unittest.TestCase):
    def test_known_serializer(self):
        self.assertEqual(legacy_lease_json('{"mt_units":"""","x":1}')['mt_units'],'')
        self.assertEqual(legacy_lease_json('{"locks":""FREE /a FREE /b"","mt_active_units":"""","x":1}')["locks"],'FREE /a FREE /b')
        with self.assertRaises(json.JSONDecodeError):legacy_lease_json('{"other":""""}')
    def events(self):
        t=dict(batch='r38-r3-el03-fixture',unit='r38-r3-el03-fixture',holder='fixture')
        base=dict(**t,project='mt-pruning-platform',kind='gpu')
        a=dict(**base,event='acquire',max_minutes=120,gpu_used_mib=0)
        r=dict(**base,event='release',tree_terminated=True,control_pid='0',sub_state='exited',wall_ms=10,rc=0)
        return t,a,r
    def test_release_one_only(self):
        t,a,r=self.events();lines=[json.dumps(x,separators=(',',':')) for x in (a,r)]
        self.assertEqual(matching_release(t,lines)['rc'],0)
        with self.assertRaisesRegex(ValueError,'one acquire'):matching_release(t,lines+lines)
        r['tree_terminated']=False
        with self.assertRaisesRegex(ValueError,'release tree'):matching_release(t,[lines[0],json.dumps(r,separators=(',',':'))])
    def test_claim_envelope(self):
        d={'event':'DISPATCH_CLAIMED'}
        body='<!-- ads:github -->\n```yaml\n'+json.dumps(dict(schema='ads/github/v3',kind='event',data=d))+'\n```'
        self.assertEqual(claim_data(body),d)
        with self.assertRaises(ValueError):claim_data('fixture')
    def test_worker_and_controller_are_distinct(self):
        from live_entry import CONTROLLER_PYTHON,WORKER_PYTHON
        self.assertEqual(str(CONTROLLER_PYTHON),'/usr/bin/python3')
        self.assertTrue(str(WORKER_PYTHON).startswith('/home/cc/.cache/mt-pruning/'))
        self.assertNotEqual(CONTROLLER_PYTHON,WORKER_PYTHON)
