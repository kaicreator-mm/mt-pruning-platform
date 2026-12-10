import unittest
from test_eval_ledger import Tests as LedgerFixture
from training_ledger import canonical,sha
from semantic_review import build,seal,reconcile


class Tests(unittest.TestCase):
    def setUp(self):
        self.f=LedgerFixture();self.f.setUp();self.addCleanup(self.f.tearDown)
        self.sources={g:'synthetic source '+g for g in self.f.rows}
        self.key=b'x'*32
    def complete(self):
        for _ in range(8):self.f.run_next()
    def args(self,role='calibration'):
        return dict(role=role,trusted_terminal=self.f.l.scan()[1],trusted_sources_sha=sha(canonical(self.sources)))
    def packet(self,role='calibration'):
        return build(self.f.l,self.f.rows,self.sources,self.key,**self.args(role))
    def test_both_roles_blind_and_reconcile(self):
        self.complete();all_ids=set()
        for role in ('calibration','selection'):
            p,m=self.packet(role)
            self.assertEqual(len(p['groups']),2)
            self.assertNotIn('depth3',str(p));self.assertNotIn('control',str(p));self.assertNotIn('score',str(p))
            js=[dict(candidate_id=c['candidate_id'],judgment={'fixture':i}) for i,c in enumerate(c for g in p['groups'] for c in g['candidates'])]
            self.assertFalse(all_ids & {j['candidate_id'] for j in js});all_ids.update(j['candidate_id'] for j in js)
            cov=seal(p,js)
            r=reconcile(self.f.l,self.f.rows,self.sources,self.key,js,**self.args(role),trusted_packet_sha=sha(canonical(p)),trusted_map_sha=sha(canonical(m)),trusted_coverage_sha=sha(canonical(cov)))
            self.assertEqual(len(r['records']),4);self.assertEqual({x['arm'] for x in r['records']},{'control','depth3'})
            self.assertTrue(all(x['role']==role for x in r['records']))
            self.assertEqual(r['status'],'IDENTITY_COVERAGE_ONLY_NOT_SEMANTIC_ACCEPTANCE')
    def test_incomplete_and_wrong_pins(self):
        self.f.run_next()
        with self.assertRaisesRegex(ValueError,'terminal'):self.packet()
        for _ in range(7):self.f.run_next()
        args=self.args();args['trusted_sources_sha']='0'*64
        with self.assertRaisesRegex(ValueError,'source'):build(self.f.l,self.f.rows,self.sources,self.key,**args)
        self.f.rows['1']['reference']='changed'
        with self.assertRaisesRegex(ValueError,'row/source'):self.packet()
    def test_judgment_drift(self):
        self.complete();p,m=self.packet()
        js=[dict(candidate_id=c['candidate_id'],judgment={'fixture':i}) for i,c in enumerate(c for g in p['groups'] for c in g['candidates'])]
        with self.assertRaises(ValueError):seal(p,js[:-1])
        with self.assertRaises(ValueError):seal(p,js+[js[0]])
        cov=seal(p,js);js[0]['judgment']['fixture']=99
        with self.assertRaisesRegex(ValueError,'receipt drift'):reconcile(self.f.l,self.f.rows,self.sources,self.key,js,**self.args(),trusted_packet_sha=sha(canonical(p)),trusted_map_sha=sha(canonical(m)),trusted_coverage_sha=sha(canonical(cov)))

if __name__=='__main__':unittest.main()
