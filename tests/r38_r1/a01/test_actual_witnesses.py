import collections,hashlib,json,pathlib,unittest
ROOT=pathlib.Path(__file__).resolve().parents[3]
D=ROOT/'docs/research/r38-r1/a01'
def read(name):return json.loads((D/name).read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
class ActualWitnesses(unittest.TestCase):
    def test_exact_host_assets(self):
        s=read('source-host-result.json')
        self.assertEqual(len(s['asset_matches']),14)
        self.assertTrue(s['all_asset_identities_match'])
        self.assertTrue(all(x['sha256']==x['expected_sha256'] and x['match'] for x in s['asset_matches']))
        self.assertEqual(s['fit_reconstruction']['fit_verified'],110)
        self.assertEqual(s['new_data_admission'],0)
    def test_actual_public_overlap(self):
        s=read('source-host-result.json')['public_alt_overlap']
        self.assertEqual(s['train_articles'],1698)
        self.assertEqual(s['collision_group_count'],0)
        self.assertTrue(all(x['candidate_rows']==988 for x in s['metrics'].values()))
    def test_exact_core_request_binding(self):
        p=read('public-candidate-pool.json')
        t=read('candidate-tokenization.json')
        self.assertEqual(t['candidate_pool_sha256'],sha(D/'public-candidate-pool.json'))
        want={r['group']:r for r in p['candidates'] if r['phase']=='core'}
        actual={r['group']:r for r in t['rows']}
        self.assertEqual(len(actual),144);self.assertEqual(set(want),set(actual))
        for k,r in actual.items():
            for field in ('row','role','direction','source_sha256','reference_sha256','status'):
                self.assertEqual(r[field],want[k][field])
            self.assertLessEqual(r['prompt_tokens']+640,2048)
        self.assertEqual(t['context_limit_holds'],[])
        self.assertEqual(t['new_data_admission'],0)
    def test_exposure_correction(self):
        e=read('public-candidate-pool.json')['historical_exposure']
        self.assertEqual(e['actual_d02_attempted_rows'],253)
        self.assertEqual(e['actual_d02_attempted_articles'],167)
        self.assertEqual(e['actual_unused_count'],18)
        self.assertEqual(len(e['actual_unused_joint_reserve']),18)
if __name__=='__main__':unittest.main()
