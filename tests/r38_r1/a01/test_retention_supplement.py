import collections,json,pathlib,unittest
ROOT=pathlib.Path(__file__).resolve().parents[3]
D=ROOT/'docs/research/r38-r1/a01'
class Supplement(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x=json.loads((D/'retention-supplement-candidate.json').read_text())
        cls.r=cls.x['representative_candidates']
    def test_pair_count_and_license_exclusions(self):
        self.assertEqual(self.x['paired_original_ids'],3071)
        self.assertEqual(self.x['structurally_eligible_pivot_pairs'],2930)
        self.assertEqual(self.x['rejected_pair_reasons']['UNCLEAR_ORIGINAL_LICENSE_PUBLIC'],141)
    def test_document_isolation(self):
        self.assertEqual(len(self.r),30)
        for field in ('document_urls','document_prefixes'):
            ids=[i for row in self.r for i in row[field]]
            self.assertEqual(len(ids),len(set(ids)))
    def test_group_role_balance(self):
        c=collections.Counter((x['direction'],x['proposed_role']) for x in self.r)
        for d in ('my-zh','zh-my'):
            self.assertEqual(c[(d,'retention_supplement')],8)
            self.assertEqual(c[(d,'retention_reserve')],7)
    def test_no_admission(self):
        self.assertTrue(all(r['status']=='CANDIDATE_ONLY_RETENTION_SUPPLEMENT' for r in self.r))
        self.assertTrue(all(r['source_surface']['digit'] for r in self.r))
    def test_core_unchanged(self):
        p=json.loads((D/'public-candidate-pool.json').read_text())
        self.assertEqual(p['counts']['core_allocated'],144)
        self.assertEqual(p['counts']['admitted'],0)
        self.assertFalse({r['group'] for r in self.r}&{r['group'] for r in p['candidates']+p['reserve']})
    def test_reconstruction(self):
        x=json.loads((D/'review-identity-reconstruction.json').read_text())
        self.assertEqual(x['source_reference_hashes_verified'],174)
        self.assertEqual(x['admitted'],0)
if __name__=='__main__':unittest.main()
