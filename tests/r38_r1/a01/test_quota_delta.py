import json,pathlib,collections,unittest
D=pathlib.Path(__file__).resolve().parents[3]/'docs/research/r38-r1/a01'
def read(n):return json.loads((D/n).read_text())
class QuotaDelta(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.q=read('quota-replacement-candidate.json');cls.h=read('quota-source-host-result.json')
 def test_receipt_exact_counts(self):
  self.assertEqual(self.q['review_tally'],{'ACCEPT_RESEARCH_REFERENCE':108,'HOLD':47,'REJECT':15,'NOT_REVIEWED_RESERVE':4})
  self.assertEqual(len(self.q['inherited_proposed_rows']),107)
  self.assertEqual(sorted(int(r['i']) for r in self.q['all_reviewed_or_reconstructed_exposure']),list(range(174)))
 def test_exact_quota(self):
  self.assertEqual(sum(x['missing'] for x in self.q['shortfalls']),37)
  for x in self.q['queues']:self.assertEqual(len(x['candidates']),2*x['vacancies']+1)
 def test_isolated_reserve(self):
  p=read('public-candidate-pool.json')
  g=[r['group'] for q in self.q['queues'] for r in q['candidates']]
  self.assertEqual(len(g),83);self.assertEqual(len(set(g)),83)
  self.assertTrue(set(g)<={x['group'] for x in p['reserve']})
  self.assertFalse(set(g)&{x['group'] for x in self.q['all_reviewed_or_reconstructed_exposure']})
  self.assertFalse(set(g)&{x['group'] for x in p['candidates']})
 def test_queue_witness(self):
  c=read('quota-review-reconstruction.json')
  self.assertEqual(c['candidate_count'],83);self.assertEqual(c['vacancies'],37);self.assertEqual(c['admitted'],0)
 def test_tokenization_actual(self):
  t=self.h['tokenization'];self.assertEqual(t['row_count'],113);self.assertEqual(t['context_limit_holds'],[])
  actual={r['group']:r for r in t['rows']}
  want=[r for q in self.q['queues'] for r in q['candidates']]
  for r in want:
   a=actual[r['group']]
   for k in ('direction','source_sha256','reference_sha256'):self.assertEqual(a[k],r[k])
   self.assertEqual(a['role'],r['proposed_role'])
  self.assertTrue(all(r['prompt_tokens']+640<=2048 for r in t['rows']))
 def test_tico_alt_scope(self):
  x=self.h['tico_alt_overlap'];self.assertEqual(x['train_articles'],1698);self.assertEqual(x['collision_group_count'],0)
  self.assertTrue(all(v['candidate_groups']==30 for v in x['stats'].values()))
 def test_no_false_admission(self):
  self.assertEqual(self.h['new_data_admitted'],0);self.assertEqual(self.q['counts']['new_admitted'],0)
  self.assertTrue(all(r['status']=='CANDIDATE_ONLY_REPLACEMENT_NOT_REVIEWED' for q in self.q['queues'] for r in q['candidates']))
if __name__=='__main__':unittest.main()
