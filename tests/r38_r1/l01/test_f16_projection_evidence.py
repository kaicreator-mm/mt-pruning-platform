import hashlib,json,pathlib,unittest
D=pathlib.Path(__file__).resolve().parents[3]/'docs/research/r38-r1/l01'
def read(n):return json.loads((D/n).read_text())
def sha(n):return hashlib.sha256((D/n).read_bytes()).hexdigest()
class ProjectionEvidence(unittest.TestCase):
 def test_exact_input_and_default_bridge(self):
  x=read('f16-probe-result.json');p=read('f16-probe-plan.json')
  self.assertEqual(x['plan_sha256'],sha('f16-probe-plan.json'))
  self.assertEqual(p['trace_result_sha256'],sha('attention-trace-result.json'))
  self.assertEqual(p['shapes'],[1,25,29])
  self.assertEqual(sum(len(v['default']['actual_trace_match']) for v in x['rows'].values()),12)
  self.assertTrue(all(r['bit_exact'] for v in x['rows'].values() for r in v['default']['actual_trace_match'].values()))
 def test_local_f32_and_padded(self):
  x=read('f16-probe-result.json')
  for v in x['rows'].values():
   for n in ('25','29'):
    self.assertGreater(v['default']['shape_vs_1'][n]['relative_l2'],.0002)
    self.assertLess(v['f32_acc']['shape_vs_1'][n]['relative_l2'],2e-7)
    self.assertEqual(v['f32_acc']['shape_vs_1'][n],v['f32_weight']['shape_vs_1'][n])
    self.assertTrue(v['padded32']['shape_vs_1'][n]['bit_exact'])
  self.assertEqual(x['model_repair'],'NOT_ESTABLISHED')
 def test_full_model_failure(self):
  x=read('attn-f32-witness-result.json');p=read('attn-f32-witness-plan.json')
  self.assertEqual(x['plan_sha256'],sha('attn-f32-witness-plan.json'));self.assertEqual(p['absolute_rel_l2_limit'],.02)
  self.assertEqual(p['isolated_probe_result_sha256'],sha('f16-probe-result.json'))
  self.assertEqual(x['gates'],dict(off_exact=True,candidate_absolute=False,candidate_reset_rewind=True,candidate_memory=True))
  self.assertTrue(all(r['chunk_token']['relative_l2']>.02 for r in x['arms']['on']['rows']))
  self.assertLess(x['arms']['on']['rows'][0]['chunk_token']['relative_l2'],x['arms']['off']['rows'][0]['chunk_token']['relative_l2'])
  self.assertGreater(x['arms']['on']['rows'][1]['chunk_token']['relative_l2'],x['arms']['off']['rows'][1]['chunk_token']['relative_l2'])
  self.assertFalse(x['original_cache_gate_waived']);self.assertEqual(x['extension_parity'],'NOT_RUN');self.assertEqual(x['model_quality'],'NOT_RUN')
 def test_build_binding(self):
  p=read('attn-f32-build-result.json');w=read('attn-f32-witness-plan.json')
  self.assertEqual(p['plan_sha256'],sha('attn-f32-build-plan.json'))
  self.assertEqual(p['library_sha256'],w['candidate_lib_sha256'])
 def test_experience_bound(self):
  x=read('experience-f16-router.json')
  self.assertEqual(len(x['records']),4);self.assertEqual(len({r['id'] for r in x['records']}),4)
  for r in x['records']:
   self.assertEqual(r['evidence_sha256'],{n:sha(n) for n in r['evidence']})
  self.assertEqual(x['status'],'ACTUAL_EVIDENCE_BOUND_TASK_LOCAL_PENDING_CANONICAL_CLOSEOUT')
if __name__=='__main__':unittest.main()
