import hashlib,json,pathlib,unittest
D=pathlib.Path(__file__).resolve().parents[3]/'docs/research/r38-r1/n02'
def read(n):return json.loads((D/n).read_text())
def sha(n):return hashlib.sha256((D/n).read_bytes()).hexdigest()
class Export(unittest.TestCase):
 def test_export_identity(self):
  r=read('trained-export-result.json');m=read('trained-export-manifest.json')
  self.assertEqual(r['export_manifest_sha256'],sha('trained-export-manifest.json'))
  self.assertEqual(r['export_assets'],m['assets']);self.assertEqual(m['updates'],2)
  self.assertEqual(r['source_stdout_sha256'],sha('trained-export-stdout.log'))
  self.assertEqual(r['source_stderr_sha256'],sha('trained-export-stderr.log'))
  self.assertTrue(r['frozen_buffer_versions_unchanged'])
  self.assertEqual(m['native_load'],'NOT_RUN');self.assertEqual(r['model_quality'],'NOT_RUN')
 def test_panel(self):
  p=read('prospective-panel-plan.json');self.assertEqual(p['status'],'FROZEN_PROSPECTIVE_PANEL_NO_OUTPUT')
  self.assertEqual(len({r['group'] for r in p['rows']}),4)
  self.assertEqual(sum(len(r['positions']) for r in p['rows']),103)
  for r in p['rows']:
   self.assertEqual(r['positions'],sorted(set(r['positions'])))
   self.assertTrue(set(r['rewind_positions'])<=set(r['positions']))
 def test_experience_binding(self):
  e=read('experience-trained-export.json')
  for n,h in e['evidence_sha256'].items():self.assertEqual(sha(n),h)
if __name__=='__main__':unittest.main()
