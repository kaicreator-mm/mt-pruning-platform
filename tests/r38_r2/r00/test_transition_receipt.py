import hashlib,json,pathlib,unittest
ROOT=pathlib.Path(__file__).resolve().parents[3]
D=ROOT/'docs/research/r38-r2';A=D/'activation'
def read(p):return json.loads(p.read_text())
class Transition(unittest.TestCase):
 def test_exact_evidence(self):
  r=read(D/'r00/result.json')
  for n,h in r['source_hashes'].items():self.assertEqual(hashlib.sha256((A/n).read_bytes()).hexdigest(),h)
  self.assertEqual(r['new_updates'],0);self.assertEqual(r['new_free_generation_requests'],0);self.assertEqual(r['model_qualified'],0)
 def test_old_preserved(self):
  old=read(A/'r1-native-before.json');new=read(A/'r1-native-after.json')
  self.assertEqual(set(old),set(new));self.assertEqual(len(old),20)
  for k,v in old.items():
   self.assertEqual(sorted(v['blocked_by']),new[k]['blocked_by']);self.assertEqual(sorted(v['blocking']),new[k]['blocking']);self.assertEqual(v['state'],new[k]['state'])
  self.assertEqual(sum(v['disposition']=='INHERITED_TERMINAL' for v in new.values()),5)
  self.assertEqual(sum(v['disposition'].startswith('PARKED') for v in new.values()),15)
  self.assertEqual(new['L01']['superseded'],7530917327);self.assertEqual(new['N02']['superseded'],7530918563)
 def test_native_graph(self):
  rb=read(A/'native-readback.json');dag=read(D/'task-dag.json');m=read(A/'native-map.json')
  self.assertEqual(len(rb),23);self.assertEqual(len(m),23)
  f={(m[d['task']]['number'],m[t['id']]['number']) for t in dag['tasks'] for d in t['dependencies']}
  self.assertEqual(len(f),53)
  self.assertEqual(f,{(a,v['issue']) for v in rb.values() for a in v['blocked_by']})
  self.assertEqual(f,{(v['issue'],b) for v in rb.values() for b in v['blocking']})
 def test_attempts(self):
  x=read(A/'r1-attempt-accounting.json')
  self.assertEqual(len(x['release_records']),37);self.assertEqual(x['matched_acquisition_count'],37)
  self.assertTrue(all(v['tree_terminated'] for v in x['release_records']))
  self.assertEqual(sum(v['steps'] for v in x['known_update_receipts']),8)
  self.assertEqual(hashlib.sha256(x['raw_history_text'].encode()).hexdigest(),x['raw_sha256'])
if __name__=='__main__':unittest.main()
