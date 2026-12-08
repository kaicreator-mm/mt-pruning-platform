"""Reconstruct bounded replacement queues, without admitting or leaking raw text."""
import argparse,csv,hashlib,io,json
from pathlib import Path
from prepare_quota_replacements import build
from prepare_candidate_pool import text_sha,norm
def reconstruct(root,source_dir):
 a=root/'docs/research/r38-r1/a01'
 saved=json.loads((a/'quota-replacement-candidate.json').read_text())
 actual=build(root,source_dir)
 assert saved==actual
 raw=(source_dir/'burmese-chinese.csv').read_bytes()
 pairs=list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))));col={'my':'burmese','zh':'chinese'}
 out=[]
 for q in saved['queues']:
  rows=[]
  for r in q['candidates']:
   p=pairs[r['row']-1];s,t=r['direction'].split('-')
   source=p[col[s]].strip();ref=p[col[t]].strip()
   assert text_sha(source)==r['source_sha256'] and text_sha(ref)==r['reference_sha256']
   assert text_sha(norm(source))==r['source_normalized_sha256'] and text_sha(norm(ref))==r['reference_normalized_sha256']
   rows.append(dict(r,source=source,reference=ref))
  out.append(dict(direction=q['direction'],role=q['role'],vacancies=q['vacancies'],candidates=rows))
 return out
def main():
 p=argparse.ArgumentParser();p.add_argument('source_dir',type=Path);p.add_argument('--queue',type=int);p.add_argument('--start',type=int,default=0);p.add_argument('--count',type=int,default=4);a=p.parse_args()
 root=Path(__file__).resolve().parents[3];q=reconstruct(root,a.source_dir)
 if a.queue is None:out={'status':'REPLACEMENT_IDENTITIES_RECONSTRUCTED_NOT_ADMISSION','queues':len(q),'candidate_count':sum(len(x['candidates']) for x in q),'vacancies':sum(x['vacancies'] for x in q),'admitted':0}
 else:
  if not 0<=a.queue<len(q) or a.start<0 or not 1<=a.count<=8:p.error('bounded queue range required')
  x=q[a.queue];out=dict(direction=x['direction'],role=x['role'],vacancies=x['vacancies'],candidates=x['candidates'][a.start:a.start+a.count])
 print(json.dumps(out,ensure_ascii=False,sort_keys=True,indent=2))
if __name__=='__main__':main()
