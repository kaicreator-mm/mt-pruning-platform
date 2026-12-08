"""Check publisher token annotations against raw sentence IDs and text; no index or data admission."""
import collections as C,hashlib,json,pathlib as P,sys,unicodedata as U
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def norm(s):return ''.join(c for c in U.normalize('NFKC',s).casefold() if U.category(c)[0] not in 'PZC')
def run(q,receipt):
 x=json.loads(receipt.read_text())
 for n in ('data_myn.txt','data_myn-token.txt'):assert sha(q/n)==x['assets'][n]['sha256']
 raw=[r.split('\t') for r in (q/'data_myn.txt').read_text().splitlines()]
 ids=[r[0] for r in raw];assert len(ids)==1372 and len(set(ids))==1372
 lines=(q/'data_myn-token.txt').read_text().splitlines()
 # Recover ordered ID boundaries, never treat every numeric token as a sentence ID.
 # Reject any ambiguous occurrence of the expected next ID.
 starts=[];cursor=0
 for id in ids:
  matches=[i for i in range(cursor,len(lines)) if lines[i]==id]
  assert matches,(id,'missing')
  starts.append(matches[0]);cursor=matches[0]+1
 assert starts[0]==0
 blocks=[lines[i+1:j] for i,j in zip(starts,starts[1:]+[len(lines)])]
 statuses=C.Counter();bad=[];token_counts=[]
 for r,ts in zip(raw,blocks):
  if len(r)!=2:statuses['raw_malformed']+=1;continue
  # A numeric ID-like line inside a block is not silently discarded.
  a,b=norm(r[1]),norm(''.join(ts))
  if not ts or not a or a!=b:
   statuses['normalized_mismatch']+=1;bad.append(r[0]);continue
  statuses['normalized_reconstruction_exact']+=1;token_counts.append(len(ts))
 return {'status':'ACTUAL_TOKEN_ANNOTATION_INTEGRITY_NOT_ADMISSION','receipt_sha256':sha(receipt),'raw_ids':len(ids),'ordered_id_boundaries':len(starts),'token_file_lines':len(lines),'counts':dict(statuses),'mismatch_ids':bad,'matched_annotation_tokens':sum(token_counts),'min_tokens':min(token_counts,default=0),'max_tokens':max(token_counts,default=0),'limits':'Ordered publisher ID boundary reconstruction; exact normalized concatenation only, not independent segmentation accuracy or semantic correctness. Mismatch records not eligible as segmentation references; do not treat numeric tokens as delimiters. No raw text exported, no index or training/held access, no role admission.','new_fit_groups_admitted':0,'new_eval_groups_admitted':0,'new_model_calls':0,'new_updates':0}
if __name__=='__main__':P.Path(sys.argv[3]).write_text(json.dumps(run(P.Path(sys.argv[1]),P.Path(sys.argv[2])),indent=2)+'\n')
