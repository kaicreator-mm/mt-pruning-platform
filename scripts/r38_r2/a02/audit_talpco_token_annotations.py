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
 # Explicit EOS-delimited records. Numeric content is not an ID boundary.
 records={};block=[]
 for line in lines:
  if line!='<EOS>':block.append(line);continue
  assert len(block)>=2 and block[0].isascii() and block[0].isdecimal()
  assert block[0] not in records
  records[block[0]]=block[1:];block=[]
 assert not block
 statuses=C.Counter();bad=[];token_counts=[]
 for r in raw:
  if len(r)!=2:statuses['raw_malformed']+=1;continue
  ts=records.get(r[0])
  if ts is None:statuses['annotation_missing']+=1;bad.append(r[0]);continue
  a,b=norm(r[1]),norm(''.join(ts))
  if not ts or not a or a!=b:
   statuses['normalized_mismatch']+=1;bad.append(r[0]);continue
  statuses['normalized_reconstruction_exact']+=1;token_counts.append(len(ts))
 return {'status':'ACTUAL_TOKEN_ANNOTATION_INTEGRITY_NOT_ADMISSION','receipt_sha256':sha(receipt),'raw_ids':len(ids),'ordered_id_boundaries':sum(i in records for i in ids),'eos_records':len(records),'annotation_only_ids':sorted(set(records)-set(ids)),'previous_parser_negative':'Preserved previous commit b4cf5e26da9ab090641e94d70cb1dfa04169abc8: omitted EOS stripping, not evidence of corpus corruption','token_file_lines':len(lines),'counts':dict(statuses),'mismatch_ids':bad,'matched_annotation_tokens':sum(token_counts),'min_tokens':min(token_counts,default=0),'max_tokens':max(token_counts,default=0),'limits':'EOS-delimited publisher ID reconstruction; exact normalized concatenation only, not independent segmentation accuracy or semantic correctness. Mismatch records not eligible as segmentation references; do not treat numeric tokens as delimiters. No raw text exported, no index or training/held access, no role admission.','new_fit_groups_admitted':0,'new_eval_groups_admitted':0,'new_model_calls':0,'new_updates':0}
if __name__=='__main__':P.Path(sys.argv[3]).write_text(json.dumps(run(P.Path(sys.argv[1]),P.Path(sys.argv[2])),indent=2)+'\n')
