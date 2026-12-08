"""Public source intake only, never fit, index, evaluate or export text."""
import collections as C, hashlib,json,pathlib as P,sys,unicodedata as U,statistics as S
PIN={'data_myn.txt':'9aaa24c213396dc2356335679c1f5514f79cf570','data_myn-token.txt':'f2dd669aef18491c778b1a0d1fd2bb92b9f56627','data_jpn.txt':'1760abbe06f0482c204275b011782a62d16a139f','readme.md':'fa93acd626e8afbd4070515e7a3dc5f35de2152a'}
def norm(s):return ''.join(c for c in U.normalize('NFKC',s).casefold() if U.category(c)[0] not in 'PZC')
def sha(s):return hashlib.sha256(s.encode()).hexdigest()
def audit(q,contract):
 raw={k:(q/k).read_bytes() for k in PIN}
 for k,b in raw.items():assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==PIN[k]
 assert 'CC BY 4.0' in raw['readme.md'].decode()
 a=[l.split('\t') for l in raw['data_myn.txt'].decode().splitlines()];b=[l.split('\t') for l in raw['data_jpn.txt'].decode().splitlines()]
 assert len(a)==len(b)==1372 and [r[0] for r in a]==[r[0] for r in b] and len({r[0] for r in a})==1372
 assert all(len(r)==2 for r in b)
 malformed=[r[0] for r in a if len(r)!=2]
 clean=[r for r in a if len(r)==2 and norm(r[1])]
 freq=C.Counter(sha(norm(r[1])) for r in clean)
 roles=C.defaultdict(set)
 for r in json.loads(contract.read_text())['rows']:
  for field in ('source_normalized_sha256','reference_normalized_sha256','target_normalized_sha256'):
   if r.get(field):roles[r['role']].add(r[field])
 matches={k:sum(h in v for h in freq) for k,v in roles.items()}
 lengths=[len(norm(r[1])) for r in clean]; buckets=C.Counter('1-16' if n<=16 else '17-32' if n<=32 else '33-64' if n<=64 else '65+' for n in lengths)
 return {'status':'ACTUAL_PUBLIC_CORPUS_QUARANTINE_NOT_ADMITTED','publisher':'TUFS Asian Language Parallel Corpus, Nomoto et al.','source':'https://github.com/matbahasa/TALPCo','commit':'eb4746249830e2c0a8b192a464a74616da3e0453','license':'CC-BY-4.0 declared by pinned README, attribution retained','assets':{k:{'git_blob':PIN[k],'sha256':hashlib.sha256(v).hexdigest(),'bytes':len(v)} for k,v in raw.items()},'raw_aligned_ids':1372,'malformed_ids':malformed,'valid_nonempty_rows':len(clean),'distinct_normalized_myanmar_sentences':len(freq),'duplicate_excess_rows':len(clean)-len(freq),'current_contract_sha256':hashlib.sha256(contract.read_bytes()).hexdigest(),'exact_normalized_overlap_unique_sentences_by_role':matches,'myanmar_normalized_character_buckets':dict(buckets),'median_normalized_characters':S.median(lengths),'group_status':'sentence IDs not independent document/semantic groups; near/reverse/variant and full history overlap not cleared','token_file_lines':len(raw['data_myn-token.txt'].decode().splitlines()),'new_fit_groups_admitted':0,'new_eval_groups_admitted':0,'index_built':False,'new_model_requests':0,'limits':'S1 candidate only; Japanese-centered, not Chinese translation truth. No text exported; exact metadata hash overlap is not private or near duplicate clearance; no training, index construction, evaluation or held reuse. Quarantine malformed record; independent grouping and reference/role review before admission.'}
if __name__=='__main__':P.Path(sys.argv[3]).write_text(json.dumps(audit(P.Path(sys.argv[1]),P.Path(sys.argv[2])),indent=2,ensure_ascii=False)+'\n')
