"""Fit-only source data and isolated public candidate metadata. No model/held access."""
import collections as C,hashlib,json,pathlib as P,statistics as S,subprocess,sys,unicodedata as U
R=P.Path.home()/'.cache/mt-pruning';OLD=R/'r38-r1-a01-data-v1';Q=R/'r38-r2-a02-talpco-quarantine-v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def th(t):return hashlib.sha256(t.encode()).hexdigest()
def norm(t):return ''.join(c for c in U.normalize('NFKC',t).casefold() if U.category(c)[0] not in 'PZC')
def mylen(t):return sum(0x1000<=ord(c)<=0x109f or 0xaa60<=ord(c)<=0xaa7f or 0xa9e0<=ord(c)<=0xa9ff for c in t)
def shingle(t):return {t[i:i+3] for i in range(len(t)-2)}
def near(a,b):return len(a&b)/max(len(a|b),1)>=.8
def run(contract,quarantine):
 c=json.loads(contract.read_text());assert sha(contract)=='d21df01a7c2e625d0c6d2706ac6c14230819ce6ebf0ac264e19bbab78051ecc0'
 assert sha(OLD/'conditional-fit-binding.json')=='34f06d493aa2cfbfc733974a4d15db1f8f2f33ae0ddc7b8489a5023cfb647a37'
 assert sha(OLD/'check_fit_reconstruction.py')=='52d6d84bb0077e3fc39dc1711f196be1e5f4293413efe47914b2702a2d45f215'
 v=json.loads(subprocess.check_output([sys.executable,str(OLD/'check_fit_reconstruction.py'),str(OLD),str(R)],text=True));assert v['status']=='PASS' and v['fit_verified']==110
 fit={r['source_id'].removeprefix('ALT:'):r for r in c['rows'] if r['role']=='fit'}
 assert len(fit)==110 and all(r['train_allowed'] and not r['protected'] for r in fit.values())
 ids={k.removeprefix('t:') for k in fit};panel={}
 for p in json.loads((R/'r30-distill-v3/panels/alt-train480.json').read_text())['rows']:
  if p['alt_id'] in ids:panel[p['alt_id']]=p
 assert len(panel)==110
 stats=C.defaultdict(list);fits=[]
 for k,r in fit.items():
  p=panel[k.removeprefix('t:')];src,ref=p['source'],p['reference']
  assert th(src)==r['source_sha256'] and th(ref)==r['reference_sha256']
  assert th(norm(src))==r['source_normalized_sha256'] and th(norm(ref))==r['reference_normalized_sha256']
  my=src if r['direction']=='my-zh' else ref
  n=norm(my);assert mylen(n)>0
  fits.append(n)
  stats[r['direction']].append({'chars':mylen(n),'source_prompt_tokens':r['tokens']-r['response_tokens'],'target_tokens':r['response_tokens'],'kind':r['target_kind'],'has_digit':any(ch.isdecimal() for ch in n),'nfc_changed':U.normalize('NFC',my)!=my})
 q=json.loads(quarantine.read_text());assert sha(Q/'data_myn.txt')==q['assets']['data_myn.txt']['sha256']
 entries={r[0]:norm(r[1]) for r in (l.split('\t') for l in (Q/'data_myn.txt').read_text().splitlines()) if len(r)==2 and norm(r[1])}
 assert len(entries)==1371
 # Connected components of exact duplicates and conservative char-trigram Jaccard>=.8 for >=12 chars.
 parent={k:k for k in entries}
 def root(k):
  while parent[k]!=k:parent[k]=parent[parent[k]];k=parent[k]
  return k
 def union(a,b):parent[root(a)]=root(b)
 exact={};index=C.defaultdict(set);sets={};pairs=0;checks=0
 for k,t in entries.items():
  if t in exact:union(k,exact[t])
  else:exact[t]=k
  if len(t)<12:continue
  s=shingle(t);cand=set().union(*(index[g] for g in s)) if s else set()
  for j in cand:
   checks+=1
   if near(s,sets[j]):union(k,j);pairs+=1
  sets[k]=s
  for g in s:index[g].add(k)
 fsets=[shingle(s) for s in fits if len(s)>=12];cross_exact=sum(t in set(fits) for t in entries.values());cross_near=sum(len(t)>=12 and any(near(shingle(t),v) for v in fsets) for t in entries.values())
 groups=C.Counter(root(k) for k in entries);out={}
 for d,rows in stats.items():
  out[d]={'groups':len(rows),'myanmar_reference_or_source_characters':sum(x['chars'] for x in rows),'median_myanmar_characters':S.median(x['chars'] for x in rows),'source_prompt_tokens':sum(x['source_prompt_tokens'] for x in rows),'target_tokens':sum(x['target_tokens'] for x in rows),'target_kind':dict(C.Counter(x['kind'] for x in rows)),'myanmar_text_with_digits':sum(x['has_digit'] for x in rows),'nfc_changes':sum(x['nfc_changed'] for x in rows),'length_buckets':dict(C.Counter('1-32' if x['chars']<=32 else '33-64' if x['chars']<=64 else '65-128' if x['chars']<=128 else '129+' for x in rows))}
 return {'status':'ACTUAL_FIT_ONLY_AND_PUBLIC_QUARANTINE_GROUPING_NOT_ADMISSION','fit_reconstruction':v,'contract_sha256':sha(contract),'candidate_receipt_sha256':sha(quarantine),'fit_direction_stats':out,'candidate_rows':len(entries),'candidate_exact_normalized_unique':len(exact),'candidate_near_pair_checks':checks,'candidate_near_pairs':pairs,'candidate_exact_near_components':len(groups),'candidate_largest_component':max(groups.values()),'candidate_component_size_histogram':dict(C.Counter(groups.values())),'candidate_vs_110_fit_exact_rows':cross_exact,'candidate_vs_110_fit_near_rows':cross_near,'near_rule':'NFKC casefold remove P/Z/C; exact equality all lengths; set char trigrams Jaccard >= .8, min normalized length12, connected components; within candidate and versus actual 110 authorized Myanmar source/reference only; heuristic not semantic or document independence','new_fit_groups_admitted':0,'new_eval_groups_admitted':0,'new_model_requests':0,'new_updates':0,'held_raw_rows_consumed':0,'limits':'No full history near/reverse/semantic/protected clearance. Existing 144 eval metadata exact-only checks unchanged. Candidate components not actual admitted groups, no index or fit. Myanmar character lengths from human source/reference, prompt tokens include formatting, not source language tokens.'}
if __name__=='__main__':P.Path(sys.argv[3]).write_text(json.dumps(run(P.Path(sys.argv[1]),P.Path(sys.argv[2])),indent=2,ensure_ascii=False)+'\n')
