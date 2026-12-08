"""Public quarantine metadata: conservative joint source/target grouping.
No training, index construction, evaluation, or protected/held data access."""
import collections as C,hashlib,json,pathlib as P,sys,unicodedata as U
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def norm(s):return ''.join(c for c in U.normalize('NFKC',s).casefold() if U.category(c)[0] not in 'PZC')
def shingles(s):return {s[i:i+3] for i in range(len(s)-2)}
def run(q,receipt):
 old=json.loads(receipt.read_text())
 for name,v in old['assets'].items():assert sha(q/name)==v['sha256']
 rows={}
 for lang in ('myn','jpn'):
  x=[l.split('\t') for l in (q/f'data_{lang}.txt').read_text().splitlines()]
  rows[lang]={r[0]:norm(r[1]) for r in x if len(r)==2 and norm(r[1])}
 ids=sorted(set(rows['myn'])&set(rows['jpn']))
 assert len(ids)==1371 and set(rows['jpn'])-set(ids)=={'3045'}
 parent={k:k for k in ids}
 def root(k):
  while parent[k]!=k:parent[k]=parent[parent[k]];k=parent[k]
  return k
 def union(a,b):parent[root(a)]=root(b)
 def sizes():return dict(sorted(C.Counter(C.Counter(root(k) for k in ids).values()).items()))
 metrics={}
 for lang in ('myn','jpn'):
  exact={};index=C.defaultdict(set);sets={};checks=near=excess=0
  for k in ids:
   s=rows[lang][k]
   if s in exact:union(k,exact[s]);excess+=1
   else:exact[s]=k
   if len(s)<12:continue
   t=shingles(s);cand=set().union(*(index[g] for g in t)) if t else set()
   for j in cand:
    checks+=1
    if len(t&sets[j])/max(len(t|sets[j]),1)>=.8:union(k,j);near+=1
   sets[k]=t
   for g in t:index[g].add(k)
  metrics[lang]={'exact_unique':len(exact),'exact_excess':excess,'near_pair_checks':checks,'near_pairs':near,'joint_components_after':len({root(k) for k in ids}),'component_sizes_after':sizes()}
 components=C.defaultdict(list)
 for k in ids:components[root(k)].append(k)
 component_ids=sorted(sorted(v) for v in components.values())
 return {'status':'ACTUAL_PUBLIC_QUARANTINE_JOINT_GROUPING_NOT_ADMISSION','receipt_sha256':sha(receipt),'candidate_aligned_rows':len(ids),'malformed_excluded':['3045'],'language_metrics':metrics,'joint_components':len(component_ids),'joint_component_sizes':sizes(),'largest_component':max(map(len,component_ids)),'component_membership_sha256':hashlib.sha256(json.dumps(component_ids,separators=(',',':')).encode()).hexdigest(),'rule':'NFKC casefold remove P/Z/C; exact duplicates at all lengths, char trigram Jaccard >=0.8 for normalized length >=12; union connected components on either language. Original Japanese is source grouping evidence only, not Chinese reference.','new_fit_groups_admitted':0,'new_eval_groups_admitted':0,'new_model_calls':0,'new_updates':0,'held_raw_access':0,'limits':'Public candidate grouping only; no semantic/document independence, private or full historical near/variant clearance; no new fit/index/eval role. Keep entire joint component indivisible in future role freeze.'}
if __name__=='__main__':P.Path(sys.argv[3]).write_text(json.dumps(run(P.Path(sys.argv[1]),P.Path(sys.argv[2])),indent=2,ensure_ascii=False)+'\n')
