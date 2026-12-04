import pathlib as P,json,hashlib,collections as C,random,sys
from prepare_scale import sha,digest,read,rows,write,save,index,norm,Guard,need,TEACHERS,EOS,V
from assemble_approved import valid_tokens,atomic_files
R=P.Path(sys.argv[1]);p=R/"candidates-v3";m=read(p/"candidate-manifest.json");need(sha(p/"candidate-manifest.json")==sys.argv[2],"manifest");atomic_files(m,p)
a={s:rows(p/f"{s}-candidates.jsonl") for s in ("train","dev")}
src=index(rows(R/"scale-input.jsonl"));need(len(src)==4000 and sha(R/"scale-input.jsonl")==m["input_sha256"],"source input")
need(len(a["train"])==3400 and len(a["dev"])==600,"split counts")
need(set(index(a["train"]))|set(index(a["dev"]))==set(src) and not set(index(a["train"]))&set(index(a["dev"])),"split identity")
need(not {r["group_id"] for r in a["train"]}&{r["group_id"] for r in a["dev"]},"group isolation")
old=index(rows(R/"candidates-v2/dev-candidates.jsonl"));need(set(old)==set(index(a["dev"])),"all 600 held out IDs preserved")
guard=Guard(norm(t) for r in a["dev"] for t in [r["source"],*[c["target"] for c in r["candidates"].values() if c["teacher"]!="k128" or c["native_finish"]=="eos"]])
native_rows={}
for b in m["native_batches"]:
 q=R.parent/f"r31-wave01-k128-b{b['batch']:02d}"/"K128_Q4"/"runs.jsonl"
 need(sha(q)==b["journal_sha256"],"native journal hash")
 for z in rows(q):
  if not z["repeat"]:
   need(z["id"] not in native_rows,"duplicate native ID");native_rows[z["id"]]=z
need(set(native_rows)==set(src),"native IDs")
eligible=C.Counter();total=C.Counter();teacher=C.Counter();known_invalid=0;native=0
for s,rr in a.items():
 for r in rr:
  z=src[r["id"]];need(r["source"]==z["source"] and r["source_sha256"]==digest(z["source"]) and r["direction"]==z["direction"] and r["split"]==s and r["status"]=="HOLD","source and status")
  for t,c in r["candidates"].items():
   need(t==c["teacher"] and c["target_sha256"]==digest(c["target"]),"target identity")
   if t in TEACHERS:need(c["target"]==z["candidates"][t]["target"] and c["checks"]==z["candidates"][t]["checks"],"external exact")
   else:
    need(t=="k128" and c["target"]==native_rows[r["id"]]["text"] and c["native_finish"]==native_rows[r["id"]]["finish"],"native exact");native+=1
   total[t]+=1
   if c["input_ids"] is None:
    need(bool(c["reasons"]),"excluded reason")
    if "known_error_or_invalid" in c["reasons"]:known_invalid+=1
    continue
   valid_tokens({"id":r["id"],"input_ids":c["input_ids"],"response_start":c["response_start"]},1024)
   need(not c["reasons"] and c["review_state"]=="candidate_only_not_approved","candidate status")
   if t=="k128":need(c["native_finish"]=="eos","native truncation")
   if s=="train" and not r["source_errors"]:need(not guard.check(norm(r["source"])) and not guard.check(norm(c["target"])),"holdout leakage")
   teacher[(s,t)]+=1
  for n in (320,512,1024):
   if not r["source_errors"] and any(c["input_ids"] is not None and c["total_tokens"]<=n for c in r["candidates"].values()):eligible[(s,r["direction"],n)]+=1
need(native==4000 and sum(total[t] for t in TEACHERS)==16000,"teacher counts")
out=R/"review-package-v2";out.mkdir(mode=0o700,exist_ok=False)
# Blind, bounded first-stage queue: all length-qualified dev candidates, 1200 per train direction with source-domain proportional selection.
blind=[];key=[]
for s in ("dev","train"):
 for d in ("zh-my","my-zh"):
  pool=[r for r in a[s] if r["direction"]==d and not r["source_errors"] and any(c["input_ids"] is not None and c["total_tokens"]<=512 for c in r["candidates"].values())]
  groups={dom:sorted([r for r in pool if r["domain"]==dom],key=lambda r:digest("phase1|"+r["id"])) for dom in sorted({r["domain"] for r in pool})}
  weights={"daily":25,"business":20,"narrative":15,"education":10,"context":10,"entities":8,"colloquial":8,"technical":4}
  selected=[];cnt=C.Counter();limit=len(pool) if s=="dev" else min(1200,len(pool))
  while len(selected)<limit:
   dom=min((k for k,v in groups.items() if v),key=lambda k:(cnt[k]/weights[k],k))
   selected.append(groups[dom].pop(0));cnt[dom]+=1
  for r in selected:
   cc=[c for c in r["candidates"].values() if c["input_ids"] is not None and c["total_tokens"]<=512]
   random.Random(int(digest("blind|"+r["id"])[:16],16)).shuffle(cc)
   labels={chr(65+i):c for i,c in enumerate(cc)}
   blind.append({"id":r["id"],"split":s,"direction":d,"domain":r["domain"],"source":r["source"],"source_sha256":r["source_sha256"],"candidates":{k:c["target"] for k,c in labels.items()}})
   key.append({"id":r["id"],"mapping":{k:{"teacher":c["teacher"],"target_sha256":c["target_sha256"]} for k,c in labels.items()}})
write(out/"blind-phase1.jsonl",blind);write(out/"blind-key.jsonl",key)
summary={"status":"STRUCTURAL_AND_TOKEN_CANDIDATE_AUDIT_PASS_TRAINING_HOLD","candidate_manifest_sha256":sha(p/"candidate-manifest.json"),"external_targets":16000,"native_targets":native,"known_invalid_excluded":known_invalid,"eligible_source_counts":[{"split":s,"direction":d,"limit":n,"count":c} for (s,d,n),c in sorted(eligible.items())],"review_queue": [{"split":s,"direction":d,"count":n} for (s,d),n in sorted(C.Counter((r["split"],r["direction"]) for r in blind).items())],"old_600_holdout_retained":600,"source_groups_disjoint":True,"source_rights":"HOLD","semantic_training_approval":"HOLD","memory_qualification":"HOLD","limitations":"No full semantic evaluation or rights approval. Blind review package is not an admitted training dataset."}
save(out/"audit-summary.json",summary);print(json.dumps(summary,ensure_ascii=False),flush=True)
