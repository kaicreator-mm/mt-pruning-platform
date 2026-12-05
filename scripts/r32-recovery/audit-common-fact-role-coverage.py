"""Coverage and ambiguity audit of new explicit quantity/contract roles.
No GPU, no model/rule promotion. Reference-side targets are distillation data,
not independent gold. Candidate selection uses source text only.
"""
import pathlib as P,json,hashlib,collections as C,unicodedata as U,regex as re
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";F=R/"r31-scale-training-v1/risk-frozen-v1/dataset-frozen";O=D/"ngram-common-role-coverage-v1"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rd(p,h):assert sha(p)==h,str(p);return json.loads(p.read_text())
p=D/"ngram-common-fact-roles.py";assert sha(p)=="3be0e16573d14979f666787a4033261bfe63460100d2eb3b591fed71a81fc798"
# Load only pinned definitions/fixtures, never replay original diagnostic's output writing.
s=p.read_text();boundary=s.index('old=rd(D/"ngram-role-facts-v1/result.json"');ns={};exec(compile(s[:boundary],str(p),"exec"),ns)
repair=ns["repair"];slots=ns["slots"];contract=ns["contract"];units=ns["units"]
# Confirm common ambiguity in direct mechanism fixtures; do not claim repair correct.
fixtures=[
 ("zh-my","100至200吨","တန်ချိန် ၁၀၀","range"),
 ("zh-my","94.2平方米和20平方米","စတုရန်းမီတာ ၉၉.၂","duplicate"),
 ("my-zh","တန်ချိန် ၁၂၀ မှ ၂၀၀ အထိ","100吨","range"),
 ("zh-my","1000公斤","တန်ချိန် ၂","different_unit"),
 ("my-zh","စာချုပ်အမှတ် CT-2026-108","合同编号XX-2026-102","different_prefix"),
]
fr=[]
for d,s,t,kind in fixtures:
 z=repair(s,t,d);fr.append(dict(direction=d,source=s,target=t,kind=kind,edits=z[1],abstention=z[3]))
# Development source coverage independent of prior role-grammar design.
old=rd(D/"ngram-common-fact-roles-v1/result.json","ee4cca8cb392b186dbf3a27efaf408eeab6869b6c5737bd4bfdb385ba59fe60d")
norm=lambda s:re.sub(r"[\p{Z}\p{P}\p{C}]","",U.normalize("NFKC",s)).casefold()
excluded={norm(r["source"]) for r in old["rows"]}
trp=F/"train-lineage.jsonl";dvp=F/"dev-lineage.jsonl"
assert sha(trp)=="81f4a7503bad0b80395b5ee9c108a11c95d5232bf6cebd5ad998de641d608018" and sha(dvp)=="d06c120da16c862c18c0a702c9e29cc390f5aee918f109af01d2fd323f5731f0"
tr=[json.loads(l) for l in trp.read_text().splitlines()];dv=[json.loads(l) for l in dvp.read_text().splitlines()];assert len(tr)==2000 and len(dv)==400
stats={};candidates=[];disagreements=[]
for label,a in (("train",tr),("dev",dv)):
 for d in ("zh-my","my-zh"):
  counts=C.Counter();roles=C.Counter();groups=set()
  for r in a:
   if r["direction"]!=d:continue
   sl,tl=d.split("-")
   source_roles=[k for k in units if len(slots(sl,k,r["source"]))==1]
   if len(contract(sl,r["source"]))==1:source_roles.append("contract")
   counts["records"]+=1
   if not source_roles:continue
   counts["explicit_unique_source"]+=1;groups.add(r["article"]);roles.update(source_roles)
   if label=="dev" and norm(r["source"]) not in excluded and 1<=r["response_start"]<=512:
    candidates.append(dict(id=r["id"],group=r["article"],direction=d,source_sha256=r["source_sha256"],source=r["source"],roles=source_roles,prompt_ids=r["input_ids"][:r["response_start"]],reference=r["target"]))
   z=repair(r["source"],r["target"],d);counts["paired_target_edit"]+=bool(z[1]);counts["edit_spans"]+=len(z[1])
   if z[1]:disagreements.append(dict(split=label,id=r["id"],direction=d,source=r["source"],target=r["target"],edited=z[0],changes=z[1]))
  stats[label+"/"+d]=dict(counts=counts,roles=roles,groups=len(groups))
assert len({r["id"] for r in candidates})==len(candidates)
O.mkdir(mode=0o700)
p=O/"result.json"
with p.open("x") as f:json.dump(dict(status="ACTUAL_PAIRED_DATA_ROLE_COVERAGE_AUDIT",stats=stats,fixtures=fr,candidates=candidates,disagreements=disagreements,limits="Existing distillation source/target pairs, not actual new student inference or gold; candidate sources chosen only by explicit unique role and absence from 272 design source texts (normalized exact); article/near duplicate scope not independently guaranteed. Synthetic range fixtures expose unsafe spans, not population frequency. No edits deployed."),f,ensure_ascii=False,sort_keys=True,indent=2)
print("RESULT",sha(p),json.dumps(stats),"CANDIDATES",C.Counter(r["direction"] for r in candidates),"DISAGREEMENTS",len(disagreements),flush=True)
for x in fr:print("FIXTURE",json.dumps(x,ensure_ascii=False))
for x in disagreements[:12]:print("DISAGREEMENT",json.dumps(x,ensure_ascii=False))
