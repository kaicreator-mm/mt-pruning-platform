"""Train-only numeric anchor adjacent bilingual memory. Diagnostic, not forced decoding.
Only explicitly written Unicode decimal digits; no Chinese number words or semantic gold.
"""
import pathlib as P,json,hashlib,collections as C,unicodedata as U
import regex
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";F=R/"r31-scale-training-v1/risk-frozen-v1/dataset-frozen";A=D/"ngram-number-anchor-v1";O=D/"ngram-number-repair-alt-v1"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rd(p,h):assert sha(p)==h,str(p);return json.loads(p.read_text())
def units(s):return tuple(m.group().casefold() for m in regex.finditer(r"\p{Nd}+(?:[,，.]\p{Nd}+)*|[A-Za-z]+|\X",U.normalize("NFC",s)) if not m.group().isspace())
def number(s):
 try:
  v="".join(str(U.decimal(c)) if U.category(c)=="Nd" else "," if c=="，" else c for c in s)
  if "," in v:
   parts=v.split(".")
   if len(parts)>2:return None
   a=parts[0].split(",")
   if not (1<=len(a[0])<=3 and all(len(q)==3 for q in a[1:])):return None
   v="".join(a)+("."+parts[1] if len(parts)==2 else "")
  if regex.fullmatch(r"[0-9]+(?:\.[0-9]+)?",v):return v
 except (ValueError,TypeError):pass
 return None
def anchors(s):
 x=units(s);by=C.defaultdict(list)
 for i,k in enumerate(x):
  n=number(k)
  if n is not None:by[n].append(i)
 return x,by
def context(x,i,side,n):
 a=x[i-n:i] if side=="L" and i>=n else x[i+1:i+1+n] if side=="R" else ()
 if len(a)!=n or any(number(t) is not None for t in a) or not any(c.isalpha() for t in a for c in t):return ()
 # no punctuation-only, avoid capturing sentence crossing.
 if any(any(c in "。！？.!?၊။;；" for c in t) for t in a):return ()
 return a
def keys(x,i):
 return [(s,c) for s in ("L","R") for n in (1,2,3) if (c:=context(x,i,s,n))]
from sacrebleu.metrics import CHRF
lex=rd(A/"lexicon.json","689675361ed8b0d1ce43ca9a5fd1f2134e164797e6c0189e709f8a4d9fe33be5")
diag=rd(A/"result.json","5fe49fcff3cc7894c4277f4695f3d5739f69d7afc94c619b8d10d3c9e51cd4f9")
# Previously generated ALT base student outputs, not used in numeric memory construction.
F=R/"r31-scale-training-v1/risk-frozen-v1/dataset-frozen"
trp=F/"train-lineage.jsonl";assert sha(trp)=="81f4a7503bad0b80395b5ee9c108a11c95d5232bf6cebd5ad998de641d608018"
train=[json.loads(s) for s in trp.read_text().splitlines()]
dev=rd(R/"r31-k64-small-v1/flores-zhmy200.json","2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63")["rows"]
norm=lambda s:regex.sub(r"[\p{Z}\p{P}\p{C}]","",U.normalize("NFKC",s)).casefold()
exclude={norm(r["source"]) for r in train+dev}
groups={r["article"] for r in train}
panel={"rows":[]};out={};excluded=[]
for q,h,jp,jh in [
 (D/"boundary-candidates-v2/panel.json","ce57aefde924486191955ea12bcbb204b9ea57a2bb667ad735aff92395d0d150",R/"r32-boundary-rollout-v2/base/runs.jsonl","95ab7399c36c7246e63e486285a12382a863588194db623cd10e415cbe98d78b"),
 (D/"student-prefix-v1/panel.json","17f756dafec12d615f7aea9cdabe73c65fe358537d354d324a4200b451f56bb2",R/"r32-student-prefix-rollout-v1/base/runs.jsonl","8dacd890fd6e43be5361cf984f605e362220456abe0a8f5ca7d46302b2ebffab")]:
 assert sha(jp)==jh
 jr={r["id"]:r for r in map(json.loads,jp.read_text().splitlines()) if not r["repeat"]}
 for r in rd(q,h)["rows"]:
  x=jr[r["id"]];assert x["direction"]==r["direction"] and x["model_sha256"]=="de1f3feca6881f5f62c4ede923f8129ca234db7fc2dc1daa5cbe495cf82f599d"
  if norm(r["source"]) in exclude or r["article"] in groups or x["finish"]!="stop":excluded.append(r["id"]);continue
  assert r["id"] not in out;out[r["id"]]=x;panel["rows"].append(r)
assert len(out)>0
print("ISOLATION",len(out),"excluded",excluded,flush=True)
metric=CHRF(word_order=2);rows=[];summary={}
for d in ("zh-my","my-zh"):
 tab={(e["source_side"],tuple(e["source_context"])):e for e in lex["entries"] if e["direction"]==d}
 a=[r for r in panel["rows"] if r["direction"]==d];assert len(a)>0
 def selected(s):
  x,by=anchors(s);v=[]
  for n,ix in by.items():
   if len(ix)!=1:continue
   opts=[(len(k[1]),len(tab[k]["target_context"]),tab[k]["support"],tab[k]["dominance"],tab[k]["reverse"],k,tab[k]) for k in keys(x,ix[0]) if k in tab]
   if opts:v.append(dict(number=n,**max(opts,key=lambda z:z[:-1])[-1]))
  return v,by
 def repair(src,output):
  chosen,sby=selected(src);x,by=anchors(output)
  # Source number and target contexts must be unambiguous; preserve valid source numbers.
  ctx_counts=C.Counter((e["target_side"],tuple(e["target_context"])) for e in chosen)
  # Don't infer calendar-year vs duration from 4 digits. Duplicate source context
  # or number identity makes the target slot ambiguous: abstain.
  m=[q for q in regex.finditer(r"\p{Nd}+(?:[,，.]\p{Nd}+)*|[A-Za-z]+|\X",output) if not q.group().isspace()]
  if len(m)!=len(x) or tuple(U.normalize("NFC",q.group()).casefold() for q in m)!=x:return output,[],["offset_normalization"]
  changes=[];reasons=[];used=set()
  for e in chosen:
   n=e["number"];side=e["target_side"];c=tuple(e["target_context"])
   if n in by:continue
   if not n.isascii() or not n.isdigit() or ctx_counts[side,c]!=1:reasons.append("source_slot_ambiguous");continue
   hits=[(k,i) for k,ix in by.items() for i in ix if context(x,i,side,len(c))==c]
   if len(hits)!=1:reasons.append("target_slot_ambiguous");continue
   old,i=hits[0];s=m[i].group()
   if old in sby or i in used or not all(U.category(q)=="Nd" for q in s):reasons.append("preserve_existing_or_format");continue
   bases={ord(q)-U.decimal(q) for q in s}
   if len(bases)!=1:reasons.append("mixed_digits");continue
   replacement="".join(chr(next(iter(bases))+int(q)) for q in n)
   changes.append({"start":m[i].start(),"end":m[i].end(),"old":s,"replacement":replacement,"source_number":n,"target_context":list(c),"support":e["support"]});used.add(i)
  for e in sorted(changes,key=lambda e:e["start"],reverse=True):output=output[:e["start"]]+e["replacement"]+output[e["end"]:]
  return output,changes,reasons
 for i,r in enumerate(a):
  old=out[r["id"]]["text"];v={}
  for label,src in (("matched",r["source"]),("control",a[(i+1)%len(a)]["source"])):
   new,ch,reasons=repair(src,old)
   # Reference only consumed after repair.
   v[label]={"text":new,"changes":ch,"abstentions":reasons,"chrf":metric.sentence_score(new,[r["reference"]]).score}
  rows.append({"id":r["id"],"direction":d,"source":r["source"],"reference":r["reference"],"baseline":old,"baseline_chrf":metric.sentence_score(old,[r["reference"]]).score,"metrics":v})
 z=[r for r in rows if r["direction"]==d];summary[d]={}
 for label in ("matched","control"):
  summary[d][label]={"sentences":len(z),"changed":sum(bool(r["metrics"][label]["changes"]) for r in z),"changes":sum(len(r["metrics"][label]["changes"]) for r in z),"mean_sentence_delta":sum(r["metrics"][label]["chrf"]-r["baseline_chrf"] for r in z)/len(z),"corpus_chrf":metric.corpus_score([r["metrics"][label]["text"] for r in z],[[r["reference"] for r in z]]).score,"abstentions":dict(C.Counter(q for r in z for q in r["metrics"][label]["abstentions"]))}
 summary[d]["baseline_corpus"]=metric.corpus_score([r["baseline"] for r in z],[[r["reference"] for r in z]]).score
O.mkdir(mode=0o700)
p=O/"result.json"
with p.open("x") as h:json.dump({"status":"ACTUAL_NEW_SOURCE_ALT_NUMERIC_SLOT_REPAIR_DIAGNOSTIC","lexicon_sha256":sha(A/"lexicon.json"),"summary":summary,"rows":rows,"limits":"Frozen source-only deterministic candidate repair on previously generated ALT base outputs, exact normalized-source and article disjoint from memory training and native200 design panel; not a new generation or formal test, no generation or semantic gold. Integer explicit digits only, unique source context/target slot, existing source numbers preserved, no unit conversion; unrelated source intentionally negative control, never deploy. Must inspect all changes for factual correctness."},h,ensure_ascii=False,sort_keys=True,indent=2)
print("RESULT",sha(p),json.dumps(summary),flush=True)
for r in rows:
 if r["metrics"]["matched"]["changes"]:print(json.dumps(r,ensure_ascii=False),flush=True)
