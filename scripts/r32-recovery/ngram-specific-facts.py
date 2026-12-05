"""R32 targeted external memory: high-specificity phrase evidence and actual missing-output candidates.
No reference-driven entry selection, no new training, no forced replacement.
"""
import pathlib as P,json,hashlib,collections as C,unicodedata as U,math
import regex,numpy as np
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";O=D/"ngram-specific-facts-v1"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rd(p,h):assert sha(p)==h,str(p);return json.loads(p.read_text())
def units(s):return tuple(m.group().casefold() for m in regex.finditer(r"[A-Za-z0-9]+(?:[.,][0-9]+)*|\X",U.normalize("NFC",s)) if not m.group().isspace())
def occurs(s,t):return any(s[i:i+len(t)]==t for i in range(len(s)-len(t)+1))
lex=rd(D/"ngram-aligned-phrase-v1/lexicon.json","ad294bd878069388ca637e3a8448cf6598f1bf6a59cbe131232e48a37b10dd99")
panel=rd(R/"r31-k64-small-v1/flores-zhmy200.json","2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63")
p=R/"r32-anchor-fusion-native200-v1/fusion/runs.jsonl";assert sha(p)=="26a3443dca0ef8296d624836f24f59c2630a3c6755945f8d6bd2454259709ba2"
j=[json.loads(x) for x in p.read_text().splitlines()];assert len(j)==202
out={x["id"]:x for x in j if not x["repeat"]};assert len(out)==200
rows=[];summary={};review=[]
for d in ("zh-my","my-zh"):
 # Fixed specificity filter: distinct train support, phrase not single orthographic unit,
 # high bidirectional dominance and observed aligned coverage, not just rare string.
 entries=[e for e in lex["entries"] if e["direction"]==d and len(e["source"])>=2 and len(e["target"])>=2 and e["source_occurrence"]<=30 and e["dominance"]>=.8 and e["source_coverage"]>=.5 and e["reverse_dominance"]>=.6]
 tab={tuple(e["source"]):e for e in entries}
 a=[x for x in panel["rows"] if x["direction"]==d];assert len(a)==100
 def select(s):
  s=units(s);c=[]
  for i in range(len(s)):
   for n in range(2,min(6,len(s)-i)+1):
    k=s[i:i+n]
    if k in tab:c.append((i,n,tab[k]))
  c.sort(key=lambda z:(-z[1],-z[2]["dominance"],-z[2]["support"],z[0]))
  used=set();ans=[]
  for i,n,e in c:
   q=set(range(i,i+n))
   if q&used:continue
   used|=q;ans.append(e)
  return ans
 for i,r in enumerate(a):
  x=out[r["id"]];assert x["direction"]==d and x["model_sha256"]=="a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170"
  ref=units(r["reference"]);pred=units(x["text"]);m={}
  for label,s in (("matched",r["source"]),("control",a[(i+1)%len(a)]["source"])):
   c=select(s);z=[]
   for e in c:
    t=tuple(e["target"]);z.append({"source":e["source"],"target":e["target"],"support":e["support"],"ref_occurs":occurs(ref,t),"output_occurs":occurs(pred,t)})
   m[label]=z
  rows.append({"id":r["id"],"direction":d,"metrics":m})
  missing=[e for e in m["matched"] if e["ref_occurs"] and not e["output_occurs"]]
  if missing:review.append({"id":r["id"],"direction":d,"source":r["source"],"reference":r["reference"],"output":x["text"],"candidates":missing})
 stats={}
 for label in ("matched","control"):
  z=[r["metrics"][label] for r in rows if r["direction"]==d];v=[e for q in z for e in q]
  stats[label]={"sentences":len(z),"with_candidates":sum(bool(q) for q in z),"candidates":len(v),"reference_occurrence":sum(e["ref_occurs"] for e in v),"output_occurrence":sum(e["output_occurs"] for e in v),"reference_present_output_absent":sum(e["ref_occurs"] and not e["output_occurs"] for e in v)}
 summary[d]={"entries":len(entries),"stats":stats}
O.mkdir(mode=0o700)
for name,obj in (("result.json",{"status":"ACTUAL_HIGH_SPECIFICITY_PHRASE_ERROR_CANDIDATES","summary":summary,"rows":rows,"limits":"Fixed train-only orthographic phrase filter; exposed native200 reference occurrence diagnostic, not semantic gold. Missing phrase may be paraphrase. No generation or quality gain, source control can share phrases."}),("review.json",review)):
 f=O/name
 with f.open("x") as h:json.dump(obj,h,ensure_ascii=False,sort_keys=True,indent=2)
 print(name,sha(f),flush=True)
print("SUMMARY",json.dumps(summary), "REVIEW_ROWS",len(review),flush=True)
for x in review[:12]:print(json.dumps(x,ensure_ascii=False),flush=True)
