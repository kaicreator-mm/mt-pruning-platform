"""R32 aligned phrase memory: causal complete-grapheme continuation on captured logits.
No reference-dependent candidate selection; historical gold prefixes are diagnostic only.
"""
import pathlib as P,json,hashlib,collections as C,math,struct,unicodedata as U
import numpy as np,regex
from tokenizers import Tokenizer
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";M=D/"ngram-memory-v1";A=D/"ngram-aligned-phrase-v1";O=D/"ngram-aligned-bias-v2"
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(8<<20),b""):h.update(b)
 return h.hexdigest()
def rd(p,h):assert sha(p)==h,str(p);return json.loads(p.read_text())
def save(p,x):
 with p.open("x") as f:json.dump(x,f,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)
 return sha(p)
def units(s):
 return tuple(m.group().casefold() for m in regex.finditer(r"[A-Za-z0-9]+(?:[.,][0-9]+)*|\X",U.normalize("NFC",s)) if not m.group().isspace())
p=rd(M/"plan.json","d143d052eb6f191d4eff05b2a290b127d12975ae5763a13687d312750a53bddc")
old=rd(M/"result.json","b6e7df3f3500961686abd41ab0056a8ad8d41fd1c381f8700d36cf64a741c3dc");assert old["plan_sha256"]==sha(M/"plan.json")
align=rd(A/"result.json","0cde56ddd38cc845e9d8d14380270b458a5c0e5965622d169cfcbd2fffe39c61");assert align["lexicon_sha256"]==sha(A/"lexicon.json")=="ad294bd878069388ca637e3a8448cf6598f1bf6a59cbe131232e48a37b10dd99"
byid={r["id"]:r for r in align["rows"]};assert len(byid)==400
q=R/"hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06/tokenizer.json";assert sha(q)=="ad96ef9f641b79bb63807bea87cecf1dd0534325b463dad44cccbb3d0c571db7";tok=Tokenizer.from_file(str(q))
def path(f,row,width):
 assert sha(f)==old["files"][str(f.relative_to(M))]
 b=f.read_bytes();s=len(row["prompt"]);k=len(row["forced"]);assert struct.unpack_from("<6i",b)==(0x52333231,120832,s,s+k,width,0);pos=0;o=24;out=[]
 while True:
  a,=struct.unpack_from("<i",b,o);o+=4
  if a==-1:break
  n,nt=struct.unpack_from("<2i",b,o);o+=8;assert a==pos and nt==0 and n==(min(32,s-pos) if pos<s else 1);pos+=n
  x=np.frombuffer(b,dtype="<f4",count=120832,offset=o).astype(np.float64);o+=120832*4;assert np.isfinite(x).all()
  if s<=pos<s+k:
   z=x-x.max();out.append(z-np.log(np.exp(z).sum()))
 assert pos==s+k and o==len(b) and len(out)==k
 return out
rows=[];O.mkdir(mode=0o700)
for i,r in enumerate(p["rows"]):
 a=byid[r["id"]];assert a["direction"]==r["direction"];f=path(M/"fusion"/f"{i}-0.bin",r,64);t=path(M/"teacher"/f"{i}-0.bin",r,128)
 for j,target in enumerate(r["forced"]):
  lp=f[j];tl=t[j];tp=np.exp(tl);top=np.argsort(-lp,kind="stable")[:8];base=int(top[0]);h=r["forced"][:j]
  text=tok.decode(h,skip_special_tokens=False);prev=units(text);valid=bool(prev) and "\ufffd" not in text
  steps={}
  if valid:
   for k in top:
    k=int(k)
    if k>=120000:continue
    new=tok.decode(h+[k],skip_special_tokens=False)
    if "\ufffd" in new:continue
    uu=units(new)
    if len(uu)>len(prev) and uu[:len(prev)]==prev:steps[k]=uu[len(prev):]
  v={}
  for name in ("baseline","matched","unrelated"):
   cs=[];prefix_hits=0
   if valid and name!="baseline":
    for e in a["metrics"][name]["candidates"]:
     phrase=tuple(e["target"])
     if len(phrase)<2:continue
     for n in range(min(len(prev),len(phrase)-1),0,-1):
      if prev[-n:]!=phrase[:n]:continue
      prefix_hits+=1;rem=phrase[n:]
      for k,ext in steps.items():
       if len(ext)<=len(rem) and ext==rem[:len(ext)]:
        cs.append((n,e["support"],e["dominance"],len(phrase),float(lp[k]),-k,e))
      break
   q=lp.copy();gated=False;candidate=None
   if cs:
    z=max(cs,key=lambda v:v[:6]);candidate=-z[5]
    if candidate!=base and math.exp(lp[candidate])>=.01 and math.exp(lp[base])<=.65:
     q[candidate]+=math.log(1.5);q-=np.log(np.exp(q).sum());gated=True
   v[name]={"prefix_match":prefix_hits>0,"candidate_match":bool(cs),"gated":gated,"candidate":candidate,"top_changed":int(q.argmax())!=base,"nll":float(-q[target]),"kl":float(np.sum(tp*(tl-q))),"top1":int(q.argmax()==target),"teacher_top1":int(q.argmax()==tl.argmax())}
  rows.append({"id":r["id"],"direction":r["direction"],"position":j,"metrics":v})
assert len(rows)==804
summary={}
for d in ("zh-my","my-zh"):
 for m in ("baseline","matched","unrelated"):
  a=[r["metrics"][m] for r in rows if r["direction"]==d]
  summary[d+"/"+m]={"positions":len(a),**{k:sum(x[k] for x in a) for k in ("prefix_match","candidate_match","gated","top_changed")},**{k:float(np.mean([x[k] for x in a])) for k in ("nll","kl","top1","teacher_top1")}}
print("RESULT",save(O/"result.json",{"status":"ACTUAL_ALIGNED_PHRASE_CONTINUATION_LOGIT_REPLAY","alignment_sha256":sha(A/"result.json"),"source_logit_result_sha256":sha(M/"result.json"),"summary":summary,"rows":rows,"limits":"Causal complete-grapheme target history, source-selected phrase with at least one observed prefix unit, exact next complete grapheme(s) from model top8. No reference labels used in selection, gold prefixes for diagnostic, fixed .01/.65 gate and 1.5 boost. No free generation. Does not address first-token initiation or incomplete byte/grapheme tokens. Source control same prior alignment result; orthographic phrase not semantic word."}),json.dumps(summary),flush=True)
