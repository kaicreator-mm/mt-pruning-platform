"""Train-only numeric anchor adjacent bilingual memory. Diagnostic, not forced decoding.
Only explicitly written Unicode decimal digits; no Chinese number words or semantic gold.
"""
import pathlib as P,json,hashlib,collections as C,unicodedata as U
import regex
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";F=R/"r31-scale-training-v1/risk-frozen-v1/dataset-frozen";A=D/"ngram-number-anchor-v1";O=D/"ngram-number-repair-v1"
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
import datetime
import regex as re
from tokenizers import Tokenizer
from sacrebleu.metrics import CHRF
LEX=rd(A/"lexicon.json","689675361ed8b0d1ce43ca9a5fd1f2134e164797e6c0189e709f8a4d9fe33be5")
def anchor_repair(src,output,d):
 tab={(e["source_side"],tuple(e["source_context"])):e for e in LEX["entries"] if e["direction"]==d}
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
 return repair(src,output)
N=r"\p{Nd}+"
I=r"(?:\p{Nd}{1,3}(?:[,，]\p{Nd}{3})+|\p{Nd}+)"
NB=r"(?<![\p{Nd}.,，])";NE=r"(?!\p{Nd}|[.,，]\p{Nd})"
months=["ဇန်နဝါရီ","ဖေဖော်ဝါရီ","မတ်","ဧပြီ","မေ","ဇွန်","ဇူလိုင်","ဩဂုတ်","စက်တင်ဘာ","အောက်တိုဘာ","နိုဝင်ဘာ","ဒီဇင်ဘာ"]
names={U.normalize("NFC",m):i+1 for i,m in enumerate(months)}
names["သြဂုတ်"]=8
MN="|".join(sorted(map(re.escape,names),key=len,reverse=True))
dates={
 "zh":re.compile(NB+r"(?:(?P<y>"+N+r")\s*年\s*)?(?P<m>"+N+r")\s*月\s*(?P<d>"+N+r")\s*(?:日|号)"),
 "my":re.compile(NB+r"(?:(?P<y>"+N+r")\s*(?:ခုနှစ်|နှစ်)\s*[,၊，]?\s*)?(?:(?P<m>"+N+r")\s*လပိုင်း|(?P<mn>"+MN+r")\s*လ)\s*(?P<d>"+N+r")\s*ရက်(?:\s*နေ့)?")}
patterns={
 ("zh","mmk"):[re.compile(NB+r"(?P<n>"+I+r")"+NE+r"\s*(?:缅甸元|缅甸币|缅元|缅币)")],
 ("my","mmk"):[re.compile(r"ကျပ်\s*(?P<n>"+I+r")"+NE),re.compile(NB+r"(?P<n>"+I+r")"+NE+r"\s*ကျပ်")],
 ("zh","room"):[re.compile(NB+r"(?P<n>"+N+r")\s*(?:号房间|号房|室)")],
 ("my","room"):[re.compile(r"အခန်း\s*(?:အမှတ်\s*)?(?P<n>"+N+r")"+NE)]}
def num(s):
 if s is None:return None
 v="".join(str(U.decimal(c)) if U.category(c)=="Nd" else "," if c=="，" else c for c in s)
 if not re.fullmatch(r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)",v):return None
 return int(v.replace(",",""))
def render(n,s):
 digits=[c for c in s if U.category(c)=="Nd"]
 bases={ord(c)-U.decimal(c) for c in digits}
 if len(bases)!=1:return None
 sep="，" if "，" in s else "," if "," in s else None
 a=f"{n:,}" if sep else str(n)
 if sep=="，":a=a.replace(",","，")
 return "".join(chr(next(iter(bases))+int(c)) if c.isdigit() else c for c in a)
def date_matches(lang,s):
 out=[]
 for m in dates[lang].finditer(s):
  # avoid partial spans of a date range; no inferred calendar components
  if re.match(r"\s*(?:至|到|[-–—]|မှ|အထိ)\s*\p{Nd}",s[m.end():]):continue
  g=m.groupdict()
  y=num(g.get("y"));mo=names.get(g.get("mn")) if g.get("mn") else num(g.get("m"));day=num(g["d"])
  if mo is None or day is None:continue
  roles={"month":(mo,m.span("mn") if g.get("mn") else m.span("m"),bool(g.get("mn"))),"day":(day,m.span("d"),False)}
  if y is not None:roles["year"]=(y,m.span("y"),False)
  out.append(roles)
 return out
def valid_date(roles):
 try:
  datetime.date(roles["year"][0] if "year" in roles else 2000,roles["month"][0],roles["day"][0]);return True
 except ValueError:return False
def scalar_matches(lang,role,s):
 z={}
 for p in patterns[lang,role]:
  for m in p.finditer(s):
   n=num(m.group("n"))
   if n is not None:z[m.span("n")]=n
 return [(n,span) for span,n in sorted(z.items())]
def role_repair(source,output,direction):
 sl,tl=direction.split("-");changes=[];seen=C.Counter();abstain=C.Counter()
 def add(role,n,span,name=False):
  a,b=span;old=output[a:b];new=months[n-1] if name and 1<=n<=12 else render(n,old)
  if new is None:abstain["format"]+=1;return
  if old!=new:changes.append(dict(role=role,start=a,end=b,old=old,replacement=new,source_value=n))
 s,t=date_matches(sl,source),date_matches(tl,output)
 if s:
  seen["date"]+=1
  if len(s)!=1 or len(t)!=1 or set(s[0])!=set(t[0]) or not valid_date(s[0]):abstain["date_incomplete_or_ambiguous"]+=1
  else:
   seen["date_eligible"]+=1
   for k in ("year","month","day"):
    if k in s[0] and s[0][k][0]!=t[0][k][0]:add("date."+k,s[0][k][0],t[0][k][1],t[0][k][2])
 for role in ("mmk","room"):
  s,t=scalar_matches(sl,role,source),scalar_matches(tl,role,output)
  if not s:continue
  seen[role]+=1
  if len(s)!=1 or len(t)!=1:abstain[role+"_incomplete_or_ambiguous"]+=1;continue
  seen[role+"_eligible"]+=1
  if s[0][0]!=t[0][0]:add(role,s[0][0],t[0][1])
 changes.sort(key=lambda q:q["start"])
 if any(a["end"]>b["start"] for a,b in zip(changes,changes[1:])):return output,[],dict(seen),{"overlap":1}
 for e in reversed(changes):output=output[:e["start"]]+e["replacement"]+output[e["end"]:]
 return output,changes,dict(seen),dict(abstain)

# Prototype consumer bound to an immutable actual request plan and result receipt.
# Caller cannot supply arbitrary source text or tokens for a different request.
# Trusted plan/result storage and invocation identity are prerequisites, not authentication.
class BindingError(ValueError):pass
def text_sha(s):return hashlib.sha256(s.encode("utf-8")).hexdigest()
class Consumer:
 def __init__(self,folder,plan_hash,result_hash,kind):
  self.folder=folder;self.plan=rd(folder/"plan.json",plan_hash);self.result=rd(folder/"result.json",result_hash);self.kind=kind
  if self.result["plan_sha256"]!=plan_hash:raise BindingError("plan lineage")
  for k,h in self.result["files"].items():
   if sha(folder/k)!=h:raise BindingError("raw hash "+k)
  self.lookup={r["id"]:(i,r) for i,r in enumerate(self.plan["rows"])}
  if len(self.lookup)!=len(self.plan["rows"]):raise BindingError("duplicate id")
  self.rows={r["id"]:r for r in self.result["rows"]}
  q=R/"hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06/tokenizer.json"
  assert sha(q)=="ad96ef9f641b79bb63807bea87cecf1dd0534325b463dad44cccbb3d0c571db7";self.tok=Tokenizer.from_file(str(q))
 def consume(self,id,source,tokens,mode):
  if id not in self.lookup or id not in self.rows:raise BindingError("unknown request")
  i,r=self.lookup[id];z=self.rows[id]
  if "source" not in r or source!=r["source"] or text_sha(source)!=r["source_sha256"] or source!=z["source"]:raise BindingError("source mismatch")
  d=r["direction"]
  if self.kind=="rollout":
   if r["split"]!="holdout" or mode!="observe":raise BindingError("scope")
   rawname=f"raw/{i}.json";expected=z
  else:
   if mode not in ("observe","selected"):raise BindingError("mode")
   rawname=f"raw/{i}-{4 if mode=='observe' else r['mode']}.json";expected=z["modes"][mode]
  if rawname not in self.result["files"] or sha(self.folder/rawname)!=self.result["files"][rawname]:raise BindingError("raw receipt")
  raw=json.loads((self.folder/rawname).read_text())
  if tokens!=raw["raw_tokens"] or tokens!=expected["raw_tokens"] or raw["direction"]!=(0 if d=="zh-my" else 1):raise BindingError("output mismatch")
  if raw["finish"]!="stop" or expected["finish"]!="stop":raise BindingError("incomplete output")
  original=self.tok.decode(tokens[:-1],skip_special_tokens=True)
  if original!=expected["text"]:raise BindingError("decoded text mismatch")
  a,ac,ab=anchor_repair(source,original,d);b,bc,seen,rb=role_repair(source,a,d)
  return dict(id=id,direction=d,mode=mode,source_sha256=text_sha(source),raw_sha256=self.result["files"][rawname],original=original,anchor=a,revised=b,anchor_changes=ac,role_changes=bc,anchor_abstentions=ab,role_abstentions=rb,role_seen=seen)
def main():
 import argparse
 p=argparse.ArgumentParser();p.add_argument("--kind",choices=["rollout","direction"],default="rollout");p.add_argument("--result-sha");a=p.parse_args()
 if a.kind=="rollout":
  folder=D/"ngram-student-rollout-v1";plan_hash="152cec1c86e84ff89eaac68d92ab8b1363508dd9acf1d782775877cb674888f9";result_hash="ae34947ee8c677dffc864c017225ab81047c7d69502e30855b63265d9a44fe09";out=D/"ngram-bound-fact-consumer-rollout-v1"
 else:
  folder=D/"ngram-shadow-direction-decode-v1";plan_hash="80a1804ccaa18959044a94a98914b89923663c45b04a98c661dba35359f61df7";result_hash=a.result_sha;out=D/"ngram-bound-fact-consumer-direction-v1"
  if not result_hash:raise ValueError("explicit terminal result hash required")
 c=Consumer(folder,plan_hash,result_hash,a.kind);rows=[];negative=C.Counter();metric=CHRF(word_order=2)
 old=rd(D/"ngram-role-facts-v1/result.json","4bbb8e33a819195b6aadc7716a286925fcb1e2797d746c88b899be0205b87980") if a.kind=="rollout" else None
 prior={r["id"]:r for r in old["rows"] if r["cohort"]=="rollout16"} if old else {}
 selected=[r for r in c.plan["rows"] if r.get("split")=="holdout"] if a.kind=="rollout" else c.plan["rows"]
 assert len(selected)==16
 for i,r in enumerate(selected):
  z=c.rows[r["id"]]
  for mode in (("observe",) if a.kind=="rollout" else ("observe","selected")):
   q=z if a.kind=="rollout" else z["modes"][mode]
   if q["finish"]!="stop":
    rows.append(dict(id=r["id"],direction=r["direction"],mode=mode,status="incomplete_abstain",original=q["text"],revised=q["text"],anchor_changes=[],role_changes=[],reference=r["reference"]));continue
   x=c.consume(r["id"],r["source"],q["raw_tokens"],mode);x["reference"]=r["reference"];rows.append(x)
   if old:assert x["revised"]==prior[r["id"]]["metrics"]["combined"]["text"] and x["anchor"]==prior[r["id"]]["anchor_text"]
   wrong=selected[(i+1)%len(selected)]
   altered=q["raw_tokens"][:];altered[0]=(altered[0]+1)%120832
   for label,args in (("wrong_source",(r["id"],wrong["source"],q["raw_tokens"],mode)),("wrong_tokens",(r["id"],r["source"],altered,mode)),("wrong_id",("not-a-request",r["source"],q["raw_tokens"],mode))):
    try:c.consume(*args)
    except BindingError:negative[label]+=1
    else:raise AssertionError("mismatch accepted "+label)
 summary={}
 for d in ("zh-my","my-zh"):
  for m in (("observe",) if a.kind=="rollout" else ("observe","selected")):
   z=[r for r in rows if r["direction"]==d and r["mode"]==m];assert len(z)==8
   summary[d+"/"+m]=dict(n=len(z),changed=sum(r["original"]!=r["revised"] for r in z),anchor_edits=sum(len(r["anchor_changes"]) for r in z),role_edits=sum(len(r["role_changes"]) for r in z),baseline=metric.corpus_score([r["original"] for r in z],[[r["reference"] for r in z]]).score,revised=metric.corpus_score([r["revised"] for r in z],[[r["reference"] for r in z]]).score)
 out.mkdir(mode=0o700)
 f=out/"result.json"
 with f.open("x") as h:json.dump(dict(status="ACTUAL_BOUND_FACT_MEMORY_CONSUMER",plan_sha256=plan_hash,result_sha256=result_hash,negative_rejections=dict(negative),prior_exact=bool(old),summary=summary,rows=rows,limits="Trusted immutable plan/result hashes; actual per-request raw hash, exact source and tokens, complete EOS and decoded text. Demonstrates consumer binding, not authentication or independent semantic precision. Frozen anchor and role rules; reference only after repair. No model modification."),h,ensure_ascii=False,sort_keys=True,indent=2)
 print("RESULT",sha(f),json.dumps(summary),"REJECTED",dict(negative),flush=True)
if __name__=="__main__":main()
