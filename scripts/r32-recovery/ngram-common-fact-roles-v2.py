"""Common fact roles, design-only on existing actual outputs. No online promotion.
A number can change only in an unambiguous explicit same-unit slot; contract IDs
require the same explicit contract role and stable identifier prefix/shape.
"""
import pathlib as P,json,hashlib,collections as C,unicodedata as U
from decimal import Decimal
import regex as re
from sacrebleu.metrics import CHRF
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";O=D/"ngram-common-fact-roles-v2"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rd(p,h):assert sha(p)==h,str(p);return json.loads(p.read_text())
N=r"(?P<n>(?:\p{Nd}{1,3}(?:[,，]\p{Nd}{3})+|\p{Nd}+)(?:\.\p{Nd}+)?)"
NB=r"(?<![\p{Nd}.,，+\-−])";NE=r"(?!\p{Nd}|[.,，]\p{Nd})"
units={"kg":("公斤|千克","ကီလိုဂရမ်"),"tonne":("公吨|吨","တန်ချိန်"),"m2":("平方米|平方公尺","စတုရန်းမီတာ"),"ft2":("平方英尺","စတုရန်းပေ")}
def number(s):
 return Decimal("".join(str(U.decimal(c)) if U.category(c)=="Nd" else c for c in s).replace(",","").replace("，",""))
def render(v,old):
 bases={ord(c)-U.decimal(c) for c in old if U.category(c)=="Nd"}
 if len(bases)!=1:return None
 # No rounding, implicit unit scaling, or arbitrary formatting conversion.
 s=format(v,"f")
 if "." in s:s=s.rstrip("0").rstrip(".")
 if "," in old or "，" in old:
  a,sep,b=s.partition(".");a=f"{int(a):,}"
  if "，" in old:a=a.replace(",","，")
  s=a+sep+b
 base=next(iter(bases))
 return "".join(chr(base+int(c)) if c.isascii() and c.isdigit() else c for c in s)
def slots(lang,role,s):
 z={};u=units[role][0 if lang=="zh" else 1]
 pats=[re.compile(NB+N+NE+r"\s*(?:"+u+r")")]
 if lang=="my":pats.append(re.compile(r"(?:"+u+r")\s*"+N+NE))
 for p in pats:
  for m in p.finditer(s):
   a,b=m.span("n");v=number(m.group("n"))
   if re.search(r"(?:[−+\-]|负)\s*$",s[:a]):continue
   # A range or duplicated unit is not a unique role; count explicit spans, not guesses.
   z[(a,b)]=v
 return [(v,k) for k,v in sorted(z.items())]
CID=r"(?P<id>[A-Z]{2,8}-[0-9]{2,6}-[0-9]{2,8})(?![A-Za-z0-9-])"
def contract(lang,s):
 u=r"(?:合同编号|合同号)" if lang=="zh" else r"စာချုပ်\s*အမှတ်"
 return [(m.group("id"),m.span("id")) for m in re.finditer(u+r"\s*[:：]?\s*"+CID,s)]
def repair(src,output,d):
 sl,tl=d.split("-");changes=[];seen=C.Counter();ab=C.Counter()
 # A scalar replacement must not collapse an explicit range in either text.
 # Conservative whole-text abstention for quantity edits, not contract IDs.
 range_pattern=r"\p{Nd}(?:[.,，]\p{Nd}+)?\s*(?:至|到|[-–—~～−]|မှ|ကနေ|to)\s*\p{Nd}"
 range_present=bool(re.search(range_pattern,src,re.I) or re.search(range_pattern,output,re.I))
 for role in units:
  x,y=slots(sl,role,src),slots(tl,role,output)
  if x and range_present:ab[role+"_range"]+=1;continue
  if not x:continue
  seen[role]+=1
  if len(x)!=1 or len(y)!=1:ab[role+"_ambiguous_or_missing"]+=1;continue
  v,_=x[0];w,(a,b)=y[0]
  if v==w:continue
  z=render(v,output[a:b])
  if z is None:ab[role+"_format"]+=1;continue
  changes.append(dict(role=role,start=a,end=b,old=output[a:b],replacement=z,source_value=str(v)))
 x,y=contract(sl,src),contract(tl,output)
 if x:
  seen["contract"]+=1
  if len(x)!=1 or len(y)!=1:ab["contract_ambiguous_or_missing"]+=1
  else:
   v,_=x[0];w,(a,b)=y[0]
   if v!=w:
    va=v.split("-");wa=w.split("-")
    if va[:2]==wa[:2] and len(va[-1])==len(wa[-1]):changes.append(dict(role="contract",start=a,end=b,old=w,replacement=v,source_value=v))
    else:ab["contract_prefix_or_shape"]+=1
 changes.sort(key=lambda q:q["start"])
 if any(a["end"]>b["start"] for a,b in zip(changes,changes[1:])):return output,[],dict(seen),{"overlap":1}
 for e in reversed(changes):output=output[:e["start"]]+e["replacement"]+output[e["end"]:]
 return output,changes,dict(seen),dict(ab)
assert repair("120吨","တန်ချိန် ၂၀၀","zh-my")[0]=="တန်ချိန် ၁၂၀"
assert repair("တန်ချိန် ၁၂၀","200吨","my-zh")[0]=="120吨"
assert repair("94.2平方米","စတုရန်းမီတာ ၉၉.၂","zh-my")[0]=="စတုရန်းမီတာ ၉၄.၂"
assert repair("1000公斤和2000公斤","ကီလိုဂရမ် ၃၀၀၀","zh-my")[1]==[]
assert repair("1000公斤","တန်ချိန် ၂","zh-my")[1]==[]
assert repair("စာချုပ်အမှတ် CT-2026-108","合同编号CT-2026-102","my-zh")[0]=="合同编号CT-2026-108"
assert repair("စာချုပ်အမှတ် CT-2026-108","合同编号XX-2026-102","my-zh")[1]==[]
assert repair("100至200吨","တန်ချိန် ၁၀၀","zh-my")[1]==[]
assert repair("တန်ချိန် ၁၂၀ မှ ၂၀၀ အထိ","100吨","my-zh")[1]==[]
assert repair("120吨","တန်ချိန် ၁၀၀ မှ ၂၀၀ အထိ","zh-my")[1]==[]
old=rd(D/"ngram-role-facts-v1/result.json","4bbb8e33a819195b6aadc7716a286925fcb1e2797d746c88b899be0205b87980");assert len(old["rows"])==251
new=rd(D/"ngram-bound-fact-consumer-numeric-v1/result.json","c33cadaf4af967a4ef755f8aeb1215f281c9293c65546af7f49cea064480147a");assert len(new["rows"])==21
# Source/output lineage for numeric: independently verify actual raw files and source.
actual=rd(D/"ngram-fact-numeric-holdout-v1/result.json","0cd7d9d511f917acff2bfb6a8b6431baf2fa34465cf2278ad352bbb098881982")
for k,h in actual["files"].items():assert sha(D/"ngram-fact-numeric-holdout-v1"/k)==h
lookup={r["id"]:r for r in actual["rows"]}
rows=[]
for r in old["rows"]:
 rows.append(dict(cohort=r["cohort"],id=r["id"],direction=r["direction"],source=r["source"],reference=r["reference"],original=r["baseline"],prior=r["metrics"]["combined"]["text"],incomplete=False))
for r in new["rows"]:
 q=lookup[r["id"]];assert q["source"]==r["source"] and q["modes"]["observe"]["text"]==r["original"]
 rows.append(dict(cohort="numeric21",id=r["id"],direction=r["direction"],source=r["source"],reference=r["reference"],original=r["original"],prior=r["revised"],incomplete=r.get("status")=="incomplete_abstain"))
assert len(rows)==272
summary={};metric=CHRF(word_order=2)
for cohort in ("native200","alt35","rollout16","numeric21"):
 for d in ("zh-my","my-zh"):
  a=[r for r in rows if r["cohort"]==cohort and r["direction"]==d]
  for i,r in enumerate(a):
   if r["incomplete"]:v=(r["prior"],[],{},{"incomplete":1});w=(r["prior"],[],{},{"incomplete":1})
   else:
    v=repair(r["source"],r["prior"],d);w=repair(a[(i+1)%len(a)]["source"],r["prior"],d)
   r["revised"],r["changes"],r["seen"],r["abstentions"]=v
   r["unrelated_changes"]=w[1]
  summary[cohort+"/"+d]=dict(n=len(a),changed=sum(bool(r["changes"]) for r in a),edits=sum(len(r["changes"]) for r in a),unrelated_edits=sum(len(r["unrelated_changes"]) for r in a),roles=dict(C.Counter(q["role"] for r in a for q in r["changes"])),prior=metric.corpus_score([r["prior"] for r in a],[[r["reference"] for r in a]]).score,revised=metric.corpus_score([r["revised"] for r in a],[[r["reference"] for r in a]]).score)
O.mkdir(mode=0o700);p=O/"result.json"
with p.open("x") as f:json.dump(dict(status="ACTUAL_EXPOSED_COMMON_FACT_ROLE_DIAGNOSTIC",summary=summary,rows=rows,limits="New hand-authored roles informed by exposed errors; all 272 outputs design-only, ten mechanism fixtures including source/target range abstention; no unit conversion, missing-role insertion or deployment; unrelated-source edits are negative controls. Source-level review of all actual edits needed. New roles are not part of frozen production candidate."),f,ensure_ascii=False,sort_keys=True,indent=2)
print("RESULT",sha(p),json.dumps(summary),flush=True)
for r in rows:
 if r["changes"]:print(json.dumps({k:r[k] for k in ("cohort","id","direction","source","prior","revised","changes")},ensure_ascii=False),flush=True)
