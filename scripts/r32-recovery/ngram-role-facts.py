"""R32 role-aware external fact memory supplement: explicit date/currency/room roles.
Hand-authored bilingual role grammar; no inferred slots, no reference at selection.
Prior exposed outputs are design diagnostics, not independent qualification.
"""
import pathlib as P,json,hashlib,unicodedata as U,collections as C,datetime
import regex as re
from sacrebleu.metrics import CHRF
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";O=D/"ngram-role-facts-v1"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rd(p,h):assert sha(p)==h,str(p);return json.loads(p.read_text())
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
def repair(source,output,direction):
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
# Mechanism fixtures, not evidence of real translation quality.
assert repair("2026年12月5日","၂၀၂၆ ခုနှစ်၊ ဖေဖော်ဝါရီလ ၅ ရက်နေ့","zh-my")[0]=="၂၀၂၆ ခုနှစ်၊ ဒီဇင်ဘာလ ၅ ရက်နေ့"
assert repair("ကျပ် ၃၁၅,၀၀၀","31,000缅元","my-zh")[0]=="315,000缅元"
assert repair("1506室","အခန်း ၁၅၅","zh-my")[0]=="အခန်း ၁၅၀၆"
assert repair("2026年12月5日","၅ ရက်နေ့","zh-my")[0]=="၅ ရက်နေ့"
assert repair("1506室和1507室","အခန်း ၁၅၅","zh-my")[0]=="အခန်း ၁၅၅"
assert repair("2026年2月30日","၂၀၂၆ ခုနှစ်၊ ဖေဖော်ဝါရီလ ၅ ရက်နေ့","zh-my")[1]==[]
assert repair("ကျပ် ၃၁၅,၀၀၀","31,000美元","my-zh")[1]==[]
pins=[("native200","ngram-number-repair-v1","4493d76d46df5c990c579f9c1b566881cf1c119988e747ed520bcd9331b8d8d9",200),("alt35","ngram-number-repair-alt-v1","b43ed0ef21dc5c3083bf6b9af59a1d96618a8ffee7d8e27f4b9ccf74b9d81fbe",35),("rollout16","ngram-number-repair-rollout-v1","132d7ab9f4483a5da79261b2c0b3b7cfafc757f0a63ea4cb76b8da998411274c",16)]
metric=CHRF(word_order=2);rows=[];summary={}
for cohort,folder,h,n in pins:
 x=rd(D/folder/"result.json",h);assert len(x["rows"])==n
 for d in ("zh-my","my-zh"):
  a=[r for r in x["rows"] if r["direction"]==d];z=[]
  for i,r in enumerate(a):
   out={}
   for label,src,text in (("role_only",r["source"],r["baseline"]),("combined",r["source"],r["metrics"]["matched"]["text"]),("unrelated",a[(i+1)%len(a)]["source"],r["baseline"])):
    new,ch,se,ab=repair(src,text,d)
    out[label]=dict(text=new,changes=ch,seen=se,abstentions=ab)
   # reference only after selection
   q=dict(cohort=cohort,id=r["id"],direction=d,source=r["source"],reference=r["reference"],baseline=r["baseline"],anchor_text=r["metrics"]["matched"]["text"],anchor_changes=r["metrics"]["matched"]["changes"],metrics=out)
   rows.append(q);z.append(q)
  scores={}
  for k in ("baseline","anchor_text","role_only","combined","unrelated"):
   texts=[r[k] if k in ("baseline","anchor_text") else r["metrics"][k]["text"] for r in z]
   scores[k]=metric.corpus_score(texts,[[r["reference"] for r in z]]).score
  stats={}
  for k in ("role_only","combined","unrelated"):
   v=[r["metrics"][k] for r in z];stats[k]=dict(changed=sum(bool(q["changes"]) for q in v),edits=sum(len(q["changes"]) for q in v),roles=dict(C.Counter(e["role"] for q in v for e in q["changes"])),seen=dict(C.Counter(e for q in v for e,n in q["seen"].items() for _ in range(n))),abstentions=dict(C.Counter(e for q in v for e,n in q["abstentions"].items() for _ in range(n))))
  summary[cohort+"/"+d]=dict(n=len(z),scores=scores,stats=stats)
assert len(rows)==251
O.mkdir(mode=0o700)
p=O/"result.json"
with p.open("x") as f:json.dump(dict(status="ACTUAL_EXPOSED_ROLE_FACT_DIAGNOSTIC",pins=pins,summary=summary,rows=rows,limits="Hand-authored explicit bilingual role grammar, informed by observed failures; all prior panels exposed. Seven mechanism fixtures. No missing slot insertion, no currency conversion, no inferred weekday, no independent accuracy or deployment. Role-only and combined anchor/role edits overlap; inspect actual source-level changes, not count all as correct."),f,ensure_ascii=False,sort_keys=True,indent=2)
print("RESULT",sha(p),json.dumps(summary),flush=True)
for r in rows:
 if r["metrics"]["combined"]["changes"]:print(json.dumps({k:r[k] for k in ("cohort","id","direction","source","baseline","anchor_text")}|{"combined":r["metrics"]["combined"]},ensure_ascii=False),flush=True)
