"""Explicit magnitude-unit diagnostic (no automatic correction).
Canonical rational value is evidence only, not semantic alignment or a model prediction.
"""
import pathlib as P,json,hashlib,collections as C,unicodedata as U
from fractions import Fraction
import regex as re
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";F=R/"r31-scale-training-v1/risk-frozen-v1/dataset-frozen";O=D/"ngram-magnitude-diagnostic-v1"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rd(p,h):assert sha(p)==h,str(p);return json.loads(p.read_text())
NUM=r"(?<![\p{Nd}.,，])(?P<n>(?:\p{Nd}{1,3}(?:[,，]\p{Nd}{3})+|\p{Nd}+)(?:\.\p{Nd}+)?)(?!\p{Nd}|[.,，]\p{Nd})"
PAT=re.compile(NUM)
SCALE={"zh":{"万亿":10**12,"亿":10**8,"万":10**4},"my":{"ဘီလီယံ":10**9,"သန်း":10**6,"သိန်း":10**5,"ထောင်":10**3}}
def magnitude(lang,s):
 z=[];sc=SCALE[lang];alt="|".join(map(re.escape,sorted(sc,key=len,reverse=True)))
 for m in PAT.finditer(s):
  v="".join(str(U.decimal(c)) if U.category(c)=="Nd" else c for c in m.group("n")).replace(",","").replace("，","")
  n=Fraction(v)
  before=s[:m.start()];after=s[m.end():]
  left=re.search("("+alt+r")\s*$",before) if lang=="my" else None
  right=re.match(r"\s*("+alt+")",after)
  if not(left or right):continue
  a,b=m.span();u=right.group(1) if right else left.group(1)
  if left:a=left.start()
  if right:b=m.end()+right.end()
  # duplicated unit, adjacent signed values, compound units/ranges or shared spans not safe for editing.
  flags=[]
  if left and right:flags.append("two_sided_unit")
  if re.search(r"[-−+]\s*$",before):flags.append("sign")
  if lang=="zh" and re.match(r"[\s]*[零一二三四五六七八九十百千万亿\p{Nd}]",s[b:]):flags.append("compound")
  if n<0:flags.append("negative")
  z.append(dict(span=[a,b],text=s[a:b],unit=u,value=str(n*sc[u]),flags=flags))
 for a,b in zip(z,z[1:]):
  if a["span"][1]>b["span"][0]:a["flags"].append("overlap");b["flags"].append("overlap")
 return z
def assess(d,s,t):
 a,b=d.split("-");x,y=magnitude(a,s),magnitude(b,t)
 if not x:return "no_explicit_source_scale",x,y
 if len(x)!=len(y):return "count_mismatch",x,y
 if any(q["flags"] for q in x+y):return "ambiguous",x,y
 if [q["value"] for q in x]==[q["value"] for q in y]:return "ordered_magnitude_match",x,y
 return "ordered_magnitude_mismatch",x,y
assert magnitude("zh","3.4 亿")[0]["value"]=="340000000"
assert magnitude("my","သန်း ၃၄၀")[0]["value"]=="340000000"
assert magnitude("my","၃၄၀ သန်း")[0]["value"]=="340000000"
assert magnitude("my","သန်း ၄.၄ သန်း")[0]["flags"]==["two_sided_unit"]
assert assess("zh-my","5亿","သန်း ၅")[0]=="ordered_magnitude_mismatch"
p=F/"train-lineage.jsonl";assert sha(p)=="81f4a7503bad0b80395b5ee9c108a11c95d5232bf6cebd5ad998de641d608018";train=[json.loads(l) for l in p.read_text().splitlines()];assert len(train)==2000
stats={};supports=C.defaultdict(set)
for d in ("zh-my","my-zh"):
 c=C.Counter()
 for r in train:
  if r["direction"]!=d:continue
  status,x,y=assess(d,r["source"],r["target"]);c[status]+=1
  if status=="ordered_magnitude_match":
   for a,b in zip(x,y):supports[d,a["unit"],b["unit"]].add(r["article"])
 stats[d]=dict(c)
pins=[("native200","ngram-number-repair-v1","4493d76d46df5c990c579f9c1b566881cf1c119988e747ed520bcd9331b8d8d9",200),("alt35","ngram-number-repair-alt-v1","b43ed0ef21dc5c3083bf6b9af59a1d96618a8ffee7d8e27f4b9ccf74b9d81fbe",35),("rollout16","ngram-number-repair-rollout-v1","132d7ab9f4483a5da79261b2c0b3b7cfafc757f0a63ea4cb76b8da998411274c",16)]
rows=[];summary={}
def add(cohort,id,d,mode,s,t):
 status,x,y=assess(d,s,t);rows.append(dict(cohort=cohort,id=id,direction=d,mode=mode,status=status,source=s,output=t,source_magnitudes=x,output_magnitudes=y))
for k,f,h,n in pins:
 x=rd(D/f/"result.json",h);assert len(x["rows"])==n
 for r in x["rows"]:add(k,r["id"],r["direction"],"baseline",r["source"],r["baseline"])
x=rd(D/"ngram-shadow-zhmy-native-v1/result.json","4093063d59d7c2010dee61e12426fbadbbaea2b338218279ec7b9fb5a2169875")
for k,h in x["files"].items():assert sha(D/"ngram-shadow-zhmy-native-v1"/k)==h
for r in x["rows"]:
 for mode in ("observe","selected"):add("native32",r["id"],r["direction"],mode,r["source"],r["modes"][mode]["text"])
assert len(rows)==315
for r in rows:
 k="/".join((r["cohort"],r["direction"],r["mode"]));summary.setdefault(k,C.Counter())[r["status"]]+=1
support=[dict(direction=k[0],source_unit=k[1],target_unit=k[2],groups=len(v)) for k,v in sorted(supports.items())]
O.mkdir(mode=0o700);p=O/"result.json"
with p.open("x") as f:json.dump(dict(status="ACTUAL_EXPLICIT_MAGNITUDE_DIAGNOSTIC",train_stats=stats,train_unit_pair_support=support,summary=summary,rows=rows,limits="Hand-authored explicit decimal multiplier normalization only, no Chinese number words, no full quantity role alignment. Same-order equality is diagnostic not semantic truth. Ambiguous, missing and mismatched spans are not repaired. Native32 overlaps native200 source panel; two modes are not independent sources."),f,ensure_ascii=False,sort_keys=True,indent=2)
print("RESULT",sha(p),"TRAIN",json.dumps(stats),"SUPPORT",json.dumps(support,ensure_ascii=False),"SUMMARY",json.dumps(summary),flush=True)
for r in rows:
 if r["status"] not in ("no_explicit_source_scale","ordered_magnitude_match"):print(json.dumps(r,ensure_ascii=False),flush=True)
