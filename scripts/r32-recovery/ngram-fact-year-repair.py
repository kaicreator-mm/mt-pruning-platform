"""Source-grounded deterministic year repair replay; not deployed."""
import pathlib as P,json,hashlib,re,unicodedata as U,collections as C
from sacrebleu.metrics import CHRF
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";O=D/"ngram-fact-year-repair-v1"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rd(p,h):assert sha(p)==h,str(p);return json.loads(p.read_text())
p=rd(D/"ngram-fact-memory-v1/result.json","21f8237f3e19b53cffa2df25d0d7a04a0e0387ac6092acc035b877842998a832")
panel=rd(R/"r31-k64-small-v1/flores-zhmy200.json","2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63")
ref={r["id"]:r for r in panel["rows"]}
def norm(s):return "".join(str(U.decimal(c)) if c.isdecimal() else c for c in s)
def slots(s,l):
 pat=r"(?<![0-9])([0-9]{1,4})\s*(?:ခုနှစ်|နှစ်)" if l=="my" else r"(?<![0-9])([0-9]{1,4})\s*年(?!代)"
 return list(re.finditer(pat,norm(s)))
def repair(s,t,d):
 sl,tl=d.split("-");a=[m for m in slots(s,sl) if 1000<=int(m[1])<=2099];b=slots(t,tl)
 if len(a)!=1 or len(b)!=1 or int(a[0][1])==int(b[0][1]):return t,None
 # Restrict to a unique explicit Gregorian-like source year and one explicit target
 # year slot (3-digit omission or 4-digit year). No word/quantity substitutions.
 if not 100<=int(b[0][1])<=2099:return t,None
 i,j=b[0].span(1);old=t[i:j];zero={ord(c)-U.decimal(c) for c in old}
 if len(zero)!=1:return t,None
 k=next(iter(zero));new="".join(chr(k+int(c)) for c in a[0][1])
 return t[:i]+new+t[j:],dict(old=old,new=new,start=i,end=j)
metric=CHRF(word_order=2);rows=[]
for r in p["rows"]:
 q=ref[r["id"]];assert q["source"]==r["source"];after,edit=repair(r["source"],r["output"],r["direction"])
 before=r["output"];old=metric.sentence_score(before,[q["reference"]]).score;new=metric.sentence_score(after,[q["reference"]]).score
 rows.append(dict(id=r["id"],direction=r["direction"],source=r["source"],before=before,after=after,edit=edit,score_before=old,score_after=new,explicit_year_source=r["source_explicit_years"]))
summary={}
for d in ("zh-my","my-zh"):
 a=[r for r in rows if r["direction"]==d];v=[r for r in a if r["edit"]];summary[d]={"digit_sources":len(a),"explicit_year_sources":sum(bool(r["explicit_year_source"]) for r in a),"edited":len(v),"edited_ids":[r["id"] for r in v],"edited_mean_chrf_delta":sum(r["score_after"]-r["score_before"] for r in v)/max(1,len(v))}
O.mkdir(mode=0o700);f=O/"result.json"
with f.open("x") as h:json.dump(dict(status="ACTUAL_SOURCE_CONDITIONED_YEAR_REPAIR_REPLAY",diagnostic_sha256=sha(D/"ngram-fact-memory-v1/result.json"),summary=summary,rows=rows,limits="Rule developed on exposed native200; deterministic same-slot replay, not fresh independent accuracy or general date/quantity repair. Only explicit unique year and explicit target slot, no reference used to decide edits. Builder verifies actual edited facts; other errors may persist."),h,ensure_ascii=False,sort_keys=True,indent=2)
print("RESULT",sha(f),json.dumps(summary))
for r in rows:
 if r["edit"]:print("EDIT",json.dumps(r,ensure_ascii=False))
