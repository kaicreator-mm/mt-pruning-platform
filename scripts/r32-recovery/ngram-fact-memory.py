"""Conservative source-year memory diagnostic on exact existing native200."""
import pathlib as P,json,hashlib,re,unicodedata as U,collections as C
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";O=D/"ngram-fact-memory-v1"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
p=R/"r31-k64-small-v1/flores-zhmy200.json";assert sha(p)=="2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63"
panel=json.loads(p.read_text());jp=R/"r32-anchor-fusion-native200-v1/fusion/runs.jsonl";assert sha(jp)=="26a3443dca0ef8296d624836f24f59c2630a3c6755945f8d6bd2454259709ba2"
runs=[json.loads(s) for s in jp.read_text().splitlines()];assert len(runs)==202
j={r["id"]:r for r in runs if not r["repeat"]};assert len(j)==200
def norm(s):return "".join(str(U.decimal(c)) if c.isdecimal() else c for c in U.normalize("NFC",s))
def nums(s):return [m.group().replace(",","") for m in re.finditer(r"(?<![0-9])(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?(?![0-9])",norm(s))]
def slots(s,l):
 pat=r"(?<![0-9])([0-9]{1,4})\s*(?:ခုနှစ်|နှစ်)" if l=="my" else r"(?<![0-9])([0-9]{1,4})\s*年(?!代)"
 return [int(m.group(1)) for m in re.finditer(pat,norm(s))]
rows=[];summary={}
for r in panel["rows"]:
 z=j[r["id"]];assert z["model_sha256"]=="a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170"
 if not any(c.isdecimal() for c in r["source"]):continue
 s,t=r["direction"].split("-");a=nums(r["source"]);b=nums(z["text"]);sy=[v for v in slots(r["source"],s) if 1000<=v<=2099];ty=slots(z["text"],t)
 rows.append(dict(id=r["id"],direction=r["direction"],source=r["source"],output=z["text"],source_numbers=a,target_numbers=b,raw_digit_multiset_equal=C.Counter(a)==C.Counter(b),source_explicit_years=sy,target_year_slots=ty,year_review_candidate=len(sy)==len(ty)==1 and sy[0]!=ty[0]))
for d in ("zh-my","my-zh"):
 a=[r for r in rows if r["direction"]==d];summary[d]={"digit_sources":len(a),"raw_digit_multiset_mismatch":sum(not r["raw_digit_multiset_equal"] for r in a),"explicit_year_sources":sum(bool(r["source_explicit_years"]) for r in a),"year_review_candidates":[r["id"] for r in a if r["year_review_candidate"]]}
O.mkdir(mode=0o700);f=O/"result.json"
with f.open("x") as h:json.dump(dict(status="ACTUAL_SOURCE_FACT_MEMORY_NUMERIC_DIAGNOSTIC",panel_sha256=sha(p),journal_sha256=sha(jp),summary=summary,rows=rows,limits="Digit mismatch advisory, not semantic error; number words, conversions and dates can differ. Single explicit year-slot candidates require semantic review. No automatic repair."),h,ensure_ascii=False,sort_keys=True,indent=2)
print("RESULT",sha(f),json.dumps(summary))
for r in rows:
 if r["year_review_candidate"]:print("YEAR",json.dumps(r,ensure_ascii=False))
