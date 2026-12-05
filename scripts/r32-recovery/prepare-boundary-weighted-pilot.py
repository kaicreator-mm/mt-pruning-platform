"""Prepare matched error-boundary weighted CE pilot, not a release dataset."""
import pathlib as P,json,hashlib,random,collections as C
from tokenizers import Tokenizer
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";O=D/"boundary-weighted-pilot-v1"
H=R/"hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06/tokenizer.json"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def check(p,h):assert sha(p)==h,str(p)
def save(p,x):
 with p.open("x") as f:json.dump(x,f,ensure_ascii=False,sort_keys=True,allow_nan=False,indent=2)
 return sha(p)
old=D/"semantic-boundary-v1/result.json";new=D/"boundary-recovery-v2/result.json";prior=D/"matched-pilot-v1/plan.json";panel=R/"r30-distill-v3/panels/alt-train480.json"
for p,h in [(old,"31175d330c47c8fb8b88bdd9424485e8cd567692bff3b857fd345daf5e980a44"),(new,"4417fff408f4e9b2f3aa2188009d722f32f2345adb2898412b9844122b1db7b6"),(prior,"975c485bc7f9b373ae6affa8c5b6e1583c88a7cd3bcd56ef5bb37ce6520db2c3"),(panel,"304ec85ec33dea3007854234beda3862085d4ca6ce92b10aa15e739c368c2f5e")]:check(p,h)
tok=Tokenizer.from_file(str(H));p=read(prior);by={r["id"]:r for r in read(panel)["rows"]}
choices=[
("12212.17628","ဇူလိုင်လ ၁၁ ရက်နေ့အထိ အလောင်း ၅၅၀","date and quantity correct; teacher clean-prompt control, not student prefix"),
("82106.8945","အောက်တိုဘာလ ၆ ရက် စနေနေ့","correct time, town and three days"),
("78929.17693","ခဲပါဝင်မှု","lead, concentration and consequence correct"),
("66363.9414","ကြံ့","rhino and surrounding objects retained"),
("441735.5181","189人","189 and nationality retained"),
("202041.12825","66岁","age and retirement reason retained"),
("73440.1405","360度","360 degree penalty retained; literal wording"),
("9058.8162","18世纪末","source 18th century; geographic phrasing approximate")]
all={x["source_id"]:x for x in read(old)["rows"] if x["mode"]=="before"};all.update({x["source_id"]:x for x in read(new)["rows"]})
train=[]
for k,marker,note in choices:
 i="t:SNT."+k;r=all[i];q=by[i];assert q["split"]=="train" and r["direction"]==q["direction"]
 full=r.get("continued_full",r.get("teacher_continued_full"));a=r["prefix_tokens"]+r.get("continuation_tokens",r.get("teacher_continuation_tokens"))
 assert a[-1]==120025 and r["finish"]=="eos" and tok.decode(a[:-1])==full and full.count(marker)==1
 start=full.index(marker);end=start+len(marker)
 pre=full[:start];through=full[:end]
 prefs=[tok.decode(a[:j]) for j in range(len(a))]
 lo=max(j for j,z in enumerate(prefs) if "�" not in z and pre.startswith(z) and full.startswith(z))
 hi=min(j for j,z in enumerate(prefs) if "�" not in z and z.startswith(through) and full.startswith(z))
 assert len(r["prefix_tokens"])<=lo<hi<len(a)
 ids=q["prompt_ids"]+a;assert len(ids)<=320
 train.append(dict(id=i,article=q["article"],direction=q["direction"],input_ids=ids,response_start=len(q["prompt_ids"]),focus_indices=list(range(lo,hi)),review_note=note,kind="targeted",focus_text=marker,student_prefix_tokens=len(r["prefix_tokens"]),target_sha256=hashlib.sha256(full.encode()).hexdigest()))
replay={"t:SNT.88162.11293","t:SNT.111584.19317","t:SNT.78430.5299","t:SNT.37293.11263"}
for r in p["rows"]["train"]:
 if r["id"] in replay:train.append(dict(r,focus_indices=[],kind="replay"))
hold=[dict(r,focus_indices=[],kind="holdout") for r in p["rows"]["holdout"]]
assert C.Counter((r["direction"],r["kind"]) for r in train)=={("zh-my","targeted"):4,("my-zh","targeted"):4,("zh-my","replay"):2,("my-zh","replay"):2}
assert len({r["article"] for r in train+hold})==16
bydir={d:sorted([r for r in train if r["direction"]==d],key=lambda x:(len(x["input_ids"]),x["id"])) for d in ("zh-my","my-zh")}
schedule=[]
for e in range(4):
 b=[[r["id"] for r in bydir["zh-my"][i:i+2]+bydir["my-zh"][i:i+2]] for i in (0,2,4)]
 random.Random(127*1009+e*17).shuffle(b);schedule.extend(b)
O.mkdir(mode=0o700)
result={"status":"MATCHED_BOUNDARY_WEIGHTED_CE_RESEARCH_ONLY","source_artifacts":{str(x.relative_to(R)):sha(x) for x in (old,new,prior,panel,H)},"base_sha256":"277a225bbbef723537da9d7be8184b3dc6efefde696f768cc9d447d1f023c7e4","mask_sha256":"b215a0d2c00c75416999dbaf61d3dfb1af5a85bebd01d534c3ec550e3f2188c3","rows":{"train":train,"holdout":hold},"schedule":schedule,"seed":127,"lr":5e-5,"steps":12,"batch":4,"arms":["ce","boundary_ce"],"focus_weight":3.0,"limits":"Eight builder-reviewed corrected sequences, four replay, four historical holdout. Source-derived target span; not all suffix tokens equally weighted, same target sequences and schedule, weighted denominator per direction. Seven nonempty student prefixes and one empty. Exclude prefixes with earlier wrong union or uncertain place, exclude loop control and other HOLD. Small research-only matched pilot; no independent release quality or claim of generalization. Same fresh base and export precision as T03."}
print("PLAN",save(O/"plan.json",result),flush=True)
for r in train:print(r["id"],len(r["input_ids"]),r["kind"],r["focus_indices"],flush=True)
