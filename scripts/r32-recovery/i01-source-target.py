"""I01 scoped builder target adjudication on the actual 24 train sources.
Freeze source-confirmed targets; do not turn native200 or dev into training."""
import pathlib as P,json,hashlib,collections as C,unicodedata as U,regex as re
from tokenizers import Tokenizer
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";F=R/"r31-scale-training-v1/risk-frozen-v1/dataset-frozen";O=D/"i01-source-target-v1"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rd(p,h):assert sha(p)==h,str(p);return json.loads(p.read_text())
# Decisions are on full target adequacy for this pilot, not a native-speaker certificate.
# T = exact original teacher; R = screened target; H = hold (no target).
reviews={
"zh-my-001882":("H","term","Airport/check-in translation phrasing uncertain across the three; don't force flight registration or boarding inspection."),
"zh-my-000159":("R","identifier_duration","D8714 and two hours eight minutes retained, correct source endpoints; actual Fusion corrupts identifier and 8→6."),
"zh-my-000787":("R","quantity_role","420/1360 yuan, one train ticket and two-night total; teacher adds two hotel receipts; Fusion corrupts values."),
"zh-my-001662":("R","control","Above85% and end-to-end integration test retained; teacher says at least85; preserve strict source relation."),
"zh-my-001441":("H","financial_term","Seven-day notice deposit phrasing is plausible but exact liquidity/account-manager semantics merit native review; not essential pilot."),
"zh-my-000272":("R","fraction_term","One quarter and invertebrates, feeding and breeding; Fusion half and wrong invertebrate term."),
"zh-my-001546":("T","tense","Earlier driving and inability to answer, question retained, not current inability."),
"zh-my-001370":("T","return_exchange","Return/exchange rather than resale; teacher retains prohibition and statutory right; slightly repetitive wording."),
"zh-my-001215":("R","negation_entity","Long-haired dog, do not shave too close, loss of protection and sunburn/mosquito bites."),
"zh-my-000807":("R","lexical","Leather versus knitted gloves and windproof relation; teacher narrows knit to wool; Fusion bandage glove."),
"zh-my-001453":("T","time","Tomorrow morning ten at usual place; Fusion eleven."),
"zh-my-000989":("H","entity","Both screened and teacher don't securely preserve spotted deer specificity; Fusion tiger. Do not admit uncertain species translation."),
"my-zh-000552":("T","date_role","Transfer date November28 2026, not deadline February27."),
"my-zh-001851":("R","entity_correction","Chiang Mai airport and additional visa desk; teacher 钦迈; screened target and Fusion correct."),
"my-zh-001161":("H","entity","Road/4 lanes correct, source does not explicitly say relevant authorities; Mengla spelling and extra actor require review."),
"my-zh-000851":("R","entity_correction","Lashio, quarter2, Union road number36; teacher and Fusion wrong city."),
"my-zh-000082":("R","control","UB-304, 7:15 morning, Yangon international airport and departure preserved."),
"my-zh-000398":("R","entity_term_correction","Taungoo, Bago, Sep3 2026, new rice seed not generic crop; screened target correct."),
"my-zh-000202":("T","lexical","Tamarind juice not sour peach; causal heat and suggestion retained."),
"my-zh-001582":("T","control","Already sent yesterday, possibly spam folder, request search; both actual translations broadly correct."),
"my-zh-001643":("R","actor_time","Change to mobile salary payment last month; source does not say the bank itself began paying; roughly two days then hours."),
"my-zh-000252":("T","action","After ironing unplug; Fusion after powering on changes safety-relevant action."),
"my-zh-000462":("T","quantity_role","First fifty customers receive gifts, not first customer fifty gifts."),
"my-zh-001736":("R","control","Warranty exception for external damage and repair fee; both outputs broadly correct.")
}
p=rd(D/"p0-risk-source-panel-v1/paired-result.json","b7e4db85cfb6976bc3d30667b8815754f40a0089b4d3658ec841af5853394e51")
for k,h in p["files"].items():assert sha(R/k)==h
tp=F/"train-lineage.jsonl";dp=F/"dev-lineage.jsonl";assert sha(tp)=="81f4a7503bad0b80395b5ee9c108a11c95d5232bf6cebd5ad998de641d608018" and sha(dp)=="d06c120da16c862c18c0a702c9e29cc390f5aee918f109af01d2fd323f5731f0"
tr=list(map(json.loads,tp.read_text().splitlines()));dv=list(map(json.loads,dp.read_text().splitlines()));by={r["id"]:r for r in tr}
tokfile=R/"hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06/tokenizer.json";assert sha(tokfile)=="ad96ef9f641b79bb63807bea87cecf1dd0534325b463dad44cccbb3d0c571db7";tok=Tokenizer.from_file(str(tokfile))
norm=lambda s:re.sub(r"[\p{Z}\p{P}\p{C}]","",U.normalize("NFKC",s)).casefold()
# Similarity guard for this small pilot, not a guarantee against paraphrase leakage.
def grams(s):
 s=norm(s);return {s[i:i+3] for i in range(max(0,len(s)-2))} or {s}
def similarity(a,b):
 x,y=grams(a),grams(b);return len(x&y)/max(1,len(x|y))
native=rd(R/"r31-k64-small-v1/flores-zhmy200.json","2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63")["rows"]
protected=[r["source"] for r in native+dv]
rows=[];train=[]
for r in p["rows"]:
 code,kind,reason=reviews[r["id"].removeprefix("gemini-scale01-")];v=by[r["id"]];assert r["source"]==v["source"] and r["reference"]==v["target"] and r["prompt_ids"]==v["input_ids"][:v["response_start"]]
 assert sha(R/r["teacher_request_directory"]/"request.json")==r["teacher_request_sha256"]
 target=r["teacher_k128"] if code=="T" else r["reference"] if code=="R" else None
 review=dict(id=r["id"],direction=r["direction"],group=r["group"],source_sha256=v["source_sha256"],decision=code,kind=kind,reason=reason,target=target)
 if target is not None:
  assert code!="T" or r["teacher_k128_finish"]=="stop"
  near=max(similarity(r["source"],s) for s in protected)
  assert near<.8,(r["id"],near)
  ids=tok.encode(target,add_special_tokens=False).ids;assert tok.decode(ids)==target
  t=dict(id=r["id"],article=r["group"],direction=r["direction"],source=r["source"],target=target,input_ids=r["prompt_ids"]+ids+[120025],response_start=len(r["prompt_ids"]),target_origin="K128_actual" if code=="T" else "screened_mixed_teacher",kind=kind,source_sha256=v["source_sha256"],max_protected_source_trigram_jaccard=near)
  assert len(t["input_ids"])<=512 and len(ids)>=4 and 120025 not in ids
  train.append(t)
 rows.append(review)
assert len(rows)==24 and len(train)==20
# Freeze calibration and development *diagnostic* sources with no previous
# 237 source groups; do not use their references as training labels.
prior=[]
for folder,h in (("ngram-fusion-structure-v1","f6e71f9a6a82244389dae870df279f4b3e22b011f4b150bceaf40a018b6bcf87"),("ngram-shadow-direction-decode-v1","80a1804ccaa18959044a94a98914b89923663c45b04a98c661dba35359f61df7"),("ngram-fact-numeric-holdout-v1","83556fe9508f4b8fa52ca75b69f4d5954eb1756f35d2aab8dce577875c368672"),("ffn-loop-actual-v1","20875e121bec003ec67885b58fcf7d9ac040dd75e14d8113a9efdfd25a35a266")):
 prior+=rd(D/folder/"plan.json",h)["rows"]
prior+=rd(D/"ngram-student-rollout-v1/result.json","ae34947ee8c677dffc864c017225ab81047c7d69502e30855b63265d9a44fe09")["rows"]
groups={r["group"] for r in prior};excluded={norm(r["source"]) for r in tr+native+prior if "source" in r}
splits={"calibration":[],"development":[]}
for d in ("zh-my","my-zh"):
 a=sorted([r for r in dv if r["direction"]==d and r["article"] not in groups and norm(r["source"]) not in excluded and len(r["input_ids"])<=512],key=lambda r:(len(r["input_ids"]),hashlib.sha256(("i01:"+r["id"]).encode()).hexdigest()))
 chosen=[]
 for i in range(12):
  r=a[(2*i+1)*len(a)//24];assert r["article"] not in {x["article"] for x in chosen}
  near=max(similarity(r["source"],s["source"]) for s in train+chosen)
  if near>=.8:raise ValueError((r["id"],near))
  chosen.append(r)
  splits["calibration" if i%3==1 else "development"].append(dict(id=r["id"],article=r["article"],direction=d,source=r["source"],reference=r["target"],prompt_ids=r["input_ids"][:r["response_start"]],source_sha256=r["source_sha256"],max_selected_trigram_jaccard=near))
assert len(splits["calibration"])==8 and len(splits["development"])==16
assert len({r["article"] for r in train+splits["calibration"]+splits["development"]})==44
O.mkdir(mode=0o700)
with (O/"train.jsonl").open("x") as f:
 for r in train:f.write(json.dumps(r,ensure_ascii=False,sort_keys=True)+"\n")
for k,a in splits.items():
 with (O/(k+".json")).open("x") as f:json.dump({"rows":a},f,ensure_ascii=False,indent=2,sort_keys=True)
summary={d:dict(rows=sum(r["direction"]==d for r in train),tokens=sum(len(r["input_ids"])-r["response_start"] for r in train if r["direction"]==d),origins=dict(C.Counter(r["target_origin"] for r in train if r["direction"]==d))) for d in ("zh-my","my-zh")}
result=dict(status="SCOPED_BUILDER_ADJUDICATED_PILOT_DATA",review=rows,summary=summary,files={k:sha(O/k) for k in ("train.jsonl","calibration.json","development.json")},limits="20 selected existing train rows, four HOLD. Builder bilingual screening, not independent human gold. Dev references historical screened labels, no training. Trigram guard not semantic duplicate proof. Source groups/panel exact exclusions, original formal protected set not accessed or used. Enough only for bounded pilot; I04 determines objective and schedule.")
with (O/"result.json").open("x") as f:json.dump(result,f,ensure_ascii=False,sort_keys=True,indent=2)
print("RESULT",sha(O/"result.json"),json.dumps(summary),"FILES",json.dumps(result["files"]),flush=True)
