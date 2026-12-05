"""P0 task gap inventory from existing actual matched K128 and K64 Fusion requests.
No inference or training. Reference score is a triage signal, not semantic truth.
"""
import pathlib as P,json,hashlib,collections as C,unicodedata as U
import numpy as np
import regex as re
from sacrebleu.metrics import CHRF
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";O=D/"p0-native-task-gap-v1"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rd(p,h):assert sha(p)==h,str(p);return json.loads(p.read_text())
panel=rd(R/"r31-k64-small-v1/flores-zhmy200.json","2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63")["rows"];assert len(panel)==200
pins=[("teacher","r30-wide-fd600-v1/K128q4","0cc923a4c930a8d327c2b13e152ed4b905d1a8ccb8cebaf26cebd494a4f0f9c3","5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619"),("fusion","r32-anchor-fusion-native200-v1/fusion","26a3443dca0ef8296d624836f24f59c2630a3c6755945f8d6bd2454259709ba2","a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170")]
ids={r["id"] for r in panel};data={};files={}
for label,root,h,model in pins:
 p=R/root/"runs.jsonl";assert sha(p)==h
 a=[json.loads(l) for l in p.read_text().splitlines()];v=[r for r in a if r["id"] in ids and not r["repeat"]];assert len(v)==200 and {r["id"] for r in v}==ids
 data[label]={}
 for r in v:
  assert r["model_sha256"]==model
  q=p.parent/r["request_directory"]
  for n,k in (("request.json","request_sha256"),("response.json","response_sha256"),("server.log","server_log_sha256")):
   f=q/n;assert sha(f)==r[k];files[str(f.relative_to(R))]=r[k]
  req=json.loads((q/"request.json").read_text());resp=json.loads((q/"response.json").read_text())
  assert resp["content"]==r["text"] and resp["tokens"]==r["raw_tokens"]
  data[label][r["id"]]=(r,req)
assert len(files)==1200
metric=CHRF(word_order=2);rows=[]
for r in panel:
 a,ar=data["teacher"][r["id"]];b,br=data["fusion"][r["id"]]
 assert ar==br and ar["prompt"]==r["prompt_ids"] and a["direction"]==b["direction"]==r["direction"]
 x=dict(id=r["id"],direction=r["direction"],source=r["source"],reference=r["reference"],prompt_length=len(r["prompt_ids"]),request_sha256=a["request_sha256"],teacher=a["text"],fusion=b["text"],teacher_finish=a["finish"],fusion_finish=b["finish"],teacher_tokens=len(a["raw_tokens"]),fusion_tokens=len(b["raw_tokens"]))
 for k in ("teacher","fusion"):x[k+"_score"]=metric.sentence_score(x[k],[r["reference"]]).score
 x["gap"]=x["teacher_score"]-x["fusion_score"];rows.append(x)
summary={};selected=[]
# Previously exposed component-risk cases are excluded only from new manual triage, not aggregate.
old=rd(D/"component-intervention-v1/factorial-risk-cases.json","af1494b81a90b65ffc8ed08c81506505002f6503185b83af2565ef6393fd893c");exclude={r["id"] for r in old}
for d in ("zh-my","my-zh"):
 a=[r for r in rows if r["direction"]==d];assert len(a)==100
 q=np.array([r["gap"] for r in a]);ix=np.random.default_rng(127).integers(0,100,(10000,100))
 z={k:metric.corpus_score([r[k] for r in a],[[r["reference"] for r in a]]).score for k in ("teacher","fusion")}
 summary[d]=dict(corpus=z,teacher_minus_fusion_mean=float(q.mean()),ci95=np.quantile(q[ix].mean(1),[.025,.975]).tolist(),teacher_ahead_5=int((q>5).sum()),fusion_ahead_5=int((q< -5).sum()),within_5=int((abs(q)<=5).sum()),teacher_ahead_15=int((q>15).sum()),fusion_ahead_15=int((q< -15).sum()),teacher_length=sum(r["teacher_finish"]=="length" for r in a),fusion_length=sum(r["fusion_finish"]=="length" for r in a))
 b=[r for r in a if r["id"] not in exclude]
 # Fixed small source review: four largest positive gaps, one shared low-scoring, one student-ahead control.
 chosen=[]
 for k,r in enumerate(sorted(b,key=lambda r:(-r["gap"],r["id"]))[:4]):chosen.append(dict(r,selection="teacher_ahead"))
 rest=[r for r in b if r["id"] not in {x["id"] for x in chosen}]
 chosen.append(dict(min(rest,key=lambda r:(max(r["teacher_score"],r["fusion_score"]),r["id"])),selection="both_low"))
 rest=[r for r in rest if r["id"] not in {x["id"] for x in chosen}]
 chosen.append(dict(min(rest,key=lambda r:(r["gap"],r["id"])),selection="fusion_ahead_control"))
 selected+=chosen
O.mkdir(mode=0o700);p=O/"result.json"
with p.open("x") as f:json.dump(dict(status="ACTUAL_MATCHED_NATIVE_TASK_GAP_INVENTORY",pins=pins,files=files,summary=summary,rows=rows,selected=selected,limits="Native200 exposed development only. Same requests and raw artifacts verified, model weights/precision differ (Q4 teacher vs MP fusion); gap is not solely pruning. Sentence chrF++ selection is diagnostic not representative; source-level semantic interpretation required; no native labels for training."),f,ensure_ascii=False,sort_keys=True,indent=2)
print("RESULT",sha(p),json.dumps(summary),flush=True)
for r in selected:print(json.dumps({k:r[k] for k in ("id","direction","selection","source","reference","teacher","fusion","gap")},ensure_ascii=False))
