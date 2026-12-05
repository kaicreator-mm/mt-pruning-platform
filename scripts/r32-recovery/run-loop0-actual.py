"""Loop-0 actual no-hook inference. Witness first, then fixed new-source panel.
Only called under the existing shared GPU lease. Fresh output paths, exact libs.
"""
import pathlib as P,json,hashlib,os,sys,subprocess,time,collections as C,unicodedata as U,regex as re
import numpy as np
from tokenizers import Tokenizer
from sacrebleu.metrics import CHRF
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";O=D/"ffn-loop-actual-v1";B=R/"r28-flex/build/bin";I=D/"ffn-loop-runtime-v1";F=R/"r31-scale-training-v1/risk-frozen-v1/dataset-frozen";M=D/"anchor-fusion-v1/k64-q4mp.gguf";CROOT=R/"r20-r1/conda"
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(8<<20),b""):h.update(b)
 return h.hexdigest()
def rd(p,h):assert sha(p)==h,str(p);return json.loads(p.read_text())
def put(p,x):
 with p.open("x") as f:json.dump(x,f,ensure_ascii=False,sort_keys=True,indent=2)
 return sha(p)
pins={"driver":"4a614c429dd597083690bbc64a68409ed721b13a43fe552aae068adeba0b26f8","original":"8871ebda57ce6089c71c381579e0062a1c49e9bb2cdf0fd6dfd0cc6616a95110","loop":"6dfc190b266499c8c52528a472a2eb11b1b2e2503236b9b6409aa7e9bceda6bd","model":"a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170"}
assert sha(D/"loop0-greedy")==pins["driver"] and sha(B/"libllama.so")==pins["original"] and sha(I/"libllama.so")==pins["loop"]
build=rd(I/"result.json","c391b0c4d3b6eb36216e204e44afe6bbaf78d147b1d13cf927f85a065ff91c0b")
assert build["library_sha256"]==pins["loop"]
plan=rd(I/"build-plan.json",build["plan_sha256"])
for k,v in plan["unchanged_backend_libraries"].items():assert sha(B.parent/k)==v
def inputs(path,rows):
 with path.open("x") as f:
  f.write(str(len(rows))+"\n")
  for r in rows:f.write(f'{0 if r["direction"]=="zh-my" else 1} {len(r["prompt_ids"])}\n'+" ".join(map(str,r["prompt_ids"]))+"\n")
if sys.argv[1]=="prepare":
 assert sha(M)==pins["model"]
 prior=[]
 for folder,h in (("ngram-fusion-structure-v1","f6e71f9a6a82244389dae870df279f4b3e22b011f4b150bceaf40a018b6bcf87"),("ngram-shadow-direction-decode-v1","80a1804ccaa18959044a94a98914b89923663c45b04a98c661dba35359f61df7"),("ngram-fact-numeric-holdout-v1","83556fe9508f4b8fa52ca75b69f4d5954eb1756f35d2aab8dce577875c368672")):
  prior+=rd(D/folder/"plan.json",h)["rows"]
 prior+=rd(D/"ngram-student-rollout-v1/result.json","ae34947ee8c677dffc864c017225ab81047c7d69502e30855b63265d9a44fe09")["rows"]
 groups={r["group"] for r in prior};assert len(groups)==237
 norm=lambda s:re.sub(r"[\p{Z}\p{P}\p{C}]","",U.normalize("NFKC",s)).casefold()
 tp=F/"train-lineage.jsonl";dp=F/"dev-lineage.jsonl";assert sha(tp)=="81f4a7503bad0b80395b5ee9c108a11c95d5232bf6cebd5ad998de641d608018" and sha(dp)=="d06c120da16c862c18c0a702c9e29cc390f5aee918f109af01d2fd323f5731f0"
 tr=[json.loads(l) for l in tp.read_text().splitlines()];dv=[json.loads(l) for l in dp.read_text().splitlines()]
 native=rd(R/"r31-k64-small-v1/flores-zhmy200.json","2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63")["rows"]
 excluded={norm(r["source"]) for r in tr+native+[r for r in prior if "source" in r]}
 rows=[]
 for d in ("zh-my","my-zh"):
  a=sorted([r for r in dv if r["direction"]==d and r["article"] not in groups and norm(r["source"]) not in excluded and 1<=r["response_start"]<=512],key=lambda r:(r["response_start"],hashlib.sha256(("loop0:"+r["id"]).encode()).hexdigest()))
  assert len(a)>=8
  for i in range(8):
   r=a[(2*i+1)*len(a)//16];rows.append(dict(id=r["id"],group=r["article"],source=r["source"],reference=r["target"],direction=d,prompt_ids=r["input_ids"][:r["response_start"]]))
 assert len(rows)==16 and len({r["group"] for r in rows})==16
 A=D/"ngram-shadow-free-v2";x=rd(A/"result.json","f0d97b36daa6a1a060e7b5c50b147e9e1922c524613885226164723a8e0cb05d")
 p=rd(A/"plan.json","778522ac438f608b7b4ff61ee1778fd87d0e7835579a82557479c5159914f006")
 for k,h in x["files"].items():assert sha(A/k)==h
 old={r["id"]:r for r in x["rows"]};w=[]
 for d in ("zh-my","my-zh"):
  a=[r for r in p["rows"] if r["direction"]==d and old[r["id"]]["modes"]["0"]["finish"]=="stop"]
  r=min(a,key=lambda r:len(old[r["id"]]["modes"]["0"]["raw_tokens"]));w.append(dict(r,expected=old[r["id"]]["modes"]["0"]))
 O.mkdir(mode=0o700);inputs(O/"witness.txt",w);inputs(O/"panel.txt",rows)
 print("PLAN",put(O/"plan.json",dict(pins=pins,rows=rows,witness=w,witness_input_sha256=sha(O/"witness.txt"),panel_input_sha256=sha(O/"panel.txt"),limits="Two historical no-hook witnesses, original library and isolated off exact token equivalence. Then 16 additional length-stratified development sources excluded from 237 prior groups and normalized train/native sources; three frozen modes off, scale 1.25 and one extra FFN pass gamma .25. No independent qualification, no attention recurrence or cache reuse changes.")),flush=True)
 sys.exit(0)
assert sys.argv[1]=="run"
p=json.loads((O/"plan.json").read_text());assert p["pins"]==pins and sha(O/"panel.txt")==p["panel_input_sha256"] and sha(O/"witness.txt")==p["witness_input_sha256"]
def run(label,mode,which,isolated):
 out=O/label;log=O/(label+".log");lib=I if isolated else B
 env=dict(os.environ,MT_R32_FFN_LOOP_MODE=mode,LD_LIBRARY_PATH=str(lib)+":"+str(B)+":"+str(CROOT/"lib"),CUDA_VISIBLE_DEVICES="0")
 peak=0;start=time.monotonic()
 with log.open("x") as f:
  q=subprocess.Popen([str(D/"loop0-greedy"),str(M),str(O/which),str(out),str(lib/"libllama.so")],env=env,stdout=f,stderr=subprocess.STDOUT)
  try:
   while q.poll() is None:
    z=subprocess.run(["nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits"],capture_output=True,text=True,timeout=10)
    if z.returncode==0:peak=max(peak,int(z.stdout.strip().splitlines()[0]))
    time.sleep(3)
   assert q.returncode==0,(label,q.returncode)
  finally:
   if q.poll() is None:q.terminate();q.wait(timeout=15)
 n=2 if which=="witness.txt" else 16
 a=[json.loads((out/f"{i}.json").read_text()) for i in range(n)]
 assert len(list(out.glob("*.json")))==n
 for i,r in enumerate(a):
  pr=(p["witness"] if n==2 else p["rows"])[i]
  assert r["mode"]==mode and r["direction"]==(0 if pr["direction"]=="zh-my" else 1) and r["kv_final"]==len(pr["prompt_ids"])+len(r["raw_tokens"])-2 and r["finish"] in ("stop","length")
 print("COMPLETE",label,"peak_sample_mib",peak,flush=True)
 return a,dict(peak_sample_mib=peak,wall_seconds=time.monotonic()-start,log_sha256=sha(log))
runs={}
a,runs["witness-original"]=run("witness-original","off","witness.txt",False)
b,runs["witness-off"]=run("witness-off","off","witness.txt",True)
w=[dict(id=r["id"],original_exact=u["raw_tokens"]==r["expected"]["raw_tokens"] and u["finish"]==r["expected"]["finish"],off_exact=v["raw_tokens"]==u["raw_tokens"] and v["finish"]==u["finish"]) for r,u,v in zip(p["witness"],a,b)]
put(O/"witness-result.json",dict(witness=w,runs=runs))
assert all(r["original_exact"] and r["off_exact"] for r in w),"off witness mismatch"
# On the same two historical prompts, first prove actual scale and loop execution.
for mode in ("scale","loop"):_,runs["witness-"+mode]=run("witness-"+mode,mode,"witness.txt",True)
rows=[dict(r,modes={}) for r in p["rows"]]
t=R/"hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06/tokenizer.json";assert sha(t)=="ad96ef9f641b79bb63807bea87cecf1dd0534325b463dad44cccbb3d0c571db7";tok=Tokenizer.from_file(str(t));metric=CHRF(word_order=2)
for mode in ("off","scale","loop"):
 a,runs[mode]=run(mode,mode,"panel.txt",True)
 for r,x in zip(rows,a):
  text=tok.decode(x["raw_tokens"][:-1] if x["finish"]=="stop" else x["raw_tokens"],skip_special_tokens=True);r["modes"][mode]=dict(x,text=text,sentence_chrf=metric.sentence_score(text,[r["reference"]]).score)
summary={}
for d in ("zh-my","my-zh"):
 a=[r for r in rows if r["direction"]==d];z={}
 for mode in ("off","scale","loop"):
  v=[r["modes"][mode] for r in a];tokens=sum(len(q["raw_tokens"])-1 for q in v);ms=sum(q["decode_ms"] for q in v)
  z[mode]=dict(corpus=metric.corpus_score([q["text"] for q in v],[[r["reference"] for r in a]]).score,length=sum(q["finish"]=="length" for q in v),changed=sum(q["raw_tokens"]!=r["modes"]["off"]["raw_tokens"] for r,q in zip(a,v)),decode_tokens_per_s=tokens*1000/ms,prefill_ms=sum(q["prefill_ms"] for q in v))
 comp={};ix=np.random.default_rng(127).integers(0,8,(10000,8))
 for u,v in (("scale","off"),("loop","off"),("loop","scale")):
  q=np.array([r["modes"][u]["sentence_chrf"]-r["modes"][v]["sentence_chrf"] for r in a]);comp[u+"-"+v]=dict(mean=float(q.mean()),ci95=np.quantile(q[ix].mean(1),[.025,.975]).tolist())
 summary[d]=dict(modes=z,comparisons=comp)
files={str(f.relative_to(O)):sha(f) for f in O.glob("*/*.json")}
assert len(files)==56
print("RESULT",put(O/"result.json",dict(status="ACTUAL_LOOP0_FFN_RECURRENCE_DIAGNOSTIC",plan_sha256=sha(O/"plan.json"),witness=w,runs=runs,files=files,summary=summary,rows=rows,limits=p["limits"]+" GPU memory sampled, not exact allocator peak. No hook inspection of second router; actual graph source and execution, not route-level causal evidence.")),json.dumps(summary),flush=True)
