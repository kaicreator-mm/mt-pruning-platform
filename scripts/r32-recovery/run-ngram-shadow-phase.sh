#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning; D=$R/r32-capability-recovery-v2; S=$D/ngram-shadow-sidecar-v1; O=$D/ngram-shadow-phase-v1; V=$R/r30-k64-distill-v2; P=$HOME/miniconda3/envs/mt-pruning/bin/python
check(){ printf '%s  %s\n' "$1" "$2"|sha256sum -c; }
check e73b714f194ae7def2fd6bdb830b59ddc587c55bb08b2c7564726d5d1879507f "$D/ngram-shadow-phase"
check 620be69711e2c89f80c06be3e5f3d7e3d9ca10b9aec8c76add03fe768a25dfc2 "$D/ngram-shadow-free-v1/result.json"
check f0d97b36daa6a1a060e7b5c50b147e9e1922c524613885226164723a8e0cb05d "$D/ngram-shadow-free-v2/result.json"
check b884bbf8156032f694351bd4f52b51a2233974e2963545230b56a4ad50129b1c "$D/ngram-shadow-free-cumulative-v1.json"
check dbd4d332e159688cb734508dcceba94ec4643eb182692d4a1c8bfeaf2828d0e6 "$S/manifest.json"
check e22da81e6e3c4b4e8ce8cd1dd0eeb8748ca678fb49968a3b2f2345f364af4c13 "$S/layer-18.bin"
check 0f88fa22c974a9875f9fe0395fcfbb5588912053f4462ddea30a0c212212d1e2 "$S/layer-22.bin"
check 2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63 "$R/r31-k64-small-v1/flores-zhmy200.json"
M=$D/anchor-fusion-v1/k64-q4mp.gguf; check a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170 "$M"
"$P" -I -B - "$R" "$D" "$O" <<'PY'
import pathlib as P,json,hashlib,sys
R,D,O=map(P.Path,sys.argv[1:]);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
panel={r["id"]:r for r in json.loads((R/"r31-k64-small-v1/flores-zhmy200.json").read_text())["rows"]};rows=[]
for n in (1,2):
 p=D/f"ngram-shadow-free-v{n}/result.json";z=json.loads(p.read_text())
 for k,h in z["files"].items():assert sha(p.parent/k)==h
 for d in ("zh-my","my-zh"):
  a=sorted([r for r in z["rows"] if r["direction"]==d],key=lambda r:(r["modes"]["3"]["sentence_chrf"]-r["modes"]["1"]["sentence_chrf"],r["id"]))
  assert len(a)==8
  # include the actual observed observer-only loop if present, else bottom delta.
  loops=[r for r in a if r["modes"]["0"]["finish"]=="stop" and r["modes"]["1"]["finish"]=="length"]
  low=loops[0] if loops else a[0];high=next(r for r in reversed(a) if r["id"]!=low["id"])
  for q in (low,high):rows.append(dict(panel[q["id"]],witness=int(n==1 and q is low),prior_batch=n,prior_modes=q["modes"]))
assert len(rows)==8 and len({r["id"] for r in rows})==8 and sum(r["witness"] for r in rows)==2
O.mkdir(mode=0o700)
with (O/"inputs.txt").open("x") as f:
 f.write(str(len(rows))+"\n")
 for r in rows:
  s=len(r["prompt_ids"]);f.write(f'{0 if r["direction"]=="zh-my" else 1} {s} {r["witness"]}\n'+" ".join(map(str,r["prompt_ids"]))+"\n")
old=json.loads((D/"plan.json").read_text())
for n,h in old["runtime_hashes"].items():assert sha(R/"r28-flex/build/bin"/n)==h
with (O/"plan.json").open("x") as f:json.dump({"rows":rows,"input_sha256":sha(O/"inputs.txt"),"modes":{"1":"observe","3":"joint","4":"prefill-only joint including first output decision","5":"decode-only joint after first emitted token"},"limits":"Outcome-selected eight diagnostic sources (extremes per batch/direction plus observer-only loop), not an independent evaluation. Reuse historical modes1/3 with two-source exact witness reruns. No gate tuning. 20 new requests."},f,ensure_ascii=False,sort_keys=True,indent=2)
print("PLAN",sha(O/"plan.json"),"INPUT",sha(O/"inputs.txt"),flush=True)
PY
export LD_LIBRARY_PATH="$R/r20-r1/conda/lib" CUDA_VISIBLE_DEVICES=0
rc=75
for attempt in 1 2 3 4 5 6; do
 test ! -e "$O/raw"
 if bash "$V/lease-step.sh" "r32-shadow-phase-$attempt" gpu 35 --hold-akg-lock -- "$D/ngram-shadow-phase" "$M" "$S" "$O/inputs.txt" "$O/raw"; then rc=0; break; else rc=$?; fi
 if [ "$rc" -ne 75 ]; then exit "$rc"; fi
 sleep 30
done
test "$rc" -eq 0
"$P" -I -B - "$R" "$O" <<'PY'
import pathlib as P,json,hashlib,sys
from tokenizers import Tokenizer
from sacrebleu.metrics import CHRF
R,O=map(P.Path,sys.argv[1:]);p=json.loads((O/"plan.json").read_text());files={};rows=[];w=[]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
q=R/"hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06/tokenizer.json";assert sha(q)=="ad96ef9f641b79bb63807bea87cecf1dd0534325b463dad44cccbb3d0c571db7";tok=Tokenizer.from_file(str(q));metric=CHRF(word_order=2)
for i,r in enumerate(p["rows"]):
 v={k:r["prior_modes"][k] for k in ("0","1","3")}
 for m in ([1,3,4,5] if r["witness"] else [4,5]):
  f=O/"raw"/f"{i}-{m}.json";files[str(f.relative_to(O))]=sha(f);x=json.loads(f.read_text());assert x["mode"]==m and x["direction"]==(0 if r["direction"]=="zh-my" else 1) and 1<=len(x["raw_tokens"])<=640
  assert x["finish"] in ("stop","length")
  if m<=3:
   w.append({"id":r["id"],"mode":m,"exact":x["raw_tokens"]==v[str(m)]["raw_tokens"] and x["finish"]==v[str(m)]["finish"]})
   continue
  ids=x["raw_tokens"][:-1] if x["finish"]=="stop" else x["raw_tokens"];text=tok.decode(ids,skip_special_tokens=True);v[str(m)]=dict(x,text=text,sentence_chrf=metric.sentence_score(text,[r["reference"]]).score)
 rows.append({"id":r["id"],"direction":r["direction"],"source":r["source"],"reference":r["reference"],"modes":v})
assert len(files)==20 and len(w)==4
summary={}
for d in ("zh-my","my-zh"):
 a=[r for r in rows if r["direction"]==d];summary[d]={k:{"mean_sentence":sum(r["modes"][k]["sentence_chrf"] for r in a)/len(a),"length":sum(r["modes"][k]["finish"]=="length" for r in a),"changed_vs_observe":sum(r["modes"][k]["raw_tokens"]!=r["modes"]["1"]["raw_tokens"] for r in a)} for k in ("0","1","3","4","5")}
with (O/"result.json").open("x") as f:json.dump({"status":"ACTUAL_PHASE_SELECTIVE_FREE_TRANSLATION_DIAGNOSTIC","historical_witness_exact":all(q["exact"] for q in w),"witness":w,"plan_sha256":sha(O/"plan.json"),"files":files,"summary":summary,"rows":rows,"limits":p["limits"]+" If witness mismatch, hold historical comparisons. Descriptive only."},f,ensure_ascii=False,sort_keys=True,indent=2)
print("RESULT",sha(O/"result.json"),json.dumps(summary),"WITNESS",json.dumps(w),flush=True)
PY
