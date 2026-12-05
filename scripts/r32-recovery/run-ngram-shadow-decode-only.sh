#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning; D=$R/r32-capability-recovery-v2; S=$D/ngram-shadow-sidecar-v1; P=$HOME/miniconda3/envs/mt-pruning/bin/python; V=$R/r30-k64-distill-v2; A=$D/ngram-shadow-free-v2; O=$D/ngram-shadow-decode-only-v1
check(){ printf '%s  %s\n' "$1" "$2"|sha256sum -c; }
check 8fd43adfb7e1a488ab059e9a02182b9e5150e472ba5b56ff06fabd4451b95b30 "$D/ngram-shadow-decode-only"
check f0d97b36daa6a1a060e7b5c50b147e9e1922c524613885226164723a8e0cb05d "$A/result.json"
check 778522ac438f608b7b4ff61ee1778fd87d0e7835579a82557479c5159914f006 "$A/plan.json"
check b5fb4e2133b14db56708939d720a5d81cc109280db4851c6ff567e1f32736b97 "$A/inputs.txt"
check dbd4d332e159688cb734508dcceba94ec4643eb182692d4a1c8bfeaf2828d0e6 "$S/manifest.json"
check e22da81e6e3c4b4e8ce8cd1dd0eeb8748ca678fb49968a3b2f2345f364af4c13 "$S/layer-18.bin"
check 0f88fa22c974a9875f9fe0395fcfbb5588912053f4462ddea30a0c212212d1e2 "$S/layer-22.bin"
M=$D/anchor-fusion-v1/k64-q4mp.gguf; check a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170 "$M"
mkdir -m 700 "$O"
"$P" -I -B - "$D" "$A" "$O" <<'PY'
import pathlib as P,json,hashlib,sys
D,A,O=map(P.Path,sys.argv[1:]);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
p=json.loads((A/"plan.json").read_text());assert len(p["rows"])==16
old=json.loads((D/"plan.json").read_text())
for n,h in old["runtime_hashes"].items():assert sha(D.parent/"r28-flex/build/bin"/n)==h
with (O/"plan.json").open("x") as f:json.dump({"rows":p["rows"],"source_plan_sha256":sha(A/"plan.json"),"source_result_sha256":sha(A/"result.json"),"input_sha256":sha(A/"inputs.txt"),"binary_sha256":sha(D/"ngram-shadow-decode-only"),"sidecar_sha256":p["sidecar_sha256"],"modes":{"4":"decode_only_observe","5":"decode_only_joint"},"limits":"Exact second cohort prompts; reuse modes0/1/2/3. Callback registered but no inspection or mutation during prefill; may still affect scheduling. Only first generated token onward is unpatched until decoded. Not an independent quality panel."},f,sort_keys=True,indent=2)
print("PLAN",sha(O/"plan.json"),flush=True)
PY
export LD_LIBRARY_PATH="$R/r20-r1/conda/lib" CUDA_VISIBLE_DEVICES=0
rc=75
for attempt in 1 2 3 4 5 6; do
 test ! -e "$O/raw"
 if bash "$V/lease-step.sh" "r32-shadow-decode-only-$attempt" gpu 35 --hold-akg-lock -- "$D/ngram-shadow-decode-only" "$M" "$S" "$A/inputs.txt" "$O/raw"; then rc=0; break; else rc=$?; fi
 if [ "$rc" -ne 75 ]; then exit "$rc"; fi
 sleep 30
done
test "$rc" -eq 0
"$P" -I -B - "$R" "$A" "$O" <<'PY'
import pathlib as P,json,hashlib,sys,numpy as np
from tokenizers import Tokenizer
from sacrebleu.metrics import CHRF
R,A,O=map(P.Path,sys.argv[1:]);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
p=json.loads((O/"plan.json").read_text());assert sha(A/"result.json")==p["source_result_sha256"];old=json.loads((A/"result.json").read_text())
for k,h in old["files"].items():assert sha(A/k)==h
q=R/"hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06/tokenizer.json";assert sha(q)=="ad96ef9f641b79bb63807bea87cecf1dd0534325b463dad44cccbb3d0c571db7";tok=Tokenizer.from_file(str(q));metric=CHRF(word_order=2)
rows=[];files={}
for i,(r,pr) in enumerate(zip(old["rows"],p["rows"])):
 assert r["id"]==pr["id"];v=dict(r["modes"])
 for m in (4,5):
  f=O/"raw"/f"{i}-{m}.json";files[str(f.relative_to(O))]=sha(f);x=json.loads(f.read_text());assert x["mode"]==m and x["direction"]==(0 if r["direction"]=="zh-my" else 1)
  ids=x["raw_tokens"];assert 1<=len(ids)<=640 and x["finish"] in ("stop","length") and x["positions"]==2*(len(ids)-1)
  if m==4:assert x["patched"]==0
  text=tok.decode(ids[:-1] if x["finish"]=="stop" else ids,skip_special_tokens=True)
  v[str(m)]=dict(x,text=text,sentence_chrf=metric.sentence_score(text,[r["reference"]]).score)
 rows.append(dict(r,modes=v))
assert len(files)==32 and len(rows)==16
summary={}
for d in ("zh-my","my-zh"):
 a=[r for r in rows if r["direction"]==d];assert len(a)==8;z={}
 for m in (0,1,2,3,4,5):
  v=[r["modes"][str(m)] for r in a];z[str(m)]={"corpus_chrf":metric.corpus_score([x["text"] for x in v],[[r["reference"] for r in a]]).score,"sentence_mean":float(np.mean([x["sentence_chrf"] for x in v])),"length_finish":sum(x["finish"]=="length" for x in v),"route_miss":sum(x["route_miss"] for x in v),"raw_tokens":sum(len(x["raw_tokens"]) for x in v),"decode_ms":sum(x["decode_ms"] for x in v),"prefill_ms":sum(x["prefill_ms"] for x in v),"first_token_matches_off":sum(x["raw_tokens"][0]==r["modes"]["0"]["raw_tokens"][0] for x,r in zip(v,a))}
 rng=np.random.default_rng(127);ix=rng.integers(0,len(a),(10000,len(a)));comp={}
 for m,n in ((4,0),(4,1),(5,4),(5,3),(5,0)):
  v=np.array([r["modes"][str(m)]["sentence_chrf"]-r["modes"][str(n)]["sentence_chrf"] for r in a]);comp[f"{m}-{n}"]={"paired_mean":float(v.mean()),"ci95":np.quantile(v[ix].mean(1),[.025,.975]).tolist()}
 summary[d]={"n":len(a),"modes":z,"comparisons":comp}
with (O/"result.json").open("x") as f:json.dump({"status":"ACTUAL_DECODE_PHASE_ONLY_TRANSLATION_DIAGNOSTIC","plan_sha256":sha(O/"plan.json"),"files":files,"summary":summary,"rows":rows,"limits":p["limits"]},f,sort_keys=True,ensure_ascii=False,indent=2)
print("RESULT",sha(O/"result.json"),json.dumps(summary),flush=True)
PY
