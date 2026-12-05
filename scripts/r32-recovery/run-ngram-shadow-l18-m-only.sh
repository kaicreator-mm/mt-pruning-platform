#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning; D=$R/r32-capability-recovery-v2; S=$D/ngram-shadow-sidecar-v1; O=$D/ngram-shadow-l18-m-only-v1; V=$R/r30-k64-distill-v2; P=$HOME/miniconda3/envs/mt-pruning/bin/python; F=$R/r31-scale-training-v1/risk-frozen-v1/dataset-frozen
check(){ printf '%s  %s\n' "$1" "$2"|sha256sum -c; }
check 2c8eaa6991c7c0fdc774f84835ab0a3d85632a00a21c3f22a52d9c3f5e7f661b "$D/ngram-shadow-l18-m-only"
check 64c9f1eafb9fe8807a63a1cc26b0e71ce76849e5c8736eb24e28315159665934 "$D/ngram-shadow-l18-terms-v1/result.json"
check 0410b7bf3b1a019c4b2fd3b387dceb0d8d172f0db01bda483c3c35b5a9e957ed "$D/ngram-shadow-l18-terms-v1/plan.json"
check 4093063d59d7c2010dee61e12426fbadbbaea2b338218279ec7b9fb5a2169875 "$D/ngram-shadow-zhmy-native-v1/result.json"
check 6ec845a23787d5c08cc4997f6eee71d82b2e30bb47158e3017079b68b9c4cc01 "$D/ngram-shadow-direction-decode-v1/result.json"
check 620be69711e2c89f80c06be3e5f3d7e3d9ca10b9aec8c76add03fe768a25dfc2 "$D/ngram-shadow-free-v1/result.json"
check f0d97b36daa6a1a060e7b5c50b147e9e1922c524613885226164723a8e0cb05d "$D/ngram-shadow-free-v2/result.json"
check ae34947ee8c677dffc864c017225ab81047c7d69502e30855b63265d9a44fe09 "$D/ngram-student-rollout-v1/result.json"
check f6e71f9a6a82244389dae870df279f4b3e22b011f4b150bceaf40a018b6bcf87 "$D/ngram-fusion-structure-v1/plan.json"
check dbd4d332e159688cb734508dcceba94ec4643eb182692d4a1c8bfeaf2828d0e6 "$S/manifest.json"
check e22da81e6e3c4b4e8ce8cd1dd0eeb8748ca678fb49968a3b2f2345f364af4c13 "$S/layer-18.bin"
check 0f88fa22c974a9875f9fe0395fcfbb5588912053f4462ddea30a0c212212d1e2 "$S/layer-22.bin"
check b5930713047cc7799d2e914d5d1939dac2e72898b5430f1d445f17639d639a6d "$F/dataset-manifest.json"
check 81f4a7503bad0b80395b5ee9c108a11c95d5232bf6cebd5ad998de641d608018 "$F/train-lineage.jsonl"
check d06c120da16c862c18c0a702c9e29cc390f5aee918f109af01d2fd323f5731f0 "$F/dev-lineage.jsonl"
check 2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63 "$R/r31-k64-small-v1/flores-zhmy200.json"
M=$D/anchor-fusion-v1/k64-q4mp.gguf; check a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170 "$M"
"$P" -I -B - "$R" "$D" "$O" <<'PY'
import pathlib as P,json,hashlib,sys
R,D,O=map(P.Path,sys.argv[1:]);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
excluded=set()
for folder in ("ngram-shadow-free-v1","ngram-shadow-free-v2","ngram-shadow-zhmy-native-v1"):
 p=D/folder/"result.json";x=json.loads(p.read_text())
 for k,h in x["files"].items():assert sha(p.parent/k)==h
 excluded.update(r["id"] for r in x["rows"] if r["direction"]=="zh-my")
assert len(excluded)==48
for n,h in json.loads((D/"plan.json").read_text())["runtime_hashes"].items():assert sha(R/"r28-flex/build/bin"/n)==h
native=json.loads((R/"r31-k64-small-v1/flores-zhmy200.json").read_text())["rows"]
a=sorted([r for r in native if r["direction"]=="zh-my" and r["id"] not in excluded],key=lambda r:(len(r["prompt_ids"]),hashlib.sha256(("M-only-confirm:"+r["id"]).encode()).hexdigest()))
assert len(a)==52
rows=[dict(a[(2*k+1)*len(a)//32],witness=0) for k in range(16)]
assert len({r["id"] for r in rows})==16
Q=D/"ngram-shadow-l18-terms-v1";x=json.loads((Q/"result.json").read_text());p=json.loads((Q/"plan.json").read_text())
assert x["witness_exact"] and len(x["files"])==36 and x["plan_sha256"]==sha(Q/"plan.json")
for k,h in x["files"].items():assert sha(Q/k)==h
old={r["id"]:r for r in x["rows"]}
for r in p["rows"]:
 if r["witness"]:rows.append(dict(r,witness=1,expected={k:old[r["id"]]["modes"][k] for k in ("4","8")}))
assert len(rows)==18 and sum(r["witness"] for r in rows)==2
O.mkdir(mode=0o700)
with (O/"inputs.txt").open("x") as f:
 f.write(str(len(rows))+"\n")
 for r in rows:f.write(f'0 {len(r["prompt_ids"])} {r["witness"]}\n'+" ".join(map(str,r["prompt_ids"]))+"\n")
with (O/"plan.json").open("x") as f:json.dump(dict(rows=rows,input_sha256=sha(O/"inputs.txt"),limits="16 new native zh-my sources length-stratified from 52 remaining, fixed M-only L18 with original joint gate and same decode observer. 32 new paired requests plus four historical M/observe witnesses. Native panel is exposed, not formal independent qualification."),f,sort_keys=True,ensure_ascii=False,indent=2)
print("PLAN",sha(O/"plan.json"),"INPUT",sha(O/"inputs.txt"),flush=True)
PY
export LD_LIBRARY_PATH="$R/r20-r1/conda/lib" CUDA_VISIBLE_DEVICES=0
rc=75
for attempt in 1 2 3 4 5 6; do
 test ! -e "$O/raw"
 if bash "$V/lease-step.sh" "r32-l18-m-only-$attempt" gpu 35 --hold-akg-lock -- "$D/ngram-shadow-l18-m-only" "$M" "$S" "$O/inputs.txt" "$O/raw"; then rc=0; break; else rc=$?; fi
 if [ "$rc" -ne 75 ]; then exit "$rc"; fi
 sleep 30
done
test "$rc" -eq 0
"$P" -I -B - "$R" "$O" <<'PY'
import pathlib as P,json,hashlib,sys,numpy as np
from tokenizers import Tokenizer
from sacrebleu.metrics import CHRF
R,O=map(P.Path,sys.argv[1:]);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
p=json.loads((O/"plan.json").read_text());q=R/"hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06/tokenizer.json";assert sha(q)=="ad96ef9f641b79bb63807bea87cecf1dd0534325b463dad44cccbb3d0c571db7";tok=Tokenizer.from_file(str(q));metric=CHRF(word_order=2)
rows=[];w=[];files={}
for i,r in enumerate(p["rows"]):
 v={}
 for m in (4,8):
  f=O/"raw"/f"{i}-{m}.json";files[str(f.relative_to(O))]=sha(f);x=json.loads(f.read_text());assert x["mode"]==m and x["direction"]==0 and 1<=len(x["raw_tokens"])<=640 and x["positions"]==2*(len(x["raw_tokens"])-1) and x["finish"] in ("stop","length")
  if r["witness"]:
   q=r["expected"][str(m)];w.append(dict(id=r["id"],mode=m,exact=x["raw_tokens"]==q["raw_tokens"] and x["finish"]==q["finish"]));continue
  text=tok.decode(x["raw_tokens"][:-1] if x["finish"]=="stop" else x["raw_tokens"],skip_special_tokens=True);v[str(m)]=dict(x,text=text,sentence_chrf=metric.sentence_score(text,[r["reference"]]).score)
 if not r["witness"]:rows.append(dict(id=r["id"],source=r["source"],reference=r["reference"],direction="zh-my",modes=v))
assert len(files)==36 and len(rows)==16 and len(w)==4
z={}
for m in ("4","8"):
 v=[r["modes"][m] for r in rows];z[m]=dict(corpus=metric.corpus_score([q["text"] for q in v],[[r["reference"] for r in rows]]).score,length=sum(q["finish"]=="length" for q in v),changed=sum(q["raw_tokens"]!=r["modes"]["4"]["raw_tokens"] for r,q in zip(rows,v)),route_miss=sum(q["route_miss"] for q in v))
q=np.array([r["modes"]["8"]["sentence_chrf"]-r["modes"]["4"]["sentence_chrf"] for r in rows]);ix=np.random.default_rng(127).integers(0,16,(10000,16))
with (O/"result.json").open("x") as f:json.dump(dict(status="ACTUAL_L18_M_ONLY_REPLICATION",witness_exact=all(r["exact"] for r in w),witness=w,plan_sha256=sha(O/"plan.json"),files=files,summary=z,paired_mean=float(q.mean()),ci95=np.quantile(q[ix].mean(1),[.025,.975]).tolist(),rows=rows,limits=p["limits"]+" Witness mismatch holds candidate comparison."),f,ensure_ascii=False,sort_keys=True,indent=2)
print("RESULT",sha(O/"result.json"),json.dumps(z),"WITNESS",w,flush=True)
PY
