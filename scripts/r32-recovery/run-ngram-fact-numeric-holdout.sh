#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning; D=$R/r32-capability-recovery-v2; S=$D/ngram-shadow-sidecar-v1; O=$D/ngram-fact-numeric-holdout-v1; V=$R/r30-k64-distill-v2; P=$HOME/miniconda3/envs/mt-pruning/bin/python; F=$R/r31-scale-training-v1/risk-frozen-v1/dataset-frozen
check(){ printf '%s  %s\n' "$1" "$2"|sha256sum -c; }
check 9d13fa856335d626b26080dae131828a5b2d277b4c21add0f15017ba7b03b612 "$D/ngram-fact-observe"
check 6ec845a23787d5c08cc4997f6eee71d82b2e30bb47158e3017079b68b9c4cc01 "$D/ngram-shadow-direction-decode-v1/result.json"
check 80a1804ccaa18959044a94a98914b89923663c45b04a98c661dba35359f61df7 "$D/ngram-shadow-direction-decode-v1/plan.json"
check 770cf3516e5126e98b17f0d1fdffb5bf58db3de44af60a0f3e7f7aa336b5119d "$D/ngram-shadow-layer-decode-v1/result.json"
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
"$P" -I -B - "$R" "$D" "$F" "$O" <<'PY'
import pathlib as P,json,hashlib,sys,regex,unicodedata as U
R,D,F,O=map(P.Path,sys.argv[1:]);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
old=json.loads((D/"plan.json").read_text())
for n,h in old["runtime_hashes"].items():assert sha(R/"r28-flex/build/bin"/n)==h
prior=json.loads((D/"ngram-fusion-structure-v1/plan.json").read_text())["rows"]+json.loads((D/"ngram-student-rollout-v1/result.json").read_text())["rows"]+json.loads((D/"ngram-shadow-direction-decode-v1/plan.json").read_text())["rows"]
groups={r["group"] for r in prior};assert len(groups)==216
tr=[json.loads(s) for s in (F/"train-lineage.jsonl").read_text().splitlines()];dv=[json.loads(s) for s in (F/"dev-lineage.jsonl").read_text().splitlines()]
norm=lambda s:regex.sub(r"[\p{Z}\p{P}\p{C}]","",U.normalize("NFKC",s)).casefold()
native=json.loads((R/"r31-k64-small-v1/flores-zhmy200.json").read_text())["rows"];excluded={norm(r["source"]) for r in tr+native}
a=[r for r in dv if r["article"] not in groups and norm(r["source"]) not in excluded and 1<=r["response_start"]<=512 and regex.search(r"\p{Nd}",r["source"])]
rows=[]
for d,n in (("zh-my",6),("my-zh",15)):
 z=sorted([r for r in a if r["direction"]==d],key=lambda r:(r["response_start"],r["id"]));assert len(z)==n
 for r in z:
  assert hashlib.sha256(r["source"].encode()).hexdigest()==r["source_sha256"]
  rows.append(dict(id=r["id"],group=r["article"],source_sha256=r["source_sha256"],source=r["source"],reference=r["target"],direction=d,prompt_ids=r["input_ids"][:r["response_start"]],mode=4,witness=0))
assert len(rows)==21 and len({r["group"] for r in rows})==21
O.mkdir(mode=0o700)
with (O/"inputs.txt").open("x") as f:
 f.write(str(len(rows))+"\n")
 for r in rows:f.write(f'{0 if r["direction"]=="zh-my" else 1} {len(r["prompt_ids"])} 0\n'+" ".join(map(str,r["prompt_ids"]))+"\n")
with (O/"plan.json").open("x") as f:json.dump({"rows":rows,"input_sha256":sha(O/"inputs.txt"),"selected_layers":{},"limits":"All 21 eligible unused explicit-digit development sources, 6/15 by direction; source-only selection, excludes prior 216 groups and train/native200 normalized sources. Observe-only, no internal correction. Frozen external rules evaluated separately; numeric enrichment not representative or independent formal qualification."},f,ensure_ascii=False,sort_keys=True,indent=2)
print("PLAN",sha(O/"plan.json"),"INPUT",sha(O/"inputs.txt"),flush=True)
PY
export LD_LIBRARY_PATH="$R/r20-r1/conda/lib" CUDA_VISIBLE_DEVICES=0
# Do not contend with the already executing native paired experiment.
for i in $(seq 1 120); do
 if ! systemctl --user is-active --quiet mt-r32-ngram-shadow-zhmy-native-controller-v1; then break; fi
 sleep 10
done
if systemctl --user is-active --quiet mt-r32-ngram-shadow-zhmy-native-controller-v1; then exit 75; fi
rc=75
for attempt in 1 2 3 4 5 6; do
 test ! -e "$O/raw"
 if bash "$V/lease-step.sh" "r32-fact-numeric-$attempt" gpu 40 --hold-akg-lock -- "$D/ngram-fact-observe" "$M" "$S" "$O/inputs.txt" "$O/raw"; then rc=0; break; else rc=$?; fi
 if [ "$rc" -ne 75 ]; then exit "$rc"; fi
 sleep 30
done
test "$rc" -eq 0
"$P" -I -B - "$R" "$O" <<'PY'
import pathlib as P,json,hashlib,sys,numpy as np
from tokenizers import Tokenizer
from sacrebleu.metrics import CHRF
R,O=map(P.Path,sys.argv[1:]);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();p=json.loads((O/"plan.json").read_text())
q=R/"hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06/tokenizer.json";assert sha(q)=="ad96ef9f641b79bb63807bea87cecf1dd0534325b463dad44cccbb3d0c571db7";tok=Tokenizer.from_file(str(q));metric=CHRF(word_order=2)
rows=[];files={}
for i,r in enumerate(p["rows"]):
 v={}
 for m in (4,):
  f=O/"raw"/f"{i}-{m}.json";files[str(f.relative_to(O))]=sha(f);x=json.loads(f.read_text());assert x["mode"]==m and x["direction"]==(0 if r["direction"]=="zh-my" else 1) and x["positions"]==2*(len(x["raw_tokens"])-1)
  assert 1<=len(x["raw_tokens"])<=640 and x["finish"] in ("stop","length")
  if m==4:assert x["patched"]==0
  text=tok.decode(x["raw_tokens"][:-1] if x["finish"]=="stop" else x["raw_tokens"],skip_special_tokens=True);v["observe" if m==4 else "selected"]=dict(x,text=text,sentence_chrf=metric.sentence_score(text,[r["reference"]]).score)
 rows.append(dict(id=r["id"],group=r["group"],direction=r["direction"],source=r["source"],reference=r["reference"],modes=v))
assert len(files)==21 and len(rows)==21
summary={}
for d in ("zh-my","my-zh"):
 a=[r for r in rows if r["direction"]==d];assert len(a)==(6 if d=="zh-my" else 15);z={}
 for k in ("observe",):
  v=[r["modes"][k] for r in a];z[k]={"corpus_chrf":metric.corpus_score([r["text"] for r in v],[[r["reference"] for r in a]]).score,"sentence_mean":float(np.mean([r["sentence_chrf"] for r in v])),"length":sum(r["finish"]=="length" for r in v),"changed":sum(r["raw_tokens"]!=q["modes"]["observe"]["raw_tokens"] for r,q in zip(v,a)),"route_miss":sum(r["route_miss"] for r in v)}
 summary[d]={"modes":z}
with (O/"result.json").open("x") as f:json.dump({"status":"ACTUAL_NEW_NUMERIC_HOLDOUT_BASELINE","plan_sha256":sha(O/"plan.json"),"files":files,"summary":summary,"rows":rows,"limits":p["limits"]},f,ensure_ascii=False,sort_keys=True,indent=2)
print("RESULT",sha(O/"result.json"),json.dumps(summary),flush=True)
PY

# Consume only the actual terminal result with its verified plan lineage.
h=$(sha256sum "$O/result.json" | cut -d' ' -f1)
p=$(sha256sum "$O/plan.json" | cut -d' ' -f1)
OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES="" "$P" -I -B "$D/ngram-fact-consume-cohort.py" numeric "$p" "$h"
