#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning; D=$R/r32-capability-recovery-v2; S=$D/ngram-shadow-sidecar-v1; O=$D/ngram-shadow-l18-terms-v1; V=$R/r30-k64-distill-v2; P=$HOME/miniconda3/envs/mt-pruning/bin/python; F=$R/r31-scale-training-v1/risk-frozen-v1/dataset-frozen
check(){ printf '%s  %s\n' "$1" "$2"|sha256sum -c; }
check 9e6193ab9f78374b64e1eff5980ca6bfd90d1938f4222383ff196ab9844cdacd "$D/ngram-shadow-l18-terms"
check 4093063d59d7c2010dee61e12426fbadbbaea2b338218279ec7b9fb5a2169875 "$D/ngram-shadow-zhmy-native-v1/result.json"
check 4cdbd13d1d107d0dbed800f26ece292e86188b380a7cf2522129891497659900 "$D/ngram-shadow-zhmy-native-v1/plan.json"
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
A=D/"ngram-shadow-zhmy-native-v1";x=json.loads((A/"result.json").read_text());p=json.loads((A/"plan.json").read_text())
assert len(x["rows"])==32 and len(x["files"])==64 and x["plan_sha256"]==sha(A/"plan.json")
for k,h in x["files"].items():assert sha(A/k)==h
for n,h in json.loads((D/"plan.json").read_text())["runtime_hashes"].items():assert sha(R/"r28-flex/build/bin"/n)==h
old={r["id"]:r for r in p["rows"]}
changed=[r for r in x["rows"] if r["modes"]["observe"]["raw_tokens"]!=r["modes"]["selected"]["raw_tokens"]]
unchanged=sorted([r for r in x["rows"] if r not in changed],key=lambda r:hashlib.sha256(("terms-control:"+r["id"]).encode()).hexdigest())
assert len(changed)==13 and len(unchanged)==19
rows=[dict(old[r["id"]],prior_modes=r["modes"],witness=0) for r in changed+unchanged[:3]]
rows[0]["witness"]=1;rows[-1]["witness"]=1
O.mkdir(mode=0o700)
with (O/"inputs.txt").open("x") as f:
 f.write(str(len(rows))+"\n")
 for r in rows:f.write(f'0 {len(r["prompt_ids"])} {r["witness"]}\n'+" ".join(map(str,r["prompt_ids"]))+"\n")
with (O/"plan.json").open("x") as f:json.dump(dict(rows=rows,input_sha256=sha(O/"inputs.txt"),modes={"4":"observe","6":"joint","8":"retained M only, joint gate","9":"deleted D only, joint gate"},limits="Post-hoc diagnostic: all 13 token-changed native sources plus three hash-selected unchanged controls. Same decoder-only observer, original L18 joint gate and sidecar. 32 new single-term requests and four exact historical witnesses. Not a representative or independent quality test."),f,ensure_ascii=False,sort_keys=True,indent=2)
print("PLAN",sha(O/"plan.json"),"INPUT",sha(O/"inputs.txt"),flush=True)
PY
export LD_LIBRARY_PATH="$R/r20-r1/conda/lib" CUDA_VISIBLE_DEVICES=0
for i in $(seq 1 120); do
 if ! systemctl --user is-active --quiet mt-r32-ngram-fact-numeric-holdout-controller-v1; then break; fi
 sleep 10
done
if systemctl --user is-active --quiet mt-r32-ngram-fact-numeric-holdout-controller-v1; then exit 75; fi
rc=75
for attempt in 1 2 3 4 5 6; do
 test ! -e "$O/raw"
 if bash "$V/lease-step.sh" "r32-l18-terms-$attempt" gpu 35 --hold-akg-lock -- "$D/ngram-shadow-l18-terms" "$M" "$S" "$O/inputs.txt" "$O/raw"; then rc=0; break; else rc=$?; fi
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
rows=[];files={};w=[]
for i,r in enumerate(p["rows"]):
 v={"4":r["prior_modes"]["observe"],"6":r["prior_modes"]["selected"]}
 for m in ([4,6,8,9] if r["witness"] else [8,9]):
  f=O/"raw"/f"{i}-{m}.json";files[str(f.relative_to(O))]=sha(f);x=json.loads(f.read_text())
  assert x["mode"]==m and x["direction"]==0 and 1<=len(x["raw_tokens"])<=640 and x["positions"]==2*(len(x["raw_tokens"])-1) and x["finish"] in ("stop","length")
  if m<8:
   w.append(dict(id=r["id"],mode=m,exact=x["raw_tokens"]==v[str(m)]["raw_tokens"] and x["finish"]==v[str(m)]["finish"]));continue
  text=tok.decode(x["raw_tokens"][:-1] if x["finish"]=="stop" else x["raw_tokens"],skip_special_tokens=True)
  v[str(m)]=dict(x,text=text,sentence_chrf=metric.sentence_score(text,[r["reference"]]).score)
 rows.append(dict(id=r["id"],source=r["source"],reference=r["reference"],modes=v))
assert len(files)==36 and len(w)==4 and len(rows)==16
summary={}
for k in ("4","6","8","9"):
 v=[r["modes"][k] for r in rows];summary[k]=dict(corpus=metric.corpus_score([q["text"] for q in v],[[r["reference"] for r in rows]]).score,sentence_mean=float(np.mean([q["sentence_chrf"] for q in v])),length=sum(q["finish"]=="length" for q in v),changed=sum(q["raw_tokens"]!=r["modes"]["4"]["raw_tokens"] for q,r in zip(v,rows)),tokens=sum(len(q["raw_tokens"]) for q in v),decode_ms=sum(q["decode_ms"] for q in v))
comparisons={}
rng=np.random.default_rng(127);ix=rng.integers(0,16,(10000,16))
for u,v in (("8","4"),("9","4"),("6","4"),("6","8"),("6","9")):
 q=np.array([r["modes"][u]["sentence_chrf"]-r["modes"][v]["sentence_chrf"] for r in rows]);comparisons[u+"-"+v]=dict(mean=float(q.mean()),ci95=np.quantile(q[ix].mean(1),[.025,.975]).tolist())
with (O/"result.json").open("x") as f:json.dump(dict(status="ACTUAL_L18_SAME_GATE_M_D_TERM_DIAGNOSTIC",witness_exact=all(q["exact"] for q in w),witness=w,plan_sha256=sha(O/"plan.json"),files=files,summary=summary,comparisons=comparisons,rows=rows,limits=p["limits"]+" If witness mismatch, hold historical endpoints. Post-hoc descriptive intervals only."),f,ensure_ascii=False,sort_keys=True,indent=2)
print("RESULT",sha(O/"result.json"),json.dumps(summary),"COMPARISONS",json.dumps(comparisons),"WITNESS",w,flush=True)
PY
