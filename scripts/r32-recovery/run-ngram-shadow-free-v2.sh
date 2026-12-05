#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning; D=$R/r32-capability-recovery-v2; S=$D/ngram-shadow-sidecar-v1; O=$D/ngram-shadow-free-v2; V=$R/r30-k64-distill-v2; P=$HOME/miniconda3/envs/mt-pruning/bin/python
check(){ printf '%s  %s\n' "$1" "$2"|sha256sum -c; }
check 0d98ae64c4f6ed0c23be16fe384959542a499b8e4fa186c87eb7c07c3d43d343 "$D/ngram-shadow-free"
check 620be69711e2c89f80c06be3e5f3d7e3d9ca10b9aec8c76add03fe768a25dfc2 "$D/ngram-shadow-free-v1/result.json"
check dbd4d332e159688cb734508dcceba94ec4643eb182692d4a1c8bfeaf2828d0e6 "$S/manifest.json"
check e22da81e6e3c4b4e8ce8cd1dd0eeb8748ca678fb49968a3b2f2345f364af4c13 "$S/layer-18.bin"
check 0f88fa22c974a9875f9fe0395fcfbb5588912053f4462ddea30a0c212212d1e2 "$S/layer-22.bin"
check 2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63 "$R/r31-k64-small-v1/flores-zhmy200.json"
M=$D/anchor-fusion-v1/k64-q4mp.gguf; check a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170 "$M"
"$P" -I -B - "$R" "$D" "$O" <<'PY'
import pathlib as P,json,hashlib,sys
R,D,O=map(P.Path,sys.argv[1:]);panel=R/"r31-k64-small-v1/flores-zhmy200.json";p=json.loads(panel.read_text());rows=[];prior={r["id"] for r in json.loads((D/"ngram-shadow-free-v1/result.json").read_text())["rows"]};assert len(prior)==16
for d in ("zh-my","my-zh"):
 a=sorted([r for r in p["rows"] if r["direction"]==d and r["id"] not in prior],key=lambda r:(len(r["prompt_ids"]),hashlib.sha256(("shadow-free-native-v2:"+r["id"]).encode()).hexdigest()));assert len(a)==92
 rows.extend(a[(2*k+1)*len(a)//16] for k in range(8))
assert len({r["id"] for r in rows})==16 and not ({r["id"] for r in rows}&prior)
O.mkdir(mode=0o700)
with (O/"inputs.txt").open("x") as f:
 f.write(str(len(rows))+"\n")
 for r in rows:
  s=len(r["prompt_ids"]);f.write(f'{0 if r["direction"]=="zh-my" else 1} {s}\n'+" ".join(map(str,r["prompt_ids"]))+"\n")
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
old=json.loads((D/"plan.json").read_text())
for n,h in old["runtime_hashes"].items():assert sha(R/"r28-flex/build/bin"/n)==h
with (O/"plan.json").open("x") as f:json.dump({"rows":rows,"modes":{"0":"off","1":"observe","2":"reroute","3":"joint"},"input_sha256":sha(O/"inputs.txt"),"source_panel_sha256":sha(panel),"sidecar_sha256":sha(D/"ngram-shadow-sidecar-v1/manifest.json"),"model_sha256":"a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170","max_requests":64,"limits":"16 additional length-stratified exposed native200 sources disjoint from first pilot, 8/direction; same partial-offload C++ runtime greedy argmax, no reference prefix; paired same-hook controls, not historical server equivalence or independent quality."},f,sort_keys=True,indent=2)
print("PLAN",sha(O/"plan.json"),"INPUT",sha(O/"inputs.txt"),flush=True)
PY
export LD_LIBRARY_PATH="$R/r20-r1/conda/lib" CUDA_VISIBLE_DEVICES=0
bash "$V/lease-step.sh" r32-ngram-shadow-free-v2 gpu 45 --hold-akg-lock -- "$D/ngram-shadow-free" "$M" "$S" "$O/inputs.txt" "$O/raw"
"$P" -I -B - "$R" "$O" <<'PY'
import pathlib as P,json,hashlib,sys,numpy as np
from tokenizers import Tokenizer
from sacrebleu.metrics import CHRF
R,O=map(P.Path,sys.argv[1:]);p=json.loads((O/"plan.json").read_text());files={};rows=[]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
q=R/"hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06/tokenizer.json";assert sha(q)=="ad96ef9f641b79bb63807bea87cecf1dd0534325b463dad44cccbb3d0c571db7";tok=Tokenizer.from_file(str(q));metric=CHRF(word_order=2)
for i,r in enumerate(p["rows"]):
 v={}
 for m in range(4):
  f=O/"raw"/f"{i}-{m}.json";files[str(f.relative_to(O))]=sha(f);x=json.loads(f.read_text());assert x["mode"]==m and x["direction"]==(0 if r["direction"]=="zh-my" else 1) and 1<=len(x["raw_tokens"])<=640
  assert x["finish"] in ("stop","length") and (x["finish"]!="length" or len(x["raw_tokens"])==640)
  ids=x["raw_tokens"][:-1] if x["finish"]=="stop" else x["raw_tokens"];assert all(isinstance(k,int) and 0<=k<120832 for k in x["raw_tokens"])
  text=tok.decode(ids,skip_special_tokens=True);v[str(m)]=dict(x,text=text,sentence_chrf=metric.sentence_score(text,[r["reference"]]).score)
 rows.append({"id":r["id"],"direction":r["direction"],"source":r["source"],"reference":r["reference"],"modes":v})
assert len(files)==64
summary={}
for d in ("zh-my","my-zh"):
 a=[r for r in rows if r["direction"]==d];assert len(a)==8;z={}
 for m in range(4):
  v=[r["modes"][str(m)] for r in a]
  z[str(m)]={"corpus_chrf":metric.corpus_score([r["text"] for r in v],[[r["reference"] for r in a]]).score,"sentence_mean":float(np.mean([r["sentence_chrf"] for r in v])),"length_finish":sum(r["finish"]=="length" for r in v),"raw_tokens":sum(len(r["raw_tokens"]) for r in v),"decode_ms":sum(r["decode_ms"] for r in v),"prefill_ms":sum(r["prefill_ms"] for r in v),"patched":sum(r["patched"] for r in v),"route_miss":sum(r["route_miss"] for r in v)}
 rng=np.random.default_rng(127);ix=rng.integers(0,len(a),(10000,len(a)));comparisons={}
 for m,n in ((1,0),(2,1),(3,1),(3,2),(3,0)):
  v=np.array([r["modes"][str(m)]["sentence_chrf"]-r["modes"][str(n)]["sentence_chrf"] for r in a]);comparisons[f"{m}-{n}"]={"paired_mean":float(v.mean()),"ci95":np.quantile(v[ix].mean(1),[.025,.975]).tolist(),"raw_token_changed":sum(r["modes"][str(m)]["raw_tokens"]!=r["modes"][str(n)]["raw_tokens"] for r in a)}
 summary[d]={"n":len(a),"modes":z,"comparisons":comparisons}
with (O/"result.json").open("x") as f:json.dump({"status":"ACTUAL_PAIRED_FREE_TRANSLATION_SHADOW_SIDECAR_PILOT","plan_sha256":sha(O/"plan.json"),"files":files,"summary":summary,"rows":rows,"limits":p["limits"]+" Exposed small pilot; no quality promotion or production performance claim."},f,ensure_ascii=False,indent=2,sort_keys=True)
print("RESULT",sha(O/"result.json"),json.dumps(summary),flush=True)
PY
echo SHADOW_FREE_COMPLETE
