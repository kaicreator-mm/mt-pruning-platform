#!/usr/bin/env bash
# Run only under existing MT/GPU lease. Research probe, not translation qualification.
set -euo pipefail
R=$HOME/.cache/mt-pruning
D=$R/r32-capability-recovery-v1
B=$R/r28-flex/build/bin
H=$R/r20-r1/conda
T=$R/r30-fast-teacher-v1/k128-q4_k_m.gguf
S=$R/r30-k64-distill-v2/mp/robust64-q4mp.gguf
export LD_LIBRARY_PATH="$H/lib" CUDA_VISIBLE_DEVICES=0
umask 077
check(){ printf '%s  %s\n' "$1" "$2" | sha256sum -c; }
check 5593ea9d8a5f29db3b116b26ea5627d024bef94c2844683e30e1e5c155b1ee3f "$D/probe.cpp"
check 1deb73ef6920b24adc880646417848c30e50ae865ae0bb3a815fa572aec916d4 "$D/probe"
python3 -I -B - "$R" "$D" <<'PY'
import json,hashlib,pathlib,sys
R,D=map(pathlib.Path,sys.argv[1:])
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
l=read(pathlib.Path.home()/".cache/v100-shared-lease/lease.json")
assert l["project"]=="mt-pruning-platform" and l["batch"]==l["unit"]=="r32-native-probe-v1" and l["kind"]=="gpu"
P=R/"r31-k64-output-sensitive-v1/plan.json"
assert sha(P)=="e18c45427890969e591b4575f7405dd1f3c4bf7bdfad21c1713026ca64502dad"
p=read(P)
c=R/"run-d01b-r19/corpus/corpus.jsonl";b=R/"run-d01b-r19/baseline/records.jsonl"
assert sha(c)==p["inputs"]["corpus_sha256"] and sha(b)==p["inputs"]["baseline_records_sha256"]
cr={x["id"]:x for x in map(json.loads,c.open()) if x.get("split")=="calibration"}
br={x["id"]:x for x in map(json.loads,b.read_text().splitlines()[1:]) if x.get("split")=="calibration"}
old=R/"r31-scale-training-v1/risk-frozen-v1/s250-native200-plan.json"
assert sha(old)=="224b81e752a519465e3ab20b0ebe2296b63f7df3fe1ea528e1b6d2c160ada2eb"
runtime=read(old)["runtime_hashes"]
for n,h in runtime.items():
 f=R/"r28-flex/build/bin"/n
 assert f.is_file() and sha(f)==h,("runtime",n)
rows=[]
for q in [p["fit"][0],p["holdout"][-1]]:
 x=cr[q["id"]]; y=br[q["id"]]; ids=x["prompt_ids"]; prefix=q["teacher_prefix_tokens"]
 assert x["direction"]==y["direction"]==q["direction"] and len(ids)==q["prompt_tokens"] and 0<len(ids)<=256
 assert prefix==y["tokens"][:8] and len(prefix)==8 and y["finish"]=="eos"
 assert all(type(t)==int and 0<=t<120832 for t in ids+prefix)
 rows.append(dict(id=q["id"],direction=q["direction"],prompt_ids=ids,prefix=prefix,split="calibration",historical_prefix_source="R19 frozen teacher",next_token_reference="not supplied for final forced step"))
assert {x["direction"] for x in rows}=={"zh-my","my-zh"}
with (D/"inputs.txt").open("x") as f:
 f.write("2\n")
 for x in rows:f.write(f'{len(x["prompt_ids"])} 8\n'+" ".join(map(str,x["prompt_ids"]+x["prefix"]))+"\n")
plan={"status":"BOUNDED_NATIVE_CAPTURE_PROBE","rows":rows,"input_sha256":sha(D/"inputs.txt"),"historical_plan_sha256":sha(P),"corpus_sha256":sha(c),"baseline_sha256":sha(b),"runtime_hashes":runtime,"gpu_layers":24,"context":512,"chunk":32,"models":{"teacher":{"sha256":"5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619","width":128},"student":{"sha256":"de1f3feca6881f5f62c4ede923f8129ca234db7fc2dc1daa5cbe495cf82f599d","width":64,"mask_sha256":"b215a0d2c00c75416999dbaf61d3dfb1af5a85bebd01d534c3ec550e3f2188c3"}},"limitations":"Matched fixed-prefix diagnostic, same partial layer offload count; teacher Q4 vs student MP quantization confounded. Not translation quality or isolated causal proof."}
with (D/"plan.json").open("x") as f:json.dump(plan,f,ensure_ascii=False,sort_keys=True,indent=2)
print("PROBE_PLAN_SHA",sha(D/"plan.json"),flush=True)
PY
check 5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619 "$T"
check de1f3feca6881f5f62c4ede923f8129ca234db7fc2dc1daa5cbe495cf82f599d "$S"
echo TEACHER_BEGIN
"$D/probe" "$T" 128 "$D/inputs.txt" "$D/teacher" >"$D/teacher.log" 2>&1
echo TEACHER_COMPLETE
echo STUDENT_BEGIN
"$D/probe" "$S" 64 "$D/inputs.txt" "$D/student" >"$D/student.log" 2>&1
echo STUDENT_COMPLETE
python3 -I -B - "$D" <<'PY'
import pathlib,json,hashlib,sys
D=pathlib.Path(sys.argv[1]);h=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
files={str(p.relative_to(D)):{"bytes":p.stat().st_size,"sha256":h(p)} for n in ("teacher","student") for p in sorted((D/n).glob("*.bin"))}
assert len(files)==8 and all(v["bytes"]>1000000 for v in files.values())
with (D/"capture-complete.json").open("x") as f:json.dump({"status":"NATIVE_CAPTURE_EXECUTION_COMPLETE_ANALYSIS_PENDING","plan_sha256":h(D/"plan.json"),"files":files},f,indent=2)
print("CAPTURE_COMPLETE",h(D/"capture-complete.json"))
PY
