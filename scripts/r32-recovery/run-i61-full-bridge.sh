cd "$D"; CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 "$P" -B -m unittest -v test_i61_gguf_model
test "$(sha256sum "$D/capture-wave"|cut -d' ' -f1)" = 2c88ad3761e55cd9e7c6708f38e3b1762ee54d7597a0b39cc89f80a0f235fc4b
test "$(sha256sum "$V/lease-step.sh"|cut -d' ' -f1)" = 7a040e9b6d79f553d556e76bdad9ad78843acef1eec824d8e8ac997e57b2000a
"$E" -I -B - "$D" "$B" <<'PY'
import json,sys,pathlib,hashlib
d,b=map(pathlib.Path,sys.argv[1:])
for n,h in json.loads((d/"plan.json").read_text())["runtime_hashes"].items():assert hashlib.sha256((b/n).read_bytes()).hexdigest()==h,n
PY
bash "$V/lease-step.sh" r32-i61-prepare cpu 10 -- /usr/bin/env CUDA_VISIBLE_DEVICES="" "$E" -B "$D/i61_full_bridge.py" prepare
test "$(sha256sum "$D/i56-primary-transfer-v1/primary_fusion.gguf"|cut -d' ' -f1)" = 14cc4dd490da88962e37d6dedce98a51ccc2d66fce17d5ad250e0a7fa5bf520e
bash "$V/lease-step.sh" r32-i61-native-reference-v1 gpu 15 --hold-akg-lock -- /usr/bin/env LD_LIBRARY_PATH="$B:$R/r20-r1/conda/lib" CUDA_VISIBLE_DEVICES=0 "$D/capture-wave" "$D/i56-primary-transfer-v1/primary_fusion.gguf" 64 "$O/inputs.txt" "$O/native" off > "$O/native.log" 2>&1
bash "$V/lease-step.sh" r32-i61-gguf-forward-v1 gpu 20 --hold-akg-lock -- /usr/bin/env OMP_NUM_THREADS=2 "$P" -B "$D/i61_full_bridge.py" run
sha256sum "$O/result.json"
