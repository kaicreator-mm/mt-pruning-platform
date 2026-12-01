#!/usr/bin/env bash
# Launch a Hy-MT3 pruned model on the V100 from the unified config. Reads deploy-v100.json and
# MODEL_MANIFEST.json next to this script; never mutates models. Usage:
#   deploy-v100.sh <profile> [port] [--ctx N] [extra llama-server args...]
#   deploy-v100.sh list
# Env: SAMPLING_JSON='{"temp":0.7,"top_k":40}' overrides the greedy default; SKIP_SHA=1 skips the
# full-file SHA256 check. Runs in the foreground; wrap with nohup/setsid or systemd for a service.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CFG="$HERE/deploy-v100.json"; MAN="$HERE/MODEL_MANIFEST.json"
PY=${PYTHON:-/home/cc/miniconda3/envs/mt-pruning/bin/python}
[ -f "$CFG" ] || { echo "missing $CFG"; exit 1; }
if [ "${1:-}" = "list" ]; then
  "$PY" -I -c 'import json,sys;c=json.load(open(sys.argv[1]));[print("%-22s %-18s %s"%(k,v["model"],v.get("role",""))) for k,v in c["profiles"].items()]' "$CFG"; exit 0
fi
PROFILE=${1:?profile}; PORT=${2:-8080}; shift $(( $# > 1 ? 2 : 1 ))
CTX=""; if [ "${1:-}" = "--ctx" ]; then CTX=$2; shift 2; fi
# Resolve profile -> model path/sha, ctx, n_cpu_moe, binary, activation env (KEY=VALUE lines)
RES=$("$PY" -I -c '
import json,sys
c=json.load(open(sys.argv[1]));m=json.load(open(sys.argv[2]));p=c["profiles"][sys.argv[3]]
mod=next(x for x in m["models"] if x["name"]==p["model"])
act=p.get("activation",{"mode":"fixed","k":8});default=act.get("mode","fixed")=="fixed" and act.get("k",8)==8
em=c["activation_env"];env=[]
if not default:
    if act["mode"]=="fixed": env=[(k,v.format(k=act["k"])) for k,v in em["fixed"].items()]
    else:
        d=em["adaptive_defaults"];a={**d,**{k:v for k,v in act.items() if k!="mode"}}
        env=[(k,str(v).format(**a)) for k,v in em["adaptive"].items()]
print(mod["path"]);print(mod["sha256"]);print(p.get("ctx",2048));print(p.get("n_cpu_moe",0))
print(c["runtime"]["pinned_bin"] if default else c["runtime"]["flex_bin"]);print(c["runtime"]["conda_lib"])
print("\n".join("%s=%s"%x for x in env))' "$CFG" "$MAN" "$PROFILE")
mapfile -t R <<<"$RES"
MODEL=${R[0]}; SHA=${R[1]}; CTX=${CTX:-${R[2]}}; NCMOE=${R[3]}; BIN=${R[4]}; CONDA_LIB=${R[5]}
ENVARGS=(); for i in $(seq 6 $(( ${#R[@]} - 1 )) ); do [ -n "${R[$i]:-}" ] && ENVARGS+=("${R[$i]}"); done
[ -f "$MODEL" ] || { echo "missing model $MODEL"; exit 1; }
if [ "${SKIP_SHA:-0}" != "1" ]; then
  echo "verifying sha256 of $(basename "$MODEL") ..." >&2
  ACTUAL=$(sha256sum "$MODEL" | cut -d" " -f1); [ "$ACTUAL" = "$SHA" ] || { echo "SHA256 mismatch: $ACTUAL != $SHA"; exit 1; }
fi
SAMP=(); while IFS= read -r line; do SAMP+=("$line"); done < <("$PY" -I -c 'import json,sys;d=json.loads(sys.argv[1]);[x for k,v in d.items() for x in (print("--"+k),print(str(v)))]' "${SAMPLING_JSON:-{\"temp\":0.0,\"top_k\":1,\"top_p\":1.0,\"seed\":0}}")
CMD=("$BIN" --model "$MODEL" --n-gpu-layers 99 --n-cpu-moe "$NCMOE" --ctx-size "$CTX" --batch-size 512 --threads 16 --parallel 1
     --cache-type-k f16 --cache-type-v f16 --host "${HOST:-127.0.0.1}" --port "$PORT" "${SAMP[@]}" "$@")
echo "profile=$PROFILE model=$(basename "$MODEL") ctx=$CTX n_cpu_moe=$NCMOE bin=$BIN env=${ENVARGS[*]:-none}" >&2
export LD_LIBRARY_PATH="$(dirname "$BIN"):$CONDA_LIB:${LD_LIBRARY_PATH:-}"
exec env ${ENVARGS[@]+"${ENVARGS[@]}"} "${CMD[@]}"
