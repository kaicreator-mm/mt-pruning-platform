#!/usr/bin/env bash
# R28 candidate build: slice k128-f16 -> <mask>.f16 with the pinned slicer, then Q4_K_M.
# Serial; one model on disk at a time; never touches existing artifacts. Usage:
#   r28-build-and-quantize.sh <mask.json> <label> <workdir>
set -euo pipefail
MASK=$1;LABEL=$2;WORK=$3
R=/home/cc/.cache/mt-pruning
SLICER=/home/cc/mt-pruning-r25-pilot/docs/research/r20-p13-direct-gguf-slice.py
PY=/home/cc/miniconda3/envs/mt-pruning/bin/python
export LD_LIBRARY_PATH=$R/r20-r1/conda/lib:$R/r20-r1/build/bin
mkdir -p "$WORK"
test "$(sha256sum "$SLICER" | cut -d' ' -f1)" = "7ad4ad5049c0112f96f8984b57547254c4974dab29e1739fe27d5530b2ec176f"
test ! -e "$WORK/$LABEL-f16.gguf" && test ! -e "$WORK/$LABEL-q4_k_m.gguf"
echo "BUILD_START $LABEL $(date -Is) mask_sha=$(sha256sum "$MASK" | cut -c1-16)"
# Slice (locks + idle GPU + verified byte copy), same recipe as the admitted K64 build.
"$PY" -I -B - "$MASK" "$WORK/$LABEL-f16.gguf" "$SLICER" <<'EOF'
import fcntl,os,pathlib,hashlib,json,importlib.util,sys,time,subprocess
P=pathlib.Path;R=P("/home/cc/.cache/mt-pruning")
mask_path,dest,S=P(sys.argv[1]),P(sys.argv[2]),P(sys.argv[3])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(S)=="7ad4ad5049c0112f96f8984b57547254c4974dab29e1739fe27d5530b2ec176f"
m=json.loads(mask_path.read_bytes());k=len(next(iter(m.values())))
assert set(m)==set(map(str,range(1,48))) and all(len(v)==k and v==sorted(set(v)) for v in m.values())
fds=[]
for n,ino in (("pipeline.lock",8278004),("batch.lock",8276097)):
 fd=os.open(R/"r23-admissions"/n,os.O_RDWR|os.O_NOFOLLOW);fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);s=os.fstat(fd);assert (s.st_dev,s.st_ino)==(64512,ino);fds.append(fd)
assert not subprocess.check_output(["/usr/bin/nvidia-smi","--query-compute-apps=pid","--format=csv,noheader,nounits"],timeout=5).strip()
sp=importlib.util.spec_from_file_location("slice",S);mod=importlib.util.module_from_spec(sp);sp.loader.exec_module(mod)
src=R/"gguf-r20-r1/k128-f16.gguf";h,header,ts,size,kk=mod.plan(src,m);assert kk==k and len(ts)==766
plan=dict(status="R28_PHYSICAL_BUILD_ONLY",label=dest.stem,keep=k,mask_file=str(mask_path),mask_sha256=mod.canon(m),source_sha256="c0f31f9243f2be7c67971b3195606bbb5ed4fa9ceb035add2520480b67f38e5b",planned_bytes=size,source=str(src),destination=str(dest),tensor_count=len(ts))
(dest.parent/(dest.stem+"-build-plan.json")).write_text(json.dumps(plan,sort_keys=True,indent=1)+"\n");print(json.dumps(plan),flush=True)
start=time.monotonic()
try:
 result=mod.write_new(src,dest,m,plan["source_sha256"],plan["mask_sha256"],20*2**30);result.update(path=str(dest),elapsed_seconds=time.monotonic()-start)
 assert result["tensors_verified"]==766 and result["keep"]==k
 (dest.parent/(dest.stem+"-build-receipt.json")).write_text(json.dumps(result,sort_keys=True,indent=1)+"\n")
 print(json.dumps({k2:v for k2,v in result.items() if k2!="tensor_sha256"}),flush=True)
except BaseException as e:
 (dest.parent/(dest.stem+"-build-failure.json")).write_text(json.dumps(dict(error=str(e),type=type(e).__name__))+"\n");raise
EOF
echo "QUANT_START $LABEL $(date -Is)"
$R/r20-r1/build/bin/llama-quantize "$WORK/$LABEL-f16.gguf" "$WORK/$LABEL-q4_k_m.gguf" Q4_K_M 16 > "$WORK/$LABEL-quantize.log" 2>&1
echo "QUANT_DONE $LABEL $(date -Is) sha=$(sha256sum "$WORK/$LABEL-q4_k_m.gguf" | cut -c1-16) bytes=$(stat -c %s "$WORK/$LABEL-q4_k_m.gguf")"
echo "BUILD_COMPLETE $LABEL"
