#!/usr/bin/env bash
# CPU-only builds after the native84 diagnosis (q4-delta.py): re-quantizing the
# 336 LoRA target tensors to Q4_K_M replaces the learned delta with ~1% RMS
# quantization noise (55x the update energy, cos 0.02). Mixed-precision export
# keeps attention/shared-expert tensors in F16 so tuned-vs-base differs by the
# exact merged F16 delta; routed experts stay on the pinned Q4_K_M mixture.
# Also builds a K128 Q4_K_M as a candidate fast teacher (validated separately,
# never replaces the pinned K128 F16 reference).
set -uo pipefail
R=/home/cc/.cache/mt-pruning;D=$R/r30-k64-distill-v2;MP=$D/mp;FT=$R/r30-fast-teacher-v1
Q=$R/r20-r1/build/bin/llama-quantize;RULES=$D/mp-rules.txt
exec >>"$D/build-mp.log" 2>&1
export LD_LIBRARY_PATH=$R/r20-r1/conda/lib
echo "BUILD_START $(date -u +%FT%TZ)"
echo "$Q sha256 $(sha256sum "$Q"|cut -d' ' -f1) rules $(sha256sum "$RULES"|cut -d' ' -f1)"
mkdir -p "$MP" "$FT"
for f in "$MP/robust64-q4mp.gguf" "$MP/teacher-q4mp.gguf" "$MP/reference-q4mp.gguf" "$FT/k128-q4_k_m.gguf";do
  [[ -e $f ]]&&{ echo "ALREADY_PRESENT $f";exit 3;};done
bash "$D/lease-step.sh" r30-build-k64mp-base cpu 20 -- "$Q" --tensor-type-file "$RULES" "$R/r28-candidates/robust64-f16.gguf" "$MP/robust64-q4mp.gguf" Q4_K_M 16||exit $?
bash "$D/lease-step.sh" r30-build-k64mp-teacher cpu 20 -- "$Q" --tensor-type-file "$RULES" "$D/delivery/teacher/k64-distill-f16.gguf" "$MP/teacher-q4mp.gguf" Q4_K_M 16||exit $?
bash "$D/lease-step.sh" r30-build-k64mp-reference cpu 20 -- "$Q" --tensor-type-file "$RULES" "$D/delivery/reference/k64-distill-f16.gguf" "$MP/reference-q4mp.gguf" Q4_K_M 16||exit $?
bash "$D/lease-step.sh" r30-build-k128q4 cpu 30 -- "$Q" "$R/gguf-r20-r1/k128-f16.gguf" "$FT/k128-q4_k_m.gguf" Q4_K_M 16||exit $?
for f in "$MP/robust64-q4mp.gguf" "$MP/teacher-q4mp.gguf" "$MP/reference-q4mp.gguf" "$FT/k128-q4_k_m.gguf";do
  echo "OUTPUT $(stat -c %s "$f") $(sha256sum "$f")";done
echo "BUILDS_COMPLETE $(date -u +%FT%TZ)"
