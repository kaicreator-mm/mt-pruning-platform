#!/usr/bin/env bash
# Export one v3 checkpoint as a mixed-precision GGUF (CPU only, two lease steps):
#   F16 merge into the exact robust64 F16 (merge-v3.py) -> Q4_K_M with the 336
#   LoRA targets kept F16 (mp-rules.txt) -> byte-level provenance vs MP control.
# Usage: export-mp.sh <arm> <checkpoint.pt> <checkpoint_sha256> [variant=k64|k64r|k96] [control_q4mp]
set -uo pipefail
arm=$1;ck=$2;cksha=$3;VARIANT=${4:-k64}
R=/home/cc/.cache/mt-pruning;D=$R/r30-k64-distill-v2;MP=$D/mp;V3=$R/r30-distill-v3;OUT=$V3/delivery/$arm
CONTROL=${5:-$MP/robust64-q4mp.gguf}   # mixed-precision control of the same mask
[[ $VARIANT == k64r ]]&&export ROUTER_TARGETS=1
TPY=$R/r29-k64-qlora-feas-v1/venv/bin/python;Q=$R/r20-r1/build/bin/llama-quantize;RULES=$D/mp-rules.txt
export LD_LIBRARY_PATH=$R/r20-r1/conda/lib XDG_RUNTIME_DIR=/run/user/1000
echo "EXPORT_BEGIN $arm $(date -u +%FT%TZ) ckpt_sha=$cksha variant=$VARIANT"
[[ -e $OUT/q4mp-receipt.json ]]&&{ echo "ALREADY_PRESENT $OUT";exit 3;}
mkdir -p "$V3/delivery"
bash "$D/lease-step.sh" "r30-merge-$arm" cpu 25 -- "$TPY" -I -B "$D/merge-v3.py" --arm "$arm" --checkpoint "$ck" --checkpoint-sha "$cksha" --variant "$VARIANT"||exit $?
[[ -e $OUT/k64-f16.gguf ]]||exit 4
bash "$D/lease-step.sh" "r30-quant-$arm" cpu 25 -- "$Q" --tensor-type-file "$RULES" "$OUT/k64-f16.gguf" "$OUT/k64-q4mp.gguf" Q4_K_M 16||exit $?
"$TPY" -I -B "$D/verify-mp.py" "$CONTROL" "$OUT/k64-q4mp.gguf" "$OUT/k64-f16.gguf" "$OUT/verify-mp.json"||exit $?
python3 -I -c "
import json,hashlib,pathlib,sys
o=pathlib.Path('$OUT');v=json.loads((o/'verify-mp.json').read_text());m=json.loads((o/'merge-receipt.json').read_text())
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
r=dict(status='COMPLETE_MIXED_PRECISION_EXPORT_RESEARCH',arm='$arm',variant='$VARIANT',checkpoint_sha256='$cksha',checkpoint_step=m['checkpoint_step'],lora_rel_rms=m.get('lora_rel_rms_attn_shared'),lora_rel_rms_router=m.get('lora_rel_rms_router'),f16_sha256=m['output_sha256'],f16_bytes=(o/'k64-f16.gguf').stat().st_size,q4mp_sha256=sha(o/'k64-q4mp.gguf'),q4mp_bytes=(o/'k64-q4mp.gguf').stat().st_size,merge_receipt_sha256=sha(o/'merge-receipt.json'),verify=v['status'],same_untouched=v['same_untouched'],target_changed_frac=v['target_changed_frac'],rules_sha256=sha('$RULES'),quantizer_sha256=sha('$Q'),limitations='Provenance only; translation quality measured separately.')
(o/'q4mp-receipt.json').write_text(json.dumps(r,indent=2)+'\n');print('EXPORT_COMPLETE',json.dumps(r))
"
# the 31 GB F16 intermediate is reproducible from the checkpoint; remove it to save disk
[[ -e $OUT/q4mp-receipt.json ]]&&rm -f "$OUT/k64-f16.gguf"
echo "EXPORT_END $arm $(date -u +%FT%TZ)"
