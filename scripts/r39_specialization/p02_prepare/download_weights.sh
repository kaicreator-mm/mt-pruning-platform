#!/usr/bin/env bash
# R39-R1 P02: fetch the HF weights and tokenizer files of the two dense models at pinned revisions.
#
# Official repositories tencent/Hy-MT3-1.8B and tencent/Hy-MT3-7B, each file at the pinned revision,
# each checked afterwards against the content hash Hugging Face lists for it (verify_hf.py). The
# 1.8B model comes first: the plan trains it before the 7B.
#
# Network and disk only: no GPU, no lease. Run it under a transient user unit whose name avoids
# ^r[0-9]+- (the shared lease reads such a name as a running wave).
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
BASE=/home/cc/.cache/mt-pruning/r39-r1-hf
OPS=/home/cc/mt-ops/r39-r1
LIMIT=${LIMIT_RATE:-8M}

log() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*"; }

fetch() {   # REPO REVISION PATH DEST_DIR
  local repo=$1 rev=$2 path=$3 dest=$4 url name part rc attempt=0
  url="https://huggingface.co/$repo/resolve/$rev/$path"
  name=$(basename "$path")
  if [ -e "$dest/$name" ]; then log "already present: $path"; return 0; fi
  part="$dest/.$name.part"
  # One connection per call. A retry inside one curl process starts the file over, and the hub reset
  # the connection every ten to twenty minutes: nine resets put every 7B shard back to zero. A new
  # call continues from what is on disk.
  until curl -sS -L --fail -C - --limit-rate "$LIMIT" -o "$part" "$url"; do
    rc=$?
    attempt=$((attempt + 1))
    if [ "$attempt" -ge 400 ]; then log "curl failed rc=$rc on attempt $attempt: $path"; return 1; fi
    log "curl rc=$rc on $path (attempt $attempt); resuming from $(stat -c %s "$part" 2>/dev/null || echo 0) bytes"
    sleep 15
  done
  mv "$part" "$dest/$name"
  log "fetched $path ($(stat -c %s "$dest/$name") bytes) after $attempt resumed connections"
}

mkdir -p "$BASE/hy-mt3-1.8b" "$BASE/hy-mt3-7b" "$OPS"

REV18=3e6f986e50bc409f31168973183bf653b236174d
REV7=769b1a2c00af445807aa1b623a43f21549b9feae
SMALL="chat_template.jinja config.json generation_config.json special_tokens_map.json tokenizer.json tokenizer_config.json"

log "start; limit $LIMIT per stream; base $BASE"
for f in $SMALL; do
  fetch tencent/Hy-MT3-1.8B "$REV18" "$f" "$BASE/hy-mt3-1.8b" || exit 4
  fetch tencent/Hy-MT3-7B "$REV7" "$f" "$BASE/hy-mt3-7b" || exit 4
done
fetch tencent/Hy-MT3-1.8B "$REV18" model.safetensors "$BASE/hy-mt3-1.8b" || exit 4
log "the 1.8B weights are complete"
fetch tencent/Hy-MT3-7B "$REV7" model.safetensors.index.json "$BASE/hy-mt3-7b" || exit 4

# The four 7B shards through the hub client (download_hub.py, in the venv of this batch): curl
# against the Xet bridge returned exit 0 on truncated bodies, so a shard could end as a short file
# named complete, and its connections ran at kilobytes a second.
PYHUB=/home/cc/venvs/mt-r39-dense-r1/bin/python
"$PYHUB" -I -B "$HERE/download_hub.py"
rc=$?
[ "$rc" -eq 0 ] || { log "the hub download stopped rc=$rc before any verification"; exit 4; }

missing=0
for n in 00001 00002 00003 00004; do [ -e "$BASE/hy-mt3-7b/model-$n-of-00004.safetensors" ] || missing=1; done
[ "$missing" -eq 0 ] || { log "a 7B shard is missing; the download stops before any verification"; exit 4; }

log "downloads complete; verifying content hashes against the pinned revisions"
/usr/bin/python3 -I -B "$HERE/verify_hf.py" --base "$BASE" --out "$OPS/hf-pins.json" --manifest "$BASE/manifest.json"
rc=$?
log "verify rc=$rc"
exit "$rc"
