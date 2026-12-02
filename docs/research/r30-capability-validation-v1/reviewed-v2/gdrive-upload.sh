#!/usr/bin/env bash
# Sequential Google Drive uploader for the R30 delivery (slow uplink ~0.45 MB/s):
# reads "local_path<TAB>remote_subdir" lines from the list file, skips files with an
# UPLOADED receipt, uploads with rclone, then verifies Drive's server-side MD5 against
# the local MD5 and appends a receipt line. Idempotent: rerun after interruption.
# Usage: gdrive-upload.sh [list.tsv]   (default r30-distill-v3/gdrive-upload-list.tsv)
set -uo pipefail
R=/home/cc/.cache/mt-pruning;V3=$R/r30-distill-v3
LIST=${1:-$V3/gdrive-upload-list.tsv};DEST=bba_gdrive:MT-Pruning/R30-delivery-v1
REC=$V3/gdrive-upload-receipts.ndjson
exec >>"$V3/gdrive-upload.log" 2>&1
echo "UPLOADER_START $(date -u +%FT%TZ) pid=$$ list=$LIST"
while IFS=$'\t' read -r f d;do
  [[ -z $f || $f == \#* ]]&&continue
  [[ -f $f ]]||{ echo "MISSING $f";continue; }
  n=$(basename "$f")
  grep -q "\"file\": \"$d/$n\", .*\"status\": \"UPLOADED\"" "$REC" 2>/dev/null &&{ echo "SKIP_DONE $d/$n";continue; }
  bytes=$(stat -c %s "$f");sha=$(sha256sum "$f"|cut -d' ' -f1);md5=$(md5sum "$f"|cut -d' ' -f1)
  echo "UPLOAD_BEGIN $(date -u +%FT%TZ) $d/$n $bytes bytes"
  s=$(date +%s);ok=0
  for attempt in 1 2 3 4 5 6;do
    rclone copy "$f" "$DEST/$d/" --transfers 1 --retries 3 --low-level-retries 20 --drive-chunk-size 64M &&{ ok=1;break; }
    echo "UPLOAD_RETRY $attempt $d/$n";sleep 60
  done
  remote=$(rclone md5sum "$DEST/$d/$n" 2>/dev/null | cut -f1)
  st=FAILED;[[ $ok == 1 && -n $remote && $remote == "$md5" ]]&&st=UPLOADED
  printf '{"time":"%s","file":"%s/%s","bytes":%s,"sha256":"%s","md5_local":"%s","md5_drive":"%s","seconds":%s,"status":"%s"}\n' "$(date -u +%FT%TZ)" "$d" "$n" "$bytes" "$sha" "$md5" "${remote:-}" "$(( $(date +%s)-s ))" "$st" >>"$REC"
  echo "UPLOAD_END $st $d/$n $(( $(date +%s)-s ))s remote_md5=${remote:-none}"
done <"$LIST"
echo "UPLOADER_DONE $(date -u +%FT%TZ)"
