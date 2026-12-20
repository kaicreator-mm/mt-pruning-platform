"""R39-R1 P02: the 7B shards through the hub client, which resumes what is on disk.

  python -I -B download_hub.py

curl against the Xet bridge returned exit 0 on truncated bodies, so a shard could end as a short
file named complete, and its connections ran at kilobytes a second. huggingface_hub with hf_xet
downloads a file in verified chunks and keeps an unfinished file under .cache/huggingface as
.incomplete, which the next call continues. Every call is retried; the content is checked against
the pinned revision afterwards by verify_hf.py, not here.
"""
import os
import sys
import time

os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')
os.environ.setdefault('HF_XET_HIGH_PERFORMANCE', '1')
os.environ.setdefault('HF_HUB_DOWNLOAD_TIMEOUT', '60')

REPO, REVISION = 'tencent/Hy-MT3-7B', '769b1a2c00af445807aa1b623a43f21549b9feae'
BASE = '/home/cc/.cache/mt-pruning/r39-r1-hf'
SHARDS = ['model-%05d-of-00004.safetensors' % n for n in range(1, 5)]


def log(message):
    print(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), message, flush=True)


def sizes(directory):
    return {name: os.path.getsize(os.path.join(directory, name)) if os.path.exists(os.path.join(directory, name)) else 0
            for name in SHARDS}


def main(attempts=80, pause=20):
    from huggingface_hub import snapshot_download
    for attempt in range(1, attempts + 1):
        try:
            snapshot_download(REPO, revision=REVISION, allow_patterns=SHARDS, local_dir='%s/hy-mt3-7b' % BASE, max_workers=4)
            log('the hub reports the four shards complete: %s' % sizes('%s/hy-mt3-7b' % BASE))
            return 0
        except Exception as error:
            log('attempt %d stopped: %s: %s; on disk %s' % (attempt, type(error).__name__, str(error)[:160], sizes('%s/hy-mt3-7b' % BASE)))
            time.sleep(pause)
    return 4


if __name__ == '__main__':
    sys.exit(main())
