"""R39-R1 P02: check the fetched HF files against what Hugging Face lists at the pinned revision.

  python3 -I -B verify_hf.py --base DIR --out PINS --manifest MANIFEST

For every file of the two model directories the listing of the pinned revision is read once and
written to PINS (the identity P02 binds to); then each local file is hashed: a large file by the
sha256 of its LFS object, a small file by the git blob id of its content. The manifest is written
once, whatever the outcome, and names every file with its size, both hashes and the result.
"""
import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

MODELS = {'hy-mt3-1.8b': ('tencent/Hy-MT3-1.8B', '3e6f986e50bc409f31168973183bf653b236174d'),
          'hy-mt3-7b': ('tencent/Hy-MT3-7B', '769b1a2c00af445807aa1b623a43f21549b9feae')}
WANTED = ('chat_template.jinja', 'config.json', 'generation_config.json', 'special_tokens_map.json',
          'tokenizer.json', 'tokenizer_config.json', 'model.safetensors', 'model.safetensors.index.json',
          'model-00001-of-00004.safetensors', 'model-00002-of-00004.safetensors',
          'model-00003-of-00004.safetensors', 'model-00004-of-00004.safetensors')


def listing(repo, revision):
    url = 'https://huggingface.co/api/models/%s/tree/%s' % (repo, revision)
    with urllib.request.urlopen(url, timeout=60) as response:
        return {row['path']: row for row in json.load(response)}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def blob_sha1(path):
    data = Path(path).read_bytes()
    return hashlib.sha1(b'blob %d\x00' % len(data) + data).hexdigest()


def verify(base, out, manifest):
    base = Path(base)
    pins, files, ok = {}, {}, True
    for name, (repo, revision) in MODELS.items():
        rows = listing(repo, revision)
        pins[name] = {'repo': repo, 'revision': revision,
                      'files': {path: {'bytes': row['size'], 'sha256': (row.get('lfs') or {}).get('oid'),
                                       'git_blob_sha1': None if row.get('lfs') else row['oid']}
                                for path, row in rows.items() if path in WANTED}}
        for path, expected in pins[name]['files'].items():
            local = base / name / path
            row = {'expected_bytes': expected['bytes'], 'expected_sha256': expected['sha256'],
                   'expected_git_blob_sha1': expected['git_blob_sha1']}
            if not local.is_file():
                row.update(status='MISSING')
            else:
                data = local.read_bytes() if expected['sha256'] is None else None
                row['bytes'] = local.stat().st_size
                if expected['sha256'] is not None:
                    row['sha256'] = sha256_file(local)
                    good = row['sha256'] == expected['sha256']
                else:
                    row['git_blob_sha1'] = hashlib.sha1(b'blob %d\x00' % len(data) + data).hexdigest()
                    good = row['git_blob_sha1'] == expected['git_blob_sha1']
                row['status'] = 'VERIFIED' if good and row['bytes'] == expected['bytes'] else 'MISMATCH'
            ok = ok and row['status'] == 'VERIFIED'
            files['%s/%s' % (name, path)] = row
    result = {'status': 'HF_FILES_VERIFIED' if ok else 'HF_FILES_NOT_VERIFIED', 'pins': pins, 'files': files,
              'verified': sum(r['status'] == 'VERIFIED' for r in files.values()), 'expected': len(files)}
    Path(out).write_text(json.dumps(pins, indent=1, sort_keys=True) + '\n', encoding='utf-8')
    target = Path(manifest)
    if target.exists():
        raise SystemExit('the manifest exists; not overwritten: %s' % target)
    with target.open('x', encoding='utf-8') as handle:
        json.dump(result, handle, indent=1, sort_keys=True)
        handle.write('\n')
    print(json.dumps({'status': result['status'], 'verified': result['verified'], 'expected': result['expected'],
                      'not_verified': sorted(k for k, r in files.items() if r['status'] != 'VERIFIED')}))
    return 0 if ok else 5


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--manifest', required=True)
    args = parser.parse_args()
    return verify(args.base, args.out, args.manifest)


if __name__ == '__main__':
    sys.exit(main())
