"""Shared helpers for the MT_CORPUS_EXISTING_DATA_LOCAL_ADMISSION_V1 tools.

Pure standard library. Every tool takes explicit paths and writes a JSON report; nothing is inferred
from a producer's completion claim.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

LABEL = "MT_CORPUS_EXISTING_DATA_LOCAL_ADMISSION_V1"
PARENT = "MT_CORPUS_EXISTING_DATA_ADMISSION_V1"
LANGS = ("zh", "en", "my")
DIRECTIONS = ("zh-my", "my-zh", "en-my", "my-en", "zh-en", "en-zh")
NEAR_JACCARD = 0.75
SHINGLE_N = 4
SKETCH_K = 24


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(s: str) -> str:
    """Expression hash of mt-multilingual-corpus SPEC: raw decoded text UTF-8, no newline, no normalization."""
    return "" if s == "" else hashlib.sha256(s.encode("utf-8")).hexdigest()


def open_text(path):
    p = Path(path)
    if p.suffix == ".gz":
        return io.TextIOWrapper(gzip.open(p, "rb"), encoding="utf-8", newline="")
    return open(p, encoding="utf-8", newline="")


def read_bytes(path) -> bytes:
    p = Path(path)
    return gzip.decompress(p.read_bytes()) if p.suffix == ".gz" else p.read_bytes()


def iter_jsonl(path):
    """Yield (line_no, object); a blank, malformed or non-object line raises."""
    with open_text(path) as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                raise ValueError(f"{path}:{n}: blank line")
            o = json.loads(line)
            if not isinstance(o, dict):
                raise ValueError(f"{path}:{n}: not an object")
            yield n, o


def write_jsonl_gz(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=False) + "\n", encoding="utf-8")


def norm(s: str) -> str:
    """NFKC + casefold + drop whitespace, punctuation, separators and format controls. Comparison only."""
    out = []
    for ch in unicodedata.normalize("NFKC", s).casefold():
        cat = unicodedata.category(ch)
        if ch.isspace() or cat[0] in "PZ" or cat == "Cf":
            continue
        out.append(ch)
    return "".join(out)


def norm_hash(s: str) -> str:
    return sha256_text(norm(s))


def shingles(s: str, n: int = SHINGLE_N) -> frozenset:
    t = norm(s)
    if len(t) <= n:
        return frozenset([t]) if t else frozenset()
    return frozenset(t[i:i + n] for i in range(len(t) - n + 1))


def _h64(b: bytes) -> int:
    return int.from_bytes(hashlib.blake2b(b, digest_size=8).digest(), "big")


def sketch(sh: frozenset, k: int = SKETCH_K, salt: bytes = b"") -> list:
    """Bottom-k min-hashes. For Jaccard J two sets share about k*J/(1+J) of their k values."""
    return sorted(_h64(salt + s.encode("utf-8")) for s in sh)[:k]


def jaccard(a: frozenset, b: frozenset) -> float:
    if not a or not b:
        return 1.0 if a == b else 0.0
    return len(a & b) / len(a | b)


def candidate_pairs(sketches: list, min_shared: int, block: int = 128):
    """Yield (i, j, shared) for index pairs sharing at least min_shared sketch values (i < j).

    Exact over the sketches. Block-wise numpy broadcast: template clusters share one minimum-hash value,
    which turns an inverted-index pair count into O(n^2) memory.
    """
    import numpy as np

    K = max(len(s) for s in sketches)
    S = np.zeros((len(sketches), K), dtype=np.uint64)
    M = np.zeros((len(sketches), K), dtype=bool)  # short texts have fewer than K sketch values
    for i, s in enumerate(sketches):
        S[i, :len(s)] = s
        M[i, :len(s)] = True
    n = len(S)
    for start in range(0, n, block):
        b0 = min(start + block, n)
        blk, bm = S[start:b0], M[start:b0]
        shared = ((blk[:, None, :] == S[None, :, :]) & bm[:, None, :] & M[None, :, :]).sum(axis=2)
        for a, b in zip(*np.nonzero(shared >= min_shared)):
            i, j = int(start + a), int(b)
            if i < j:
                yield i, j, int(shared[a, b])


def load_records(path, key="semantic_id"):
    recs, dups = {}, []
    for n, o in iter_jsonl(path):
        k = o.get(key)
        if k in recs:
            dups.append(k)
        recs[k] = o
    return recs, dups


def check(name, ok, **detail):
    return {"check": name, "status": "PASS" if ok else "FAIL", **detail}
