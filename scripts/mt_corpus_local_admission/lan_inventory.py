"""Read-only inventory of record-like data files under ~/.cache/mt-pruning (run on LAN200 with nice).

Walks the cache, peeks the first record of every data-like file and writes one TSV row per file:
path, bytes, ext, kind, n_keys_hint, text_fields, sha256_1k (of the first 4 KiB, to spot duplicates), err.
No file is modified. Large/binary files are skipped by extension.
"""
import hashlib, json, os, sys, gzip, io, re

ROOT = os.path.expanduser(sys.argv[1])
OUT = sys.argv[2]
EXTS = {".jsonl", ".json", ".tsv", ".txt", ".csv", ".mix", ".json", ".yaml"}
SKIP = {"hf_home", "env", "site-packages", "node_modules", "__pycache__", ".git", "lib", "bin"}
CJK = re.compile(r"[\u4e00-\u9fff]")
MY = re.compile(r"[\u1000-\u109f]")


def open_maybe_gz(p):
    if p.endswith(".gz"):
        return io.TextIOWrapper(gzip.open(p, "rb"), encoding="utf-8", errors="replace")
    return io.TextIOWrapper(open(p, "rb"), encoding="utf-8", errors="replace")


def text_fields(o):
    out = []
    if isinstance(o, dict):
        for k, v in o.items():
            if isinstance(v, str) and (CJK.search(v) or MY.search(v)):
                out.append(k)
            elif isinstance(v, str) and k in ("source", "target", "reference", "prompt", "response", "text", "src", "tgt"):
                out.append(k)
            elif isinstance(v, dict):
                for kk in text_fields(v):
                    out.append(f"{k}.{kk}")
    return out


rows = []
n_files = 0
for dp, dns, fns in os.walk(ROOT):
    dns[:] = [d for d in dns if d not in SKIP and not d.startswith("r23")]
    depth = dp[len(ROOT):].count(os.sep)
    if depth > 7:
        dns[:] = []
    for fn in fns:
        ext = os.path.splitext(fn)[1].lower()
        base_ext = os.path.splitext(os.path.splitext(fn)[0])[1].lower()
        if ext not in EXTS and not (ext == ".gz" and base_ext in (".jsonl", ".json", ".tsv", ".txt")):
            continue
        if ext in (".yaml",) and not fn.endswith((".yaml", ".yml")):
            continue
        p = os.path.join(dp, fn)
        try:
            st = os.stat(p)
        except OSError:
            continue
        if st.st_size > 400 * 1024 * 1024 or st.st_size == 0:
            continue
        n_files += 1
        rel = os.path.relpath(p, ROOT)
        kind, keys, fields, err = "", "", "", ""
        try:
            if ext in (".json",) and base_ext != ".gz" or fn.endswith(".json.gz"):
                with open_maybe_gz(p) as f:
                    head = f.read(20_000_000)
                o = json.loads(head)
                if isinstance(o, dict):
                    kind = "json:dict"
                    keys = ",".join(list(o.keys())[:14])
                    for k, v in o.items():
                        if isinstance(v, list) and v and isinstance(v[0], dict):
                            keys += f" | {k}[0]:" + ",".join(list(v[0].keys())[:14])
                            fields = ",".join(sorted(set(text_fields(v[0]))))
                elif isinstance(o, list):
                    kind = f"json:list:{len(o)}"
                    if o and isinstance(o[0], dict):
                        keys = ",".join(list(o[0].keys())[:14])
                        fields = ",".join(sorted(set(text_fields(o[0]))))
            else:
                with open_maybe_gz(p) as f:
                    first = f.readline()
                    second = f.readline()
                h = hashlib.sha256((first + second).encode("utf-8", "replace")).hexdigest()[:16]
                try:
                    o = json.loads(first)
                    if isinstance(o, dict):
                        kind = "jsonl:dict"
                        keys = ",".join(list(o.keys())[:14])
                        fields = ",".join(sorted(set(text_fields(o))))
                    else:
                        kind = f"jsonl:{type(o).__name__}"
                except Exception:
                    kind = "lines"
                    fields = "CJK" if CJK.search(first) else ("MY" if MY.search(first) else "")
                rows.append(f"{rel}\t{st.st_size}\t{kind}\t{h}\t{keys}\t{fields}\t")
                continue
            h = hashlib.sha256(head[:4096].encode("utf-8", "replace")).hexdigest()[:16]
            rows.append(f"{rel}\t{st.st_size}\t{kind}\t{h}\t{keys}\t{fields}\t")
        except Exception as e:
            err = type(e).__name__
            rows.append(f"{rel}\t{st.st_size}\t?\t\t\t\t{err}")
        if len(rows) % 2000 == 0:
            with open(OUT, "w", encoding="utf-8") as f:
                f.write("\n".join(rows))

with open(OUT, "w", encoding="utf-8") as f:
    f.write("\n".join(rows) + "\n")
print("files", n_files, "rows", len(rows))
