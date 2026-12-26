"""L02/L03 matcher, run on LAN200 (read-only, nice). Compares training candidates against every
text-bearing and token-id data file under ~/.cache/mt-pruning. Emits match records WITHOUT any
historical/protected text: candidate id, candidate language, match type, jaccard, file, line, field.

Usage: python lan_match.py CANDIDATES.jsonl.gz INVENTORY.tsv OUT_DIR TOKENIZER_1P8B_JSON
"""
import gzip, hashlib, io, json, os, re, sys, time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import jaccard, norm, norm_hash, shingles, sketch

CAND, INV, OUT, TOK = sys.argv[1:5]
ROOT = os.path.expanduser("~/.cache/mt-pruning")
MIN_SHARED, NEAR = 8, 0.75
TEXT_KEYS = re.compile(r"^(source|target|reference|references|zh|my|en|text_reference|teacher_target|revised_target|"
                       r"suggested_target|corrected_target|original_target|new_target|old_target|negative_target|"
                       r"student_output|prompt|source_text|target_text|full_source|visible_source_prefix|anchor_text|"
                       r"visible_context|query_span|source_span|target_span|baseline|translation|hypothesis|text|"
                       r"baseline\.text|raw_output|processed_prompt|entry\.zh_name|entry\.my_name|zh_name|my_name|alias|"
                       r"alias_text|article|fact|note|reason|evidence|draft)$")
ID_KEYS = re.compile(r"(^|,|\.)(prompt_ids|response_ids|tail_ids|input_ids|ids)(,|$)")
SKIP_DIR = re.compile(r"(^|/)(hf_home|env|__pycache__|site-packages)(/|$)|decode|greedy|generation|steering|/runs/|per-step|step\d")
ROLE = [(r"fit_tokens|tokens-v1/fit|(^|/)fit\.json|fit_reviewed|/train\.|train\.jsonl|schedule\.json|stage", "train_fit"),
        (r"cal\.jsonl|calib|/cal/|dev_probe|devprobe", "cal_devprobe"),
        (r"independent|holdout|sealed|/test|test\.|_test", "test"),
        (r"dev|eval|panel|validation|gate|fresh", "dev_eval"),
        (r"admission|review|curation|audit", "review"),
        (r"catalog|candidate|staging|handoff|raw|supplement|input", "catalog")]


def role_of(path):
    for pat, role in ROLE:
        if re.search(pat, path, re.I):
            return role
    return "other"


def strings_of(obj, cb, prefix=""):
    """Call cb(text, field) for every natural-language string under a text-like key."""
    if isinstance(obj, dict):
        last = prefix.rsplit(".", 1)[-1]
        for k, v in obj.items():
            p = f"{prefix}.{k}" if prefix else k
            if isinstance(v, str):
                if TEXT_KEYS.search(k) or (prefix and TEXT_KEYS.search(f"{last}.{k}")) or re.search(r"(source|target|text|name|reference)", k):
                    if len(v) >= 2 and re.search(r"[A-Za-z\u00c0-\u024f\u4e00-\u9fff\u1000-\u109f]", v):
                        if not re.fullmatch(r"[0-9a-f]{32,64}", v) and not v.startswith(("{", "[", "http", "/")) and "\t" not in v:
                            cb(v, p)
            elif isinstance(v, (dict, list)):
                strings_of(v, cb, p)
    elif isinstance(obj, list):
        for v in obj:
            strings_of(v, cb, prefix)


def main():
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(TOK)
    cands, sh_of, cand_by_nh, cand_sk = [], {}, defaultdict(list), defaultdict(list)
    with gzip.open(CAND, "rt", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            for lang in ("zh", "my", "en"):
                t = o.get(lang) or ""
                if not norm(t):
                    continue
                sh = shingles(t)
                i = len(cands)
                cands.append((o["id"], lang))
                sh_of[i] = sh
                cand_by_nh[norm_hash(t)].append(i)
                for v in set(sketch(sh)):
                    cand_sk[v].append(i)
    print("candidate strings", len(cands), flush=True)

    inv = [l.rstrip("\n").split("\t") for l in open(INV, encoding="utf-8")]
    targets = []
    for r in inv:
        if len(r) < 6 or SKIP_DIR.search(r[0]):
            continue
        kind, keys, fields = r[2], r[4], r[5]
        if fields or (kind.startswith("json") and ID_KEYS.search(keys)) or kind == "lines":
            targets.append(r)
    if len(sys.argv) > 5 and sys.argv[5] == "idonly":  # second pass: token-id files only
        targets = [r for r in targets if r[2].startswith("json") and ID_KEYS.search(r[4])]
    print("target files", len(targets), flush=True)

    os.makedirs(OUT, exist_ok=True)
    fm = gzip.open(os.path.join(OUT, "file_stats.jsonl.gz"), "wt", encoding="utf-8")
    om = gzip.open(os.path.join(OUT, "matches.jsonl.gz"), "wt", encoding="utf-8")
    seen_pair, n_exact, n_near, n_str = set(), 0, 0, 0
    t0 = time.time()
    for n, r in enumerate(targets):
        path, size, kind = r[0], int(r[1]), r[2]
        p = os.path.join(ROOT, path)
        strs = {}
        if size > 600 * 1024 * 1024:
            continue
        try:
            opener = (lambda: io.TextIOWrapper(gzip.open(p, "rb"), encoding="utf-8", errors="replace")) if p.endswith(".gz") else \
                     (lambda: open(p, encoding="utf-8", errors="replace"))
            with opener() as f:
                if kind == "lines":
                    for ln, line in enumerate(f, 1):
                        s = line.strip()
                        if s:
                            strs.setdefault(norm_hash(s), s)
                elif kind.startswith("json:") and not p.endswith(".gz"):
                    head = f.read(700_000_000)
                    try:
                        obj = json.loads(head)
                    except Exception:
                        obj = None
                        for ln, line in enumerate(head.splitlines(), 1):  # JSONL misdetected as json
                            try:
                                o = json.loads(line)
                            except Exception:
                                continue
                            strings_of(o, lambda s, fld, ln=ln: strs.setdefault(norm_hash(s), s))
                    if obj is not None:
                        strings_of(obj, lambda s, fld: strs.setdefault(norm_hash(s), s))
                else:
                    for ln, line in enumerate(f, 1):
                        try:
                            o = json.loads(line)
                        except Exception:
                            continue
                        strings_of(o, lambda s, fld: strs.setdefault(norm_hash(s), s))
                        if isinstance(o, dict):  # token-id records: decode runs between special tokens
                            runs, cur = [], []
                            for k in ("prompt_ids", "response_ids", "tail_ids", "input_ids", "ids"):
                                v = o.get(k)
                                if isinstance(v, str):
                                    try:
                                        v = json.loads(v)
                                    except Exception:
                                        v = None
                                if isinstance(v, list):
                                    for t in v:
                                        if isinstance(t, int) and t >= 120000:
                                            if cur:
                                                runs.append(cur)
                                            cur = []
                                        else:
                                            cur.append(t)
                            if cur:
                                runs.append(cur)
                            for run in runs:
                                for piece in re.split(r"[`\n]", tok.decode(run) or ""):
                                    if norm(piece):
                                        strs.setdefault(norm_hash(piece), piece)
        except Exception as e:  # noqa: BLE001
            fm.write(json.dumps({"file": path, "error": f"{type(e).__name__}: {e}", "role": role_of(path)}) + "\n")
            continue
        n_str += len(strs)
        file_hits = 0
        for h, s in strs.items():
            hit = cand_by_nh.get(h)
            if hit:
                file_hits += 1
                for i in hit:
                    key = (i, path, "exact")
                    if key not in seen_pair:
                        seen_pair.add(key)
                        n_exact += 1
                        om.write(json.dumps([cands[i][0], cands[i][1], "exact", 1.0, path]) + "\n")
            sh = shingles(s)
            if len(sh) < 3:
                continue
            cnt = defaultdict(int)
            for v in set(sketch(sh)):
                for i in cand_sk.get(v, ()):
                    cnt[i] += 1
            for i, c in cnt.items():
                if c >= MIN_SHARED:
                    j = jaccard(sh, sh_of[i])
                    if j >= NEAR:
                        file_hits += 1
                        key = (i, path, "near")
                        if key not in seen_pair:
                            seen_pair.add(key)
                            n_near += 1
                            om.write(json.dumps([cands[i][0], cands[i][1], "near", round(j, 4), path]) + "\n")
        fm.write(json.dumps({"file": path, "bytes": size, "kind": kind, "keys": r[4][:200], "fields": r[5][:300],
                             "unique_strings": len(strs), "candidate_hits": file_hits, "role": role_of(path)}) + "\n")
        if n % 200 == 0:
            print(n, len(targets), "strings", n_str, "exact", n_exact, "near", n_near, f"{time.time() - t0:.0f}s", flush=True)
    fm.close()
    om.close()
    print("DONE files", len(targets), "strings", n_str, "exact", n_exact, "near", n_near, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
