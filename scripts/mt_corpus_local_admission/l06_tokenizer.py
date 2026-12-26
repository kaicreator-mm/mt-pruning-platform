"""L06: tokenizer / chat-template compatibility of candidates for Hy-MT3 1.8B and 7B (CPU only, no training).

Usage (venv python):
  python -I l06_tokenizer.py --candidates CAND.jsonl.gz --tok18 DIR --tok7b DIR --repo ROOT \
      --out tokenizer_report.json --rows tokenizer_rows.jsonl.gz

Prompts come from the repo's mtpruning.corpus.build_prompt (the exact construction the trainer uses).
Sequences follow each model's own chat_template.jinja; the fast prefix/suffix path is verified against
transformers' apply_chat_template on a sample. Loss mask = prompt masked (-100), response + EOS supervised.
"""
from __future__ import annotations

import argparse
import gzip
import json
import random
import statistics
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import write_json

HARD_LIMIT = 1024      # total sequence limit used by the R40/R41 trainers (7B: rows over 1024 were excluded)
MOBILE_SOFT_LIMIT = 512  # mobile offline pool: flagged when any direction exceeds this
ZAWGYI_INDICATORS = {0x1039: "U+1039", 0x103B: "U+103B", 0x103C: "U+103C", 0x103E: "U+103E"}
CTRL = {(0x200B, "ZWSP"), (0x200C, "ZWNJ"), (0x200D, "ZWJ"), (0xFEFF, "BOM")}


def pct(xs, q):
    if not xs:
        return 0
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


MYANMAR_MARKS = {chr(c) for c in list(range(0x102B, 0x1033)) + list(range(0x103B, 0x103F))}


def zawgyi_suspect(t: str) -> int:
    """Zawgyi ordering suspects in Unicode Burmese text.

    Unicode Burmese writes asat (U+103A) at the end of a killed syllable, before a consonant, a space or the
    visarga. Zawgyi reuses that code point as the medial signs, so an asat directly followed by a vowel sign
    (U+102B-U+1032) is a Zawgyi ordering. An asat followed by a medial sign is only a suspect when the medial does
    not itself carry a vowel: asat + medial ya + vowel is the standard spelling of a killed consonant plus a
    "kya" syllable (ယောက်ျား, မျက်နှာ-type sequences). U+1039/U+103B/U+103C/U+103E by themselves are normal
    (မင်္ဂလာ, ကျ, ဖြ, ကိစ္စ)."""
    n = 0
    for i, ch in enumerate(t[:-1]):
        if ch == "်":
            nxt = t[i + 1]
            if 0x102B <= ord(nxt) <= 0x1032:
                n += 1
            elif ord(nxt) in (0x103B, 0x103C, 0x103D, 0x103E) and not (i + 2 < len(t) and 0x102B <= ord(t[i + 2]) <= 0x1032):
                n += 1
    return n


def unicode_audit(texts):
    c = Counter()
    for t in texts:
        if unicodedata.normalize("NFC", t) != t:
            c["not_nfc"] += 1
        z = zawgyi_suspect(t)
        if z:
            c["zawgyi_suspect_texts"] += 1
            c["zawgyi_suspect_positions"] += z
        for ch in t:
            cp = ord(ch)
            if cp in CTRL_N:
                c["ctrl_" + CTRL_N[cp]] += 1
            cat = unicodedata.category(ch)
            if cat in ("Cn", "Cs", "Co"):
                c["cat_" + cat] += 1
            if cat == "Cc" and ch not in "\n\t":
                c["control_char"] += 1
    return dict(c)


CTRL_N = {0x200B: "ZWSP", 0x200C: "ZWNJ", 0x200D: "ZWJ", 0xFEFF: "BOM"}


class Model:
    def __init__(self, path: Path, name: str):
        from transformers import AutoTokenizer
        self.name, self.path = name, path
        self.tok = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
        t = self.tok
        self.bos, self.eos = t.bos_token_id, t.eos_token_id
        first_added = min(t.get_added_vocab().values())
        self.min_added = first_added
        text = (path / "chat_template.jinja").read_text(encoding="utf-8")
        if "hy_User" in text:
            u = t.convert_tokens_to_ids("<｜hy_User｜>")
            a = t.convert_tokens_to_ids("<｜hy_Assistant｜>")
            self.wrap = ("pre", [self.bos, u], [a])
        else:
            e0 = t.convert_tokens_to_ids("<|extra_0|>")
            self.wrap = ("inline", [self.bos], [e0])
        self.mode = self.wrap[0]
        self.special_ids = set(t.all_special_ids) | set(t.get_added_vocab().values())
        self.tokens_per_char = defaultdict(lambda: [0, 0])

    def prompt_ids_batch(self, prompts):
        pre = self.wrap[1]
        body = self.tok(prompts, add_special_tokens=False)["input_ids"]
        return [pre + b + self.wrap[2] for b in body]

    def check_template(self, prompts, fast, n=150):
        rng = random.Random(7)
        bad = 0
        for i in rng.sample(range(len(prompts)), min(n, len(prompts))):
            ref = self.tok.apply_chat_template([{"role": "user", "content": prompts[i]}], tokenize=True,
                                               add_generation_prompt=True, return_dict=False)
            if isinstance(ref, dict):
                ref = ref["input_ids"]
            if ref and isinstance(ref[0], list):
                ref = ref[0]
            bad += list(ref) != fast[i]
        return n, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--tok18", required=True)
    ap.add_argument("--tok7b", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", required=True)
    a = ap.parse_args()
    sys.path.insert(0, a.repo)
    from mtpruning.corpus import build_prompt

    recs = [json.loads(l) for l in gzip.open(a.candidates, "rt", encoding="utf-8")]
    for o in recs:
        o["langs"] = [l for l in ("zh", "my", "en") if (o.get(l) or "").strip()]
    report = {"label": "L06_TOKENIZER_COMPATIBILITY", "records": len(recs), "hard_limit_tokens": HARD_LIMIT,
              "mobile_soft_limit_tokens": MOBILE_SOFT_LIMIT, "gpu_used": False,
              "unicode_audit": {l: unicode_audit([o[l] for o in recs if o.get(l)]) for l in ("zh", "my", "en")},
              "models": {}}
    out = gzip.open(a.rows, "wt", encoding="utf-8")
    for name, path in (("1.8B", Path(a.tok18)), ("7B", Path(a.tok7b))):
        m = Model(path, name)
        # cache text encodings, then build every (src,tgt) direction
        enc = {}
        for lang in ("zh", "my", "en"):
            texts = [o[lang] for o in recs if o.get(lang)]
            enc[lang] = {t: ids for t, ids in zip(texts, m.tok(texts, add_special_tokens=False)["input_ids"])}
        jobs = []  # (record index, src, tgt, prompt)
        for i, o in enumerate(recs):
            for s in o["langs"]:
                for t in o["langs"]:
                    if s != t:
                        jobs.append((i, s, t, build_prompt(s, t, o[s])[0]))
        pids = m.prompt_ids_batch([j[3] for j in jobs])
        n_chk, n_bad = m.check_template([j[3] for j in jobs], pids)
        stats = defaultdict(lambda: {"total": [], "resp": [], "prompt": []})
        flags = Counter()
        per_rec = defaultdict(lambda: {"dirs": {}, "max_total": 0})
        bad_roundtrip, special_leak = [], []
        for (i, s, t, prompt), pi in zip(jobs, pids):
            o = recs[i]
            ri = enc[t][o[t]]
            total = len(pi) + len(ri) + 1
            d = f"{s}-{t}"
            st = stats[d]
            st["total"].append(total); st["resp"].append(len(ri) + 1); st["prompt"].append(len(pi))
            r = per_rec[i]
            r["dirs"][d] = [len(pi), len(ri) + 1]
            r["max_total"] = max(r["max_total"], total)
            if not ri:
                flags["empty_response_encoding"] += 1
            if total > HARD_LIMIT:
                flags["over_hard_limit_" + d] += 1
            if total > MOBILE_SOFT_LIMIT:
                flags["over_mobile_soft_limit_" + d] += 1
            body = pi[2:-1] if m.mode == "pre" else pi[1:-1]
            if any(x in m.special_ids for x in body) or any(x in m.special_ids for x in ri):
                special_leak.append(o["id"])
            # loss mask: prompt masked, response + eos supervised; supervised part must decode to target + eos
            labels = [-100] * len(pi) + ri + [m.eos]
            sup = [x for x in labels if x != -100]
            if len(labels) != total or len(sup) != len(ri) + 1:
                flags["mask_length_error"] += 1
            if len(bad_roundtrip) < 20 and (m.tok.decode(ri) != o[t] or m.tok.decode(body) != prompt):
                bad_roundtrip.append(o["id"])
            m.tokens_per_char[s][0] += len(pi); m.tokens_per_char[s][1] += len(prompt)
        # record-level status
        for i, r in per_rec.items():
            o = recs[i]
            r["id"], r["pool"], r["ds"] = o["id"], o.get("pool"), o.get("ds")
            r["within_hard_limit"] = r["max_total"] <= HARD_LIMIT
            r["within_mobile_soft_limit"] = r["max_total"] <= MOBILE_SOFT_LIMIT
            out.write(json.dumps({"model": name, **r}, ensure_ascii=False) + "\n")
        tpc = {l: round(v[0] / v[1], 4) for l, v in m.tokens_per_char.items()}
        report["models"][name] = {
            "tokenizer_json_sha256": __import__("hashlib").sha256((path / "tokenizer.json").read_bytes()).hexdigest(),
            "vocab_size": m.tok.vocab_size, "added_tokens": len(m.tok.get_added_vocab()), "bos": m.bos, "eos": m.eos,
            "chat_template_wrapper": m.mode, "template_verified_against_apply_chat_template": {"sampled": n_chk, "mismatch": n_bad},
            "directions": len(jobs), "records_with_directions": len(per_rec),
            "per_direction": {d: {"n": len(v["total"]), "prompt_p50_p90_p99_max": [pct(v["prompt"], .5), pct(v["prompt"], .9), pct(v["prompt"], .99), max(v["prompt"])],
                                  "response_p50_p90_p99_max": [pct(v["resp"], .5), pct(v["resp"], .9), pct(v["resp"], .99), max(v["resp"])],
                                  "total_p50_p90_p99_max": [pct(v["total"], .5), pct(v["total"], .9), pct(v["total"], .99), max(v["total"])],
                                  "over_512": sum(1 for x in v["total"] if x > MOBILE_SOFT_LIMIT), "over_1024": sum(1 for x in v["total"] if x > HARD_LIMIT)}
                              for d, v in sorted(stats.items())},
            "prompt_tokens_per_prompt_char": tpc, "flags": dict(flags),
            "records_within_hard_limit": sum(1 for r in per_rec.values() if r["within_hard_limit"]),
            "records_within_mobile_soft_limit": sum(1 for r in per_rec.values() if r["within_mobile_soft_limit"]),
            "special_token_leak_records": len(set(special_leak)), "roundtrip_mismatch_examples": bad_roundtrip,
        }
        print(name, json.dumps({k: report["models"][name][k] for k in ("directions", "flags", "records_within_hard_limit",
                                                              "records_within_mobile_soft_limit", "special_token_leak_records")}))
    out.close()
    write_json(a.out, report)
    print("unicode", json.dumps(report["unicode_audit"]))


if __name__ == "__main__":
    main()
