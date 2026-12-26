"""L05 part 1: deterministic full-coverage quality rules over every candidate + a reproducible stratified
sample for independent semantic review.

Usage (venv python):
  python -I l05_quality_rules.py --candidates CAND.jsonl.gz --out-dir DIR [--seed 20261226]
Writes quality_rules.jsonl.gz (per-record flags), rule_summary.json and review_sample.jsonl.
Rules separate BLOCKING flags (the record cannot be admitted until a reviewer resolves them) from LEADS
(review hints only).
"""
from __future__ import annotations

import argparse
import gzip
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import write_json

MY_DIGIT = str.maketrans("၀၁၂၃၄၅၆၇၈၉", "0123456789")
FW_DIGIT = str.maketrans("０１２３４５６７８９", "0123456789")
CJK = re.compile(r"[\u3400-\u9fff\uf900-\ufaff]")
MYM = re.compile(r"[\u1000-\u109f]")
LATIN = re.compile(r"[A-Za-z]")
SPEAKER = re.compile(r"[\[【(（]([^\]】)）\n]{1,12})[\]】)）](?=[\s:：,，。]*)")
BRACKETS = {"{": "{}", "}": "{}", "[": "[]", "]": "[]", "【": "【】", "】": "【】"}
NEG_ZH = re.compile(r"(不|没|别|无|未|非|勿|莫|毫无|并不|不要|没有|不能|不可以|不可能)")
NEG_MY = re.compile(r"(မ|ဘူး|လဲမဟုတ်|ဟုတ်မဟုတ်)")
KYAT = re.compile(r"(缅币|基亚|kyat|Ks|ကျပ်)", re.I)
SAMPLE_PLAN = {"mobile_v1_0_2": 50, "general_v2_6_3": 30, "dialogue_v1_2": 40, "ecommerce_v1_3": 40,
               "relationship_v1_1": 45, "hard_v2": 25, "hard_v4": 15}
LEAD_RISK_SHARE = 0.3


def digits(s: str) -> Counter:
    return Counter(ch for ch in s.translate(FW_DIGIT).translate(MY_DIGIT) if ch.isdigit())


CODE_TOKEN = re.compile(
    r"[0-9]{1,3}(?:,[0-9]{3})+[A-Za-z]{0,6}"          # 1,200ms
    r"|[0-9]+(?:[.×:/\-][0-9]+)*[A-Za-z]{0,6}"        # 12A, 2.4GHz, 60×40×25cm, 3.0
    r"|[A-Za-z]{1,8}\-?[0-9][0-9A-Za-z.\-]*[A-Za-z]{0,6}")  # CP-398, ECV12-205 (letters must touch digits)


def code_tokens(s: str) -> Counter:
    """Digit runs and alnum codes (60×40×25cm, CP-398, USB 3.0, 4K, 38.5). Burmese/Chinese number words are not codes."""
    t = s.translate(FW_DIGIT).translate(MY_DIGIT)
    return Counter(m.upper().replace("X", "×").replace("：", ":").rstrip(".:-") for m in CODE_TOKEN.findall(t))


def speaker_tags(s: str) -> list:
    return [m.group(1) for m in re.finditer(r"^\s*[\[【]([A-Za-z]{1,2}|[甲乙丙丁])[\]】]", s, flags=re.M)]


def audit(o: dict, ratio_band: tuple) -> list:
    zh, my, en = o.get("zh", ""), o.get("my", ""), o.get("en") or ""
    flags = []
    c_zh, c_my, c_en = code_tokens(zh), code_tokens(my), code_tokens(en)
    # alnum model codes (CP-398, ECV12-205) can never be legitimately converted; plain numbers may be
    # (120万缅币 -> ၁၂ သိန်း, 六点 -> six) and are only leads
    is_code = lambda t: bool(re.search(r"[0-9]", t)) and bool(re.search(r"[A-Z]", t))
    if any(t for t in (c_zh - c_my) if is_code(t)):
        flags.append("blocking:model_code_missing_in_my")
    if en and any(t for t in (c_zh - c_en) if is_code(t)):
        flags.append("blocking:model_code_missing_in_en")
    if c_zh - c_my:
        flags.append("lead:numeric_token_differs_zh_my")
    if en and (c_zh - c_en):
        flags.append("lead:numeric_token_differs_zh_en")
    if CJK.search(my):
        flags.append("blocking:cjk_in_myanmar")
    if MYM.search(zh) or MYM.search(en):
        flags.append("blocking:myanmar_script_in_zh_or_en")
    if en and CJK.search(en):
        flags.append("blocking:cjk_in_english")
    if en and en.strip() == zh.strip():
        flags.append("blocking:english_equals_chinese")
    if speaker_tags(zh) != speaker_tags(my) or (en and speaker_tags(zh) != speaker_tags(en)):
        flags.append("blocking:speaker_tag_mismatch")
    BK = {"{": "{}", "}": "{}", "[": "[]", "]": "[]", "【": "[]", "】": "[]"}
    b = lambda s: Counter(BK[ch] for ch in s if ch in BK)
    if b(zh) != b(my) or (en and b(zh) != b(en)):
        flags.append("blocking:bracket_placeholder_mismatch")
    lz, lm = zh.count("\n") + 1, my.count("\n") + 1
    if lz != lm:
        flags.append("blocking:line_count_mismatch")
    if zh != zh.strip() or my != my.strip():
        flags.append("blocking:edge_whitespace")
    if any(ord(c) < 32 and c not in "\n\t" for c in zh + my + en):
        flags.append("blocking:control_character")
    if any(c in zh + my + en for c in "\u200b\u200c\u200d\ufeff"):
        flags.append("blocking:zero_width_character")
    # leads
    if len(zh) >= 4 and not (ratio_band[0] <= len(my) / len(zh) <= ratio_band[1]):
        flags.append("lead:length_ratio_outlier")
    lat = len(LATIN.findall(my))
    if my and lat / len(my) > 0.3:
        flags.append("lead:high_latin_share_in_myanmar")
    if bool(NEG_ZH.search(zh)) != bool(NEG_MY.search(my)):
        flags.append("lead:negation_cue_asymmetry")
    if bool(KYAT.search(zh)) != bool(re.search("ကျပ်", my)):
        flags.append("lead:currency_cue_asymmetry")
    if en and len(zh) >= 4 and not (0.15 <= len(en) / len(zh) <= 8):
        flags.append("lead:en_length_ratio_outlier")
    tz = zh.rstrip()[-1:] in "。！？!?…"
    tm = my.rstrip()[-1:] in "။!?!?…။။"
    if tz != tm and o.get("ds") in ("mobile_v1_0_2", "general_v2_6_3", "hard_v2", "hard_v4") and "\n" not in zh:
        flags.append("lead:final_punctuation_asymmetry")
    if "\n" in zh and o.get("ds") == "mobile_v1_0_2" and not speaker_tags(zh):
        flags.append("lead:multi_turn_untagged")
    return flags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=20261226)
    a = ap.parse_args()
    out = Path(a.out_dir)
    recs = [json.loads(l) for l in gzip.open(a.candidates, "rt", encoding="utf-8")]
    # length-ratio lead band is data-driven per dataset (Burmese writes vowel marks as characters)
    bands = {}
    for ds in {o["ds"] for o in recs}:
        rs = sorted(len(o["my"]) / len(o["zh"]) for o in recs if o["ds"] == ds and len(o["zh"]) >= 4)
        bands[ds] = (rs[int(0.005 * (len(rs) - 1))], rs[int(0.995 * (len(rs) - 1))])
    rows, per_flag, per_ds = [], Counter(), defaultdict(Counter)
    strata = defaultdict(list)
    for o in recs:
        f = audit(o, bands[o["ds"]])
        blocking = [x.split(":", 1)[1] for x in f if x.startswith("blocking:")]
        leads = [x.split(":", 1)[1] for x in f if x.startswith("lead:")]
        rows.append({"id": o["id"], "ds": o["ds"], "blocking": blocking, "leads": leads})
        for x in blocking:
            per_flag["blocking:" + x] += 1
        for x in leads:
            per_flag["lead:" + x] += 1
        if blocking:
            per_ds[o["ds"]]["records_with_blocking"] += 1
        per_ds[o["ds"]]["records"] += 1
        strata[(o["ds"], bool(leads), bool(blocking))].append(o["id"])
    with gzip.open(out / "quality_rules.jsonl.gz", "wt", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    # stratified sample: clean / lead-only strata; blocking records are reviewed separately in full
    rng = random.Random(a.seed)
    by_id = {o["id"]: o for o in recs}
    sample = []
    for ds, n in SAMPLE_PLAN.items():
        clean = strata.get((ds, False, False), [])
        risky = strata.get((ds, True, False), [])
        n_risk = min(len(risky), round(n * LEAD_RISK_SHARE))
        for i in rng.sample(clean, min(len(clean), n - n_risk)) + rng.sample(risky, n_risk):
            sample.append({"id": i, "ds": ds, "fam": by_id[i]["fam"], "direction": by_id[i]["dir"], "zh": by_id[i]["zh"], "my": by_id[i]["my"], "en": by_id[i]["en"],
                           "stratum": "lead" if by_id[i]["id"] in risky else "clean"})
    with open(out / "review_sample.jsonl", "w", encoding="utf-8") as fh:
        for s in sample:
            fh.write(json.dumps(s, ensure_ascii=False) + "\n")
    write_json(out / "rule_summary.json", {
        "label": "L05_DETERMINISTIC_QUALITY_RULES", "records": len(recs), "seed": a.seed,
        "flag_counts": dict(sorted(per_flag.items())), "per_dataset": {k: dict(v) for k, v in per_ds.items()},
        "length_ratio_bands_per_dataset_0_5_99_5_pct": {k: [round(v[0], 3), round(v[1], 3)] for k, v in bands.items()},
        "records_with_blocking": sum(1 for r in rows if r["blocking"]), "records_with_leads_only": sum(1 for r in rows if r["leads"] and not r["blocking"]),
        "records_clean": sum(1 for r in rows if not r["leads"] and not r["blocking"]),
        "sample_plan": SAMPLE_PLAN, "sample_size": len(sample),
        "note": "Rules are leads and structural gates only; they do not judge meaning. Blocking flags need a reviewer decision. "
                "Leads never block by themselves."})
    print(json.dumps({"flag_counts": dict(sorted(per_flag.items())), "records_with_blocking": sum(1 for r in rows if r["blocking"]),
                      "per_dataset": {k: v.get("records_with_blocking", 0) for k, v in per_ds.items()}, "sample": len(sample)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
