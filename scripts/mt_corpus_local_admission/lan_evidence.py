"""Read-only evidence gatherer for L02 (run on LAN200). Prints identifiers and hashes only, never text."""
import gzip, hashlib, json, os, re, sys

C = os.path.expanduser("~/.cache/mt-pruning")


def sha(p, gz=False):
    h = hashlib.sha256()
    with (gzip.open(p, "rb") if gz else open(p, "rb")) as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def lines(p, gz=False):
    with (gzip.open(p, "rt", encoding="utf-8") if gz else open(p, encoding="utf-8")) as f:
        return [json.loads(l) for l in f if l.strip()]


# 1. V2.5 fit pool composition: fit ids are a subset of subset_25k ids; no v2.6 ids in any fit pool
q = f"{C}/r39-r2-v25-queue-20261223"
s25 = lines(f"{q}/subset_25k.jsonl.gz", True)
ids25 = {r["id"] for r in s25}
print("subset_25k rows", len(s25), "sha256(decompressed)", sha(f"{q}/subset_25k.jsonl.gz", True))
fit = lines(f"{q}/prepared/fit_tokens.jsonl")
fid = {r["id"] for r in fit}
print("v25 fit_tokens rows", len(fid), "ids_not_in_subset25k", len(fid - ids25), "id_prefixes", sorted({i.split("-")[0] + "/" + i.split("-")[1] for i in fid}))
tiers = {}
for t in ("5k", "10k", "25k"):
    p = f"{q}/subset_{t}.jsonl.gz"
    if os.path.exists(p):
        tiers[t] = {r["id"] for r in lines(p, True)}
print("tiers", {k: len(v) for k, v in tiers.items()}, "10k<=25k", tiers.get("10k", set()) <= ids25, "fit==union", fid == set().union(*tiers.values()) if len(tiers) == 3 else None)

# 2. every fit pool on the box: size, id namespace overlap with candidates' namespaces, and sha chain
pools = [f"{C}/r41-student-v1/jobs/c25/prepared/fit_tokens.jsonl", f"{C}/r41-student-v1/inputs/mobile/fit.jsonl",
         f"{C}/r39-r2-data-catalog-v1/tokens-v1/fit.jsonl", f"{C}/r39-r2-data-catalog-v1/tokens-v1/cal.jsonl",
         f"{C}/r39-r2-data-catalog-v1/tokens-v1/dev_probe.jsonl", f"{C}/r39-r2-data-catalog-v1/prepared-final-v1/fit_tokens.jsonl",
         f"{C}/r39-r2-7b-qlora-formal-20261224/prepared/train.jsonl"]
for p in pools:
    if not os.path.exists(p):
        print("MISSING", p); continue
    rs = lines(p)
    k = "id" if rs and "id" in rs[0] else None
    ns = sorted({re.sub(r"[-_]?\d[\dA-Za-z_]*$", "", str(r[k])).rsplit("-", 1)[0][:28] for r in rs[:5000]}) if k else "?"
    keys = sorted(rs[0].keys())
    textless = not any(x in rs[0] for x in ("source", "target", "reference", "prompt", "text"))
    print(os.path.relpath(p, C), "rows", len(rs), "keys", keys[:10], "token_only", textless, "namespaces", ns[:6], "in_v25_fit", len({r["id"] for r in rs} & fid) if k else None)
c25 = {r["id"] for r in lines(f"{C}/r41-student-v1/inputs/mobile/fit.jsonl")}
print("c25 ids in v25 fit", len(c25 & fid), "c25 source sha", sha(f"{C}/r41-student-v1/inputs/mobile/fit.jsonl"))
m = json.load(open(f"{C}/r39-r2-7b-qlora-formal-20261224/prepared/manifest.json"))
print("7B manifest source_sha256 == subset_25k decompressed sha:", m["source_sha256"] == sha(f"{q}/subset_25k.jsonl.gz", True), "fit_index==v25 tokens", m["fit_index_sha256"] == sha(f"{q}/prepared/fit_tokens.jsonl"))

# 3. completed-run receipts: which token file / pool each executed run consumed
import glob
done, part = [], []
for p in sorted(glob.glob(f"{C}/**/receipt.json", recursive=True)) + sorted(glob.glob(f"{C}/r41-student-v1/jobs/*/training.json")):
    try:
        r = json.load(open(p))
        r = r.get("receipt", r)
    except Exception:
        continue
    if r.get("tokens_sha256") and r.get("status"):
        (done if str(r["status"]).startswith("COMPLETE") else part).append((os.path.relpath(p, C), r["status"], r.get("steps"), r["tokens_sha256"][:12]))
v25tok = sha(f"{q}/prepared/fit_tokens.jsonl")[:12]
print("COMPLETE receipts", len(done), "non-complete", len(part))
for d in done:
    print("  ", d, "<= V2.5 fit_tokens" if d[3] == v25tok else "")
for d in part[:20]:
    print("  PARTIAL", d)
for p in sorted(glob.glob(f"{C}/r402-luna-v1/jobs/*/output/receipt.json")):
    r = json.load(open(p)); print("  r402", p.split("/")[-3], r.get("status"), r.get("steps"), str(r.get("tokens_sha256", ""))[:12])
for p in sorted(glob.glob(f"{C}/hij-18b-20261224/*/train/receipt.json")):
    r = json.load(open(p)); print("  hij", p.split("/")[-3], r.get("status"), r.get("steps"), str(r.get("tokens_sha256", ""))[:12])
