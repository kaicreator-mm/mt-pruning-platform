#!/usr/bin/env python3
"""Tokenize provisional SFT candidates using the local Hy-MT3-1.8B tokenizer."""
import argparse
import collections
import hashlib
import json
import pathlib
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def prompt(direction, source):
    # Matches mtpruning.corpus.build_prompt for the two R39 directions.
    if direction == "zh-my":
        return "将以下文本翻译为 `缅甸语`，注意**只需要输出翻译后的结果，不要额外解释**：\n\n`" + source + "`"
    if direction == "my-zh":
        return "Translate the following text into `Chinese`. Note that you should **only output the translated result without any additional explanation**:\n\n`" + source + "`"
    raise ValueError(direction)


def encode(tokenizer, row):
    user = [{"role": "user", "content": prompt(row["direction"], row["source"])}]
    def render(messages, generate):
        ids = tokenizer.apply_chat_template(messages, add_generation_prompt=generate, tokenize=True)
        if not isinstance(ids, list):
            ids = ids["input_ids"]
        return list(ids)
    prefix = render(user, True)
    full = render(user + [{"role": "assistant", "content": row["target"]}], False)
    if full[:len(prefix)] != prefix:
        raise ValueError("prompt prefix mismatch: " + row["id"])
    tail = full[len(prefix):]
    eos = tokenizer.eos_token_id
    if eos is None or eos not in tail:
        raise ValueError("missing end token: " + row["id"])
    end = tail.index(eos) + 1
    return {"prompt_ids": prefix, "response_ids": tail[:end], "tail_ids": tail[end:]}


def main():
    parser = argparse.ArgumentParser()
    for name in ("screen", "tokenizer", "legacy-tokens", "output"):
        parser.add_argument("--" + name, required=True, type=pathlib.Path)
    parser.add_argument("--max-length", type=int, default=1024)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("Output exists")
    summary = json.loads((args.screen / "summary.json").read_text())
    for name in ("fit.jsonl", "cal.jsonl", "dev_probe.jsonl", "baseline_fit.jsonl"):
        if digest(args.screen / name) != summary["files"][name]:
            raise SystemExit("Input hash mismatch: " + name)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(args.tokenizer), local_files_only=True)
    historical = {}
    with args.legacy_tokens.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            historical[r["id"]] = r
    counts, lengths = collections.Counter(), collections.defaultdict(list)
    args.output.mkdir(parents=True)
    files = {}
    for split in ("fit", "cal", "dev_probe"):
        path = args.output / (split + ".jsonl")
        with (args.screen / (split + ".jsonl")).open(encoding="utf-8") as src, path.open("x", encoding="utf-8") as out:
            for line in src:
                r = json.loads(line)
                ids = encode(tok, r)
                if r["tier"] == "historical_sft":
                    old = historical.get(r["id"])
                    if old is None or any(ids[k] != old.get(k) for k in ("prompt_ids", "response_ids", "tail_ids")):
                        raise ValueError("historical token mismatch: " + r["id"])
                    counts["historical_exact_match"] += 1
                n = len(ids["prompt_ids"]) + len(ids["response_ids"])
                key = split + "|" + r["direction"]
                lengths[key].append(n)
                if n > args.max_length:
                    counts["over_length|" + key] += 1
                    continue
                counts["kept|" + key] += 1
                counts["supervised_tokens|" + key] += len(ids["response_ids"])
                entry = {"id": r["id"], "group": r["group"], "direction": r["direction"],
                         "tier": r["tier"], "split": split, **ids}
                out.write(json.dumps(entry, separators=(",", ":")) + "\n")
        files[path.name] = digest(path)
    stats = {}
    for key, values in sorted(lengths.items()):
        values.sort()
        stats[key] = {"rows_before_length_filter": len(values), "p50": values[len(values)//2],
                      "p90": values[min(len(values)-1, int(len(values)*0.9))], "max": values[-1]}
    result = {"schema": "r39-token-candidates-v1", "release_ready": False,
              "max_length": args.max_length, "counts": dict(sorted(counts.items())),
              "lengths": stats, "files": files, "screen_summary_sha256": digest(args.screen / "summary.json"),
              "legacy_tokens_sha256": digest(args.legacy_tokens),
              "tokenizer_files": {p.name: digest(p) for p in sorted(args.tokenizer.iterdir())
                                  if p.is_file() and p.name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "special_tokens_map.json")},
              "builder_sha256": digest(pathlib.Path(__file__))}
    (args.output / "summary.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()

