"""Export actual R37.1 trained adapters into the original physical GGUF layout."""
import collections
import hashlib
import importlib.util
import json
import math
import pathlib
import shutil
import sys
import time

CACHE = pathlib.Path.home() / ".cache/mt-pruning"
FUSION = CACHE / "r32-capability-recovery-v2/anchor-fusion-v1/k64-q4mp.gguf"
MODEL_SHA = "a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170"
ALPHA = [0.5, 0.4375, 0.375, 0.3125, 0.25, 0.1875, 0.125, 0.0625, 0.0, 0.0, 0.0]


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path, expected=None):
    if expected is not None:
        assert sha(path) == expected, (path, expected)
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    return sha(path)


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def preserve_zero_delta(weight, zero, updated, delta):
    import numpy as np
    assert weight.dtype == zero.dtype == updated.dtype == np.float16 and delta.dtype == np.float32
    assert weight.shape == zero.shape == updated.shape == delta.shape
    assert np.isfinite(weight).all() and np.isfinite(zero).all() and np.isfinite(updated).all() and np.isfinite(delta).all()
    mismatch = weight.view(np.uint16) != zero.view(np.uint16)
    assert np.all((weight.view(np.uint16)[mismatch] == 0x8000) & (zero.view(np.uint16)[mismatch] == 0)), "non-signed-zero no-op discrepancy"
    updated = np.array(updated, copy=True)
    mask = delta == 0
    updated.view(np.uint16)[mask] = weight.view(np.uint16)[mask]
    assert np.array_equal(updated.view(np.uint16)[mask], weight.view(np.uint16)[mask])
    return updated, int(mismatch.sum()), int(mask.sum())


def validate_steps(plan, terms, arm):
    by_id = {row["id"]: row for row in plan["rows"]}
    assert len(by_id) == 110 and len(terms) == len(plan["schedule"]) == 11
    used = []
    for index, (scheduled, actual) in enumerate(zip(plan["schedule"], terms)):
        assert actual["update"] == index + 1
        expected_alpha = 0.0 if arm == "direct" else scheduled["donor_alpha"]
        assert actual["alpha"] == expected_alpha
        assert scheduled["direct_alpha"] == 0.0
        assert [row["id"] for row in actual["rows"]] == scheduled["ids"]
        assert [row["weight"] for row in actual["rows"]] == scheduled["weights"] == [0.1] * 10
        assert math.isfinite(actual["grad_norm"]) and actual["grad_norm"] > 0
        assert set(actual["direction_grad_norms"]) == {"zh-my", "my-zh"}
        assert all(math.isfinite(value) and value >= 0 for value in actual["direction_grad_norms"].values())
        for row in actual["rows"]:
            source = by_id[row["id"]]
            assert row["direction"] == source["direction"]
            assert row["prompt_tokens"] == source["response_start"]
            assert row["target_tokens"] == source["response_tokens"]
            assert row["sequence_tokens"] == source["tokens"]
            assert math.isfinite(row["nll"])
            used.append(row["id"])
        assert collections.Counter(row["direction"] for row in actual["rows"]) == {"zh-my": 5, "my-zh": 5}
    assert len(used) == len(set(used)) == 110 and set(used) == set(by_id)
    if arm == "donor":
        assert [term["alpha"] for term in terms] == ALPHA
        assert all(term["alpha"] == 0.0 for term in terms[-3:])
    else:
        assert all(term["alpha"] == 0.0 for term in terms)


def export_arm(work, arm):
    import numpy as np
    import torch
    torch.set_num_threads(2)
    assert not torch.cuda.is_available()
    started = time.monotonic()
    work = pathlib.Path(work)
    assert arm in ("direct", "donor")
    preflight = load_json(work / "preflight-result.json")
    assert preflight["status"] == "PASS"
    arm_dir = work / arm
    result = load_json(arm_dir / "result.json")
    assert result["status"] == "COMPLETE" and result["completed_updates"] == 11 and result["arm"] == arm
    plan = load_json(work / "fit-plan.json", result["plan_sha256"])
    terms = [json.loads(line) for line in (arm_dir / "steps.jsonl").read_text().splitlines()]
    assert sha(arm_dir / "steps.jsonl") == result["steps_sha256"]
    validate_steps(plan, terms, arm)
    checkpoint_path = arm_dir / "step-000011.pt"
    assert sha(checkpoint_path) == result["checkpoint_sha256"]
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    assert checkpoint["schema"] == "R37.1-D03-TRAIN-CHECKPOINT-v1" and checkpoint["step"] == 11 and checkpoint["arm"] == arm
    adapters = checkpoint["adapters"]
    assert len(adapters) == 672 and set(adapters) == set(result["initial_hashes"])
    assert sum(value.numel() for value in adapters.values()) == 10076160
    assert all(value.dtype == torch.float32 and torch.isfinite(value).all().item() for value in adapters.values())
    assert sum(hashlib.sha256(value.contiguous().numpy().tobytes()).hexdigest() != result["initial_hashes"][name] for name, value in adapters.items()) == result["changed_adapter_tensors"] > 0
    optimizer = checkpoint["optimizer"]
    assert len(optimizer["state"]) == 672 and optimizer["param_groups"][0]["lr"] == 5e-5
    assert all(float(value["step"]) == 11 and torch.isfinite(value["exp_avg"]).all().item() and torch.isfinite(value["exp_avg_sq"]).all().item() for value in optimizer["state"].values())
    mapping = load_module(CACHE / "r30-k64-distill-v2/merge-v3.py", "r37_export_mapping").pairs()
    sys.path.insert(0, str(CACHE / "r28-flex/llama.cpp/gguf-py"))
    import gguf
    assert sha(FUSION) == MODEL_SHA
    reader = gguf.GGUFReader(FUSION)
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    assert len(mapping) == 336 and len(tensors) == 766
    assert set(adapters) == {item["key"] + suffix for item in mapping for suffix in (".A", ".B")}
    assert set(result["target_hashes"]) == {item["gg"] for item in mapping}
    assert shutil.disk_usage(arm_dir).free >= 20 * 2**30
    output = arm_dir / "k64-r37.gguf"
    assert not output.exists()
    digest = hashlib.sha256()
    source = hashlib.sha256()
    stats = []
    with FUSION.open("rb") as source_file, output.open("xb") as output_file:
        def copy(count):
            assert count >= 0
            while count:
                block = source_file.read(min(count, 8 << 20))
                assert block
                source.update(block)
                digest.update(block)
                output_file.write(block)
                count -= len(block)
        for item in sorted(mapping, key=lambda entry: tensors[entry["gg"]].data_offset):
            tensor = tensors[item["gg"]]
            weight = np.array(tensor.data, copy=True)
            assert weight.dtype == np.float16 and tensor.tensor_type == gguf.GGMLQuantizationType.F16
            raw = weight.tobytes()
            assert hashlib.sha256(raw).hexdigest() == result["target_hashes"][item["gg"]]
            a = adapters[item["key"] + ".A"]
            b = adapters[item["key"] + ".B"]
            assert tuple(weight.shape) == (b.shape[0], a.shape[1]) and a.shape[0] == b.shape[1] == 8
            base = torch.from_numpy(weight).float()
            zero = (base + torch.zeros_like(base)).to(torch.float16).numpy()
            assert np.array_equal(zero, weight)
            delta = (b.float() @ a.float()) * 2.0
            updated = (base + delta).to(torch.float16).numpy()
            updated, negative_zero, zero_delta = preserve_zero_delta(weight, zero, updated, delta.numpy())
            payload = updated.tobytes()
            assert len(payload) == len(raw) == tensor.n_bytes
            copy(int(tensor.data_offset) - source_file.tell())
            old = source_file.read(len(raw))
            assert old == raw
            source.update(old)
            output_file.write(payload)
            digest.update(payload)
            stats.append({"name": item["gg"], "offset": int(tensor.data_offset), "length": len(raw), "changed": int(np.count_nonzero(updated != weight)), "negative_zero_noop": negative_zero, "zero_delta_preserved": zero_delta, "sha256": hashlib.sha256(payload).hexdigest()})
        copy(FUSION.stat().st_size - source_file.tell())
    assert source.hexdigest() == MODEL_SHA and sha(output) == digest.hexdigest()
    assert output.stat().st_size == FUSION.stat().st_size == 11294002976
    output_tensors = {tensor.name: tensor for tensor in gguf.GGUFReader(output).tensors}
    assert set(output_tensors) == set(tensors)
    changed = {item["name"]: item for item in stats}
    untouched = 0
    for name, tensor in output_tensors.items():
        original = tensors[name]
        assert (tensor.tensor_type, tensor.data.shape, tensor.data_offset, tensor.n_bytes) == (original.tensor_type, original.data.shape, original.data_offset, original.n_bytes)
        payload_hash = hashlib.sha256(memoryview(tensor.data).cast("B")).hexdigest()
        if name in changed:
            assert payload_hash == changed[name]["sha256"]
        else:
            assert payload_hash == hashlib.sha256(memoryview(original.data).cast("B")).hexdigest()
            untouched += 1
    assert untouched == 430 and sum(item["changed"] for item in stats) > 0 and sha(FUSION) == MODEL_SHA
    export = {
        "schema": "R37.1-D03-PHYSICAL-EXPORT-v1",
        "status": "PHYSICAL_EXPORT_PENDING_NATIVE_VERIFY",
        "arm": arm,
        "training_result_sha256": sha(arm_dir / "result.json"),
        "checkpoint_sha256": result["checkpoint_sha256"],
        "anchor_sha256": MODEL_SHA,
        "output_sha256": digest.hexdigest(),
        "output_bytes": output.stat().st_size,
        "wall_seconds": time.monotonic() - started,
        "targets": 336,
        "untouched": 430,
        "changed_elements": sum(item["changed"] for item in stats),
        "negative_zero_noop": sum(item["negative_zero_noop"] for item in stats),
        "zero_delta_preserved": sum(item["zero_delta_preserved"] for item in stats),
        "stats": stats,
        "limits": "Actual physical GGUF, not adapter-only. Native runtime verification remains. No quality claim."
    }
    write_json(arm_dir / "export-result.json", export)
    print(json.dumps({key: value for key, value in export.items() if key != "stats"}, sort_keys=True), flush=True)


if __name__ == "__main__":
    export_arm(*sys.argv[1:3])
