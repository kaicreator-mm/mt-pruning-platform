"""R37.1 fit-only real preflight and matched resumable training on V100."""
import argparse
import collections
import hashlib
import importlib.util
import json
import math
import os
import pathlib
import sys
import time

CACHE = pathlib.Path.home() / ".cache/mt-pruning"
FUSION = CACHE / "r32-capability-recovery-v2/anchor-fusion-v1/k64-q4mp.gguf"
TEACHER = CACHE / "r30-fast-teacher-v1/k128-q4_k_m.gguf"
MASK = CACHE / "r28-mask-design/out/mask-robust64.json"
MODEL_SHA = "a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170"
TEACHER_SHA = "5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619"
MASK_SHA = "b215a0d2c00c75416999dbaf61d3dfb1af5a85bebd01d534c3ec550e3f2188c3"
CONTRACT_SHA = "9b291c931e6f64dc7b60af36da567f566b52e74e12c57ed40a2b4d81300428fc"
GENERATED_SHA = "a587a7fe1d89b3d8eafe2aeb872452c75b84cb3e6a9a47fc6987c8908c696ae6"
ALPHA = [0.5, 0.4375, 0.375, 0.3125, 0.25, 0.1875, 0.125, 0.0625, 0.0, 0.0, 0.0]


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def digest_tensor(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def load_json(path, expected=None):
    if expected is not None:
        assert sha(path) == expected, (path, expected)
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    return sha(path)


def write_json_replace(path, value):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)
    return sha(path)


def append_jsonl(path, value):
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_lease_bytes(raw):
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        assert raw.count(b'"mt_units":""""') == 1, raw[:512]
        state = json.loads(raw.replace(b'"mt_units":""""', b'"mt_units":""'))
        state["normalized_empty_mt_units"] = True
        return state


def lease(batch, kind="gpu"):
    state = parse_lease_bytes((pathlib.Path.home() / ".cache/v100-shared-lease/lease.json").read_bytes())
    assert state["project"] == "mt-pruning-platform" and state["batch"] == batch and state["kind"] == kind, state
    assert "/" + state["unit"] + ".service" in pathlib.Path("/proc/self/cgroup").read_text(), state["unit"]
    return state


def memory(torch):
    return {
        "allocated_mib": torch.cuda.memory_allocated() / 2**20,
        "reserved_mib": torch.cuda.memory_reserved() / 2**20,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
    }


class CountingDonor:
    """Instrument the unchanged D01 provider without altering its arithmetic."""
    def __init__(self, provider, np):
        self.provider = provider
        self.np = np
        self.forward_calls = 0
        self.expert_triple_loads = 0
        self.extra_expert_calls = 0
        self.max_extra_per_token = 0
        self.rows = []
        original_load = provider.load_expert
        def counted(index):
            self.expert_triple_loads += 1
            return original_load(index)
        provider.load_expert = counted

    def __call__(self, hidden):
        np = self.np
        x = np.asarray(hidden, dtype=np.float32)
        probabilities = 1 / (1 + np.exp(-np.clip(x @ self.provider.router.T, -80, 80)))
        ids = np.argsort(-(probabilities + self.provider.bias), axis=1, kind="stable")[:, :8]
        deleted = np.isin(ids, list(self.provider.kept), invert=True)
        per_token = deleted.sum(axis=1)
        assert int(per_token.max(initial=0)) <= 8
        output = self.provider(x)
        self.forward_calls += 1
        self.extra_expert_calls += int(per_token.sum())
        self.max_extra_per_token = max(self.max_extra_per_token, int(per_token.max(initial=0)))
        row = {
            "forward": self.forward_calls,
            "tokens": int(len(x)),
            "h_sha256": hashlib.sha256(x.tobytes()).hexdigest(),
            "donor_sha256": hashlib.sha256(output.tobytes()).hexdigest(),
            "donor_l2": float(np.linalg.norm(output)),
            "extra_expert_calls": int(per_token.sum()),
            "max_extra_per_token": int(per_token.max(initial=0)),
            "expert_triple_loads": self.expert_triple_loads,
        }
        assert np.isfinite(output).all()
        self.rows.append(row)
        return output


def make_model(inputs, torch, np, donor):
    operator = inputs.parent / "operator"
    sys.path.insert(0, str(operator))
    sys.path.insert(0, str(CACHE / "r28-flex/llama.cpp/gguf-py"))
    import gguf
    source = operator / ("i61_donor_model.py" if donor else "i61_gguf_model.py")
    if donor:
        assert sha(source) == GENERATED_SHA
    else:
        assert sha(source) == "a432080fcd56e76435f8d69edf62044aa75e618c39b15a5e42bfd1f83359dd35"
    module = load_module(source, "r37_donor_model" if donor else "r37_direct_model")
    reader = gguf.GGUFReader(FUSION)
    store = module.Store(reader.tensors)
    model = module.Model(store, adapt=True).eval()
    assert store.bytes == 11288874752 and len(store.used) == 766
    provider = None
    teacher_reader = None
    if donor:
        from detached_donor import open_teacher_layer
        mask = load_json(MASK, MASK_SHA)
        mask = mask.get("kept") or mask
        teacher_reader = gguf.GGUFReader(TEACHER)
        provider = CountingDonor(open_teacher_layer(teacher_reader, mask, teacher_sha256=TEACHER_SHA, verified_sha256=TEACHER_SHA), np)
    return model, reader, teacher_reader, provider


def mapping_and_targets(model, cache):
    import torch
    mapping_module = load_module(cache / "r30-k64-distill-v2/merge-v3.py", "r37_mapping")
    pairs = mapping_module.pairs()
    assert len(pairs) == 336
    modules = dict(model.named_modules())
    targets = {}
    for item in pairs:
        weight = modules[item["key"]].weight
        assert weight.dtype == torch.float16 and not weight.requires_grad
        targets[item["gg"]] = digest_tensor(weight)
    assert len(targets) == 336
    return pairs, targets


def parameters_and_buffers(model):
    import torch
    params = {name: value for name, value in model.named_parameters() if value.requires_grad}
    assert len(params) == 672 and sum(value.numel() for value in params.values()) == 10076160
    buffers = {name: (value, value._version) for name, value in model.named_buffers()}
    assert len(buffers) == 766 and all(not value.requires_grad for value, _ in buffers.values())
    return params, buffers


def forward_loss(model, row, torch, functional, provider=None, alpha=0.0):
    ids = torch.tensor([row["input_ids"]], device="cuda")
    start = row["response_start"]
    kwargs = {"donor": provider, "alpha": alpha} if provider is not None else {}
    hidden = model.hidden(ids, grad=True, **kwargs)[:, start - 1:-1]
    logits = model.logits(hidden)
    loss = functional.cross_entropy(logits.reshape(-1, 120832), ids[:, start:].reshape(-1))
    assert torch.isfinite(loss).item()
    return ids, hidden, logits, loss


def optimizer_equal(left, right, torch):
    if isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            optimizer_equal(left[key], right[key], torch)
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            optimizer_equal(a, b, torch)
    elif torch.is_tensor(left):
        assert torch.equal(left.detach().cpu(), right.detach().cpu())
    else:
        assert left == right


def preflight(inputs, work, batch):
    lease(batch)
    import numpy as np
    import torch
    import torch.nn.functional as functional
    events_path = work / "preflight-events.ndjson"
    assert not events_path.exists()
    torch.set_num_threads(4)
    torch.manual_seed(127)
    torch.cuda.manual_seed_all(127)
    assert torch.cuda.get_device_capability() == (7, 0)
    torch.cuda.reset_peak_memory_stats()
    assert sha(FUSION) == MODEL_SHA and sha(TEACHER) == TEACHER_SHA
    plan_path = work / "fit-plan.json"
    plan = load_json(plan_path)
    assert plan["common_contract_sha256"] == CONTRACT_SHA
    by_id = {row["id"]: row for row in plan["rows"]}
    small = min(plan["rows"], key=lambda row: row["tokens"])
    max_row = max(plan["rows"], key=lambda row: row["tokens"])
    assert small["tokens"] < max_row["tokens"] == 253
    started = time.monotonic()
    torch.manual_seed(127)
    torch.cuda.manual_seed_all(127)
    direct, reader, _, _ = make_model(inputs, torch, np, False)
    params, buffers = parameters_and_buffers(direct)
    pairs, target_hashes = mapping_and_targets(direct, CACHE)
    initial_hashes = {name: digest_tensor(value) for name, value in params.items()}
    _, _, direct_logits_gpu, loss = forward_loss(direct, small, torch, functional)
    direct_logits = direct_logits_gpu.detach().cpu()
    (loss * 0.1).backward()
    direct_grads = {name: value.grad.detach().cpu().clone() for name, value in params.items()}
    del direct, reader, params, buffers, loss
    torch.cuda.empty_cache()
    torch.manual_seed(127)
    torch.cuda.manual_seed_all(127)
    model, reader, teacher_reader, provider = make_model(inputs, torch, np, True)
    params, buffers = parameters_and_buffers(model)
    donor_initial_hashes = {name: digest_tensor(value) for name, value in params.items()}
    assert donor_initial_hashes == initial_hashes
    _, _, donor_zero_logits, loss = forward_loss(model, small, torch, functional, provider, 0.0)
    assert provider.forward_calls == 0
    assert torch.equal(donor_zero_logits.detach().cpu(), direct_logits)
    (loss * 0.1).backward()
    for name, value in params.items():
        assert torch.equal(value.grad.detach().cpu(), direct_grads[name]), name
    append_jsonl(events_path, {"event": "ALPHA_ZERO_PARITY_PASS", "provider_calls": 0, "logits": "torch.equal", "gradient_tensors": 672})
    del direct_grads, loss
    optimizer = torch.optim.AdamW(list(params.values()), lr=5e-5)
    optimizer.zero_grad(set_to_none=True)
    _, _, _, loss = forward_loss(model, small, torch, functional, provider, 0.5)
    assert provider.forward_calls > 0 and provider.rows[-1]["donor_l2"] > 0
    (loss * 0.1).backward()
    assert all(value.grad is not None and torch.isfinite(value.grad).all().item() for value in params.values())
    grad_norm = float(torch.nn.utils.clip_grad_norm_(list(params.values()), 1.0))
    assert math.isfinite(grad_norm) and grad_norm > 0
    before_update = provider.rows[-1]
    initial_adapters = {name: value.detach().cpu().clone() for name, value in params.items()}
    optimizer.step()
    torch.cuda.synchronize()
    changed = sum(not torch.equal(value.detach().cpu(), initial_adapters[name]) for name, value in params.items())
    assert changed > 0
    optimizer.zero_grad(set_to_none=True)
    _, _, _, loss = forward_loss(model, small, torch, functional, provider, 0.5)
    after_update = provider.rows[-1]
    assert after_update["h_sha256"] != before_update["h_sha256"]
    assert after_update["forward"] > before_update["forward"]
    append_jsonl(events_path, {"event": "CURRENT_STATE_RECOMPUTE_PASS", "before": before_update, "after": after_update, "changed_adapter_tensors": changed})
    checkpoint_path = work / "preflight-checkpoint.pt"
    torch.save({
        "schema": "R37.1-D03-PREFLIGHT-CHECKPOINT-v1",
        "adapters": {name: value.detach().cpu() for name, value in params.items()},
        "optimizer": optimizer.state_dict(),
        "plan_sha256": sha(plan_path),
        "alpha": 0.5,
        "h_sha256": after_update["h_sha256"],
        "donor_sha256": after_update["donor_sha256"],
    }, checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    for name, value in params.items():
        assert torch.equal(checkpoint["adapters"][name], value.detach().cpu())
    optimizer_equal(checkpoint["optimizer"], optimizer.state_dict(), torch)
    for name, value in params.items():
        value.data.copy_(checkpoint["adapters"][name].cuda())
    optimizer.load_state_dict(checkpoint["optimizer"])
    optimizer_equal(checkpoint["optimizer"], optimizer.state_dict(), torch)
    _, _, _, replay_loss = forward_loss(model, small, torch, functional, provider, 0.5)
    replay = provider.rows[-1]
    assert replay["h_sha256"] == after_update["h_sha256"] and replay["donor_sha256"] == after_update["donor_sha256"]
    assert torch.isfinite(replay_loss).item()
    append_jsonl(events_path, {"event": "CHECKPOINT_REPLAY_PASS", "checkpoint_sha256": sha(checkpoint_path), "h_sha256": replay["h_sha256"], "donor_sha256": replay["donor_sha256"]})
    optimizer.zero_grad(set_to_none=True)
    max_started = time.monotonic()
    _, _, _, max_loss = forward_loss(model, max_row, torch, functional, provider, 0.5)
    (max_loss * 0.1).backward()
    assert all(value.grad is not None and torch.isfinite(value.grad).all().item() for value in params.values())
    max_seconds = time.monotonic() - max_started
    peak = memory(torch)
    append_jsonl(events_path, {"event": "MAX_LENGTH_MEASURED", "id": max_row["id"], "tokens": 253, "seconds": max_seconds, "peak": peak})
    assert peak["peak_reserved_mib"] <= 16384, peak
    preflight_seconds = time.monotonic() - started
    estimated_seconds = preflight_seconds + 2 * max_seconds * (21157 / 253) * 1.25
    result = {
        "schema": "R37.1-D03-PREFLIGHT-v1",
        "status": "PASS",
        "plan_sha256": sha(plan_path),
        "contract_sha256": CONTRACT_SHA,
        "model_sha256": MODEL_SHA,
        "teacher_sha256": TEACHER_SHA,
        "mask_sha256": MASK_SHA,
        "generated_donor_source_sha256": GENERATED_SHA,
        "initial_hashes": initial_hashes,
        "target_hashes": target_hashes,
        "frozen_hashes": {name: digest_tensor(value) for name, (value, _) in buffers.items()},
        "alpha_zero": {"provider_calls": 0, "gradient_parity": "torch.equal 672/672", "output_parity": "torch.equal logits"},
        "donor": {"nonzero_l2": before_update["donor_l2"], "current_h_changed": True, "recomputed_forward": after_update["forward"], "checkpoint_replay_identity": True, "extra_expert_calls": provider.extra_expert_calls, "max_extra_per_token": provider.max_extra_per_token, "expert_triple_loads": provider.expert_triple_loads},
        "gradient": {"norm": grad_norm, "finite_tensors": 672, "changed_tensors": changed},
        "max_length": {"id": max_row["id"], "tokens": 253, "seconds": max_seconds, "peak": peak},
        "small_length": {"id": small["id"], "tokens": small["tokens"]},
        "checkpoint_sha256": sha(checkpoint_path),
        "preflight_seconds": preflight_seconds,
        "estimated_total_gpu_seconds_with_25pct_margin": estimated_seconds,
        "estimated_total_gpu_minutes": estimated_seconds / 60,
        "estimated_export_cpu_minutes": 30,
        "provider_rows": provider.rows,
        "technical_repairs": 0,
        "limits": "Fit-only real preflight, not full training or quality. Budget is a measured conservative projection, not a guarantee. No evaluation data consumed."
    }
    assert estimated_seconds <= 240 * 60, estimated_seconds / 60
    write_json(work / "preflight-result.json", result)
    write_json(work / "preflight-initial-hashes.json", initial_hashes)
    print(json.dumps({"status": "PASS", "max_seconds": max_seconds, "peak": peak, "estimated_gpu_minutes": result["estimated_total_gpu_minutes"], "checkpoint_sha256": result["checkpoint_sha256"]}, sort_keys=True), flush=True)
    del model, reader, teacher_reader


def save_checkpoint(path, step, arm, params, optimizer, initial_adapters, initial_hashes, target_hashes, frozen_hashes, plan_sha, donor_accounting):
    temporary = path.with_suffix(".tmp")
    torch = __import__("torch")
    torch.save({
        "schema": "R37.1-D03-TRAIN-CHECKPOINT-v1",
        "step": step,
        "arm": arm,
        "adapters": {name: value.detach().cpu() for name, value in params.items()},
        "initial_adapters": initial_adapters,
        "optimizer": optimizer.state_dict(),
        "initial_hashes": initial_hashes,
        "target_hashes": target_hashes,
        "frozen_hashes": frozen_hashes,
        "plan_sha256": plan_sha,
        "donor_accounting": donor_accounting,
    }, temporary)
    temporary.replace(path)
    return sha(path)


def train_arm(inputs, work, arm, start, updates, batch):
    lease(batch)
    import numpy as np
    import torch
    import torch.nn.functional as functional
    assert arm in ("direct", "donor") and 0 <= start < 11 and 1 <= updates <= 11 - start
    preflight = load_json(work / "preflight-result.json")
    assert preflight["status"] == "PASS" and preflight["plan_sha256"] == sha(work / "fit-plan.json")
    plan = load_json(work / "fit-plan.json")
    by_id = {row["id"]: row for row in plan["rows"]}
    output = work / arm
    output.mkdir(exist_ok=True)
    events = output / "events.ndjson"
    steps_path = output / "steps.jsonl"
    torch.set_num_threads(4)
    torch.manual_seed(127)
    torch.cuda.manual_seed_all(127)
    assert torch.cuda.get_device_capability() == (7, 0)
    torch.cuda.reset_peak_memory_stats()
    process_started = time.monotonic()
    model, reader, teacher_reader, provider = make_model(inputs, torch, np, arm == "donor")
    params, buffers = parameters_and_buffers(model)
    _, target_hashes = mapping_and_targets(direct=model, cache=CACHE)
    assert target_hashes == preflight["target_hashes"]
    frozen_hashes = {name: digest_tensor(value) for name, (value, _) in buffers.items()}
    assert frozen_hashes == preflight["frozen_hashes"]
    plan_sha = sha(work / "fit-plan.json")
    optimizer = torch.optim.AdamW(list(params.values()), lr=5e-5)
    donor_accounting = {"forward_calls": 0, "extra_expert_calls": 0, "expert_triple_loads": 0, "donor_seconds": 0.0, "wall_seconds": 0.0, "rows": []}
    if start == 0:
        assert not steps_path.exists() and not events.exists()
        initial_hashes = {name: digest_tensor(value) for name, value in params.items()}
        assert initial_hashes == preflight["initial_hashes"]
        initial_adapters = {name: value.detach().cpu().clone() for name, value in params.items()}
        write_json(output / "runtime.json", {"status": "INITIALIZED", "arm": arm, "initial_hashes": initial_hashes, "target_hashes": target_hashes, "frozen_hashes": frozen_hashes, "plan_sha256": plan_sha})
        previous_wall = 0.0
    else:
        checkpoint_path = output / f"step-{start:06d}.pt"
        partial = load_json(output / "partial-result.json")
        assert partial["status"] == "PARTIAL" and partial["completed_updates"] == start and partial["arm"] == arm
        assert partial["plan_sha256"] == plan_sha and partial["preflight_sha256"] == sha(work / "preflight-result.json")
        assert partial["checkpoint_sha256"] == sha(checkpoint_path)
        assert partial["steps_sha256"] == sha(steps_path) and partial["events_sha256"] == sha(events)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        assert checkpoint["schema"] == "R37.1-D03-TRAIN-CHECKPOINT-v1" and checkpoint["step"] == start and checkpoint["arm"] == arm
        assert checkpoint["plan_sha256"] == plan_sha and checkpoint["initial_hashes"] == preflight["initial_hashes"]
        assert checkpoint["target_hashes"] == partial["target_hashes"] and checkpoint["frozen_hashes"] == partial["frozen_hashes"]
        for name, value in params.items():
            value.data.copy_(checkpoint["adapters"][name].cuda())
        optimizer.load_state_dict(checkpoint["optimizer"])
        optimizer_equal(checkpoint["optimizer"], optimizer.state_dict(), torch)
        initial_adapters = checkpoint["initial_adapters"]
        initial_hashes = checkpoint["initial_hashes"]
        donor_accounting = checkpoint["donor_accounting"]
        if provider is not None:
            provider.forward_calls = donor_accounting["forward_calls"]
            provider.extra_expert_calls = donor_accounting["extra_expert_calls"]
            provider.expert_triple_loads = donor_accounting["expert_triple_loads"]
            provider.rows = donor_accounting["rows"]
        previous_steps = [json.loads(line) for line in steps_path.read_text().splitlines()]
        assert [row["update"] for row in previous_steps] == list(range(1, start + 1))
        previous_wall = partial["wall_seconds"]
    for index in range(start, start + updates):
        schedule = plan["schedule"][index]
        alpha = 0.0 if arm == "direct" else schedule["donor_alpha"]
        assert schedule["direct_alpha"] == 0.0
        optimizer.zero_grad(set_to_none=True)
        all_grads = {name: torch.zeros_like(value) for name, value in params.items()}
        direction_grads = {direction: {name: torch.zeros_like(value) for name, value in params.items()} for direction in ("zh-my", "my-zh")}
        step = {"update": index + 1, "alpha": alpha, "rows": []}
        for row_id, weight in zip(schedule["ids"], schedule["weights"]):
            assert weight == 0.1
            row = by_id[row_id]
            donor_before = provider.extra_expert_calls if provider is not None else 0
            donor_started = time.monotonic()
            _, _, _, loss = forward_loss(model, row, torch, functional, provider, alpha)
            (loss * weight).backward()
            direction = row["direction"]
            for name, value in params.items():
                assert value.grad is not None and torch.isfinite(value.grad).all().item(), name
                all_grads[name].add_(value.grad)
                direction_grads[direction][name].add_(value.grad)
                value.grad = None
            donor_seconds = time.monotonic() - donor_started
            step["rows"].append({
                "id": row_id,
                "direction": direction,
                "prompt_tokens": row["response_start"],
                "target_tokens": row["response_tokens"],
                "sequence_tokens": row["tokens"],
                "weight": weight,
                "nll": float(loss.detach()),
                "donor_extra_expert_calls": (provider.extra_expert_calls - donor_before) if provider is not None else 0,
                "seconds": donor_seconds,
            })
            del loss
        for name, value in params.items():
            value.grad = all_grads[name]
        grad_norm = float(torch.nn.utils.clip_grad_norm_(list(params.values()), 1.0))
        assert math.isfinite(grad_norm) and grad_norm > 0
        step["grad_norm"] = grad_norm
        step["direction_grad_norms"] = {
            direction: float(torch.sqrt(sum(tensor.float().square().sum() for tensor in direction_grads[direction].values())))
            for direction in ("zh-my", "my-zh")
        }
        optimizer.step()
        torch.cuda.synchronize()
        assert all(value._version == version for value, version in buffers.values())
        step["peak"] = memory(torch)
        append_jsonl(steps_path, step)
        donor_accounting["wall_seconds"] = previous_wall + time.monotonic() - process_started
        donor_accounting["donor_seconds"] = donor_accounting.get("donor_seconds", 0.0) + sum(row["seconds"] for row in step["rows"])
        donor_accounting["peak_reserved_mib"] = max(donor_accounting.get("peak_reserved_mib", 0.0), step["peak"]["peak_reserved_mib"])
        donor_accounting["peak_allocated_mib"] = max(donor_accounting.get("peak_allocated_mib", 0.0), step["peak"]["peak_allocated_mib"])
        if provider is not None:
            donor_accounting.update({"forward_calls": provider.forward_calls, "extra_expert_calls": provider.extra_expert_calls, "expert_triple_loads": provider.expert_triple_loads, "seconds": donor_accounting["donor_seconds"], "rows": provider.rows})
        checkpoint_path = output / f"step-{index + 1:06d}.pt"
        checkpoint_sha = save_checkpoint(checkpoint_path, index + 1, arm, params, optimizer, initial_adapters, initial_hashes, target_hashes, frozen_hashes, plan_sha, donor_accounting)
        event = {"event": "UPDATE_COMPLETE", "arm": arm, "update": index + 1, "alpha": alpha, "grad_norm": grad_norm, "direction_grad_norms": step["direction_grad_norms"], "peak": step["peak"], "checkpoint_sha256": checkpoint_sha, "wall_seconds": donor_accounting["wall_seconds"], "donor_seconds": donor_accounting["donor_seconds"]}
        append_jsonl(events, event)
        if index + 1 < 11:
            write_json_replace(output / "partial-result.json", {
                "schema": "R37.1-D03-TRAIN-RESULT-v1",
                "status": "PARTIAL",
                "arm": arm,
                "completed_updates": index + 1,
                "plan_sha256": plan_sha,
                "preflight_sha256": sha(work / "preflight-result.json"),
                "initial_hashes": initial_hashes,
                "target_hashes": target_hashes,
                "frozen_hashes": frozen_hashes,
                "steps_sha256": sha(steps_path),
                "checkpoint_sha256": checkpoint_sha,
                "events_sha256": sha(events),
                "wall_seconds": donor_accounting["wall_seconds"],
                "donor_accounting": donor_accounting,
                "peak": {"peak_reserved_mib": donor_accounting.get("peak_reserved_mib", 0.0), "peak_allocated_mib": donor_accounting.get("peak_allocated_mib", 0.0)},
            })
        print(json.dumps(event, sort_keys=True), flush=True)
    final_step = start + updates
    donor_accounting["wall_seconds"] = previous_wall + time.monotonic() - process_started
    changed = sum(not torch.equal(value.detach().cpu(), initial_adapters[name]) for name, value in params.items())
    assert changed > 0
    assert frozen_hashes == {name: digest_tensor(value) for name, (value, _) in buffers.items()}
    result = {
        "schema": "R37.1-D03-TRAIN-RESULT-v1",
        "status": "COMPLETE" if final_step == 11 else "PARTIAL",
        "arm": arm,
        "completed_updates": final_step,
        "plan_sha256": plan_sha,
        "preflight_sha256": sha(work / "preflight-result.json"),
        "initial_hashes": initial_hashes,
        "target_hashes": target_hashes,
        "frozen_hashes": frozen_hashes,
        "steps_sha256": sha(steps_path),
        "checkpoint_sha256": sha(output / f"step-{final_step:06d}.pt"),
        "changed_adapter_tensors": changed,
        "peak": {"peak_reserved_mib": donor_accounting.get("peak_reserved_mib", memory(torch)["peak_reserved_mib"]), "peak_allocated_mib": donor_accounting.get("peak_allocated_mib", memory(torch)["peak_allocated_mib"])},
        "wall_seconds": donor_accounting["wall_seconds"],
        "donor_accounting": donor_accounting,
        "events_sha256": sha(events),
        "limits": "Actual fit-only matched training, not export or quality. No evaluation data consumed."
    }
    write_json_replace(output / ("result.json" if final_step == 11 else "partial-result.json"), result)
    print(json.dumps({"status": result["status"], "arm": arm, "updates": final_step, "changed": changed, "peak": result["peak"], "wall_seconds": result["wall_seconds"]}, sort_keys=True), flush=True)
    del model, reader, teacher_reader


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("preflight", "direct", "donor"))
    parser.add_argument("inputs", type=pathlib.Path)
    parser.add_argument("work", type=pathlib.Path)
    parser.add_argument("batch")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--updates", type=int, default=11)
    args = parser.parse_args()
    if args.mode == "preflight":
        preflight(args.inputs, args.work, args.batch)
    else:
        train_arm(args.inputs, args.work, args.mode, args.start, args.updates, args.batch)


if __name__ == "__main__":
    main()
