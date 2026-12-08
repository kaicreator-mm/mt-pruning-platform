"""Verify physical GGUF native load without any generation request."""
import hashlib
import json
import os
import pathlib
import signal
import socket
import subprocess
import sys
import time
import urllib.request

CACHE = pathlib.Path.home() / ".cache/mt-pruning"
BIN = CACHE / "r28-flex/build/bin"
# The frozen student is the only authority for the expert-bank geometry; nothing is hard-coded from memory.
ANCHOR = CACHE / "r32-capability-recovery-v2/anchor-fusion-v1/k64-q4mp.gguf"
ANCHOR_SHA256 = "a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170"
ARCHITECTURE = {"block_count": 48, "expert_count": 64, "expert_used_count": 8}

RUNTIME_HASHES = {
    "llama-server": "5cb0f99a3dd420ef804ce570c76a2e47226497a66f49ec6a3a123753577855cf",
    "libllama.so": "8871ebda57ce6089c71c381579e0062a1c49e9bb2cdf0fd6dfd0cc6616a95110",
    "libggml.so": "04394e0d8c41c345ba0e2df493fcd8d8bd19acf42cfba334b781e6ad51a81072",
    "libggml-base.so": "f5f23cb9ffd543a2b2571c6a038bf9d279f0a2eb8d0b0008d2e210406dad87bd",
    "libggml-cpu.so": "cb4671be500c2c3d80a149f9b08d4334dc4e960e61dcfe669803576b2ff0231f",
    "libggml-cuda.so": "a6f737ab6b63d7bb608ddc38517b72fc480801f7fedecbe4d607c78f656e956e",
    "libllama-common.so": "577b2ac3228862d5901954a6f5df2c8cea2bc279baf58dacfdb3993e0db1c706",
    "libllama-server-impl.so": "70daf677dfc2238b9df2b841d1eb6fe541ee86634557b6887cf444fc680719de",
    "libmtmd.so": "177d487a4ecd885aa3d2048d275fef4c867e1073c89bffb07eae7ec914df9fed",
}


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    return sha(path)


def lease(batch):
    path = pathlib.Path.home() / ".cache/v100-shared-lease/lease.json"
    raw = path.read_bytes()
    try:
        state = json.loads(raw)
    except json.JSONDecodeError:
        assert raw.count(b'"mt_units":""""') == 1, raw[:512]
        state = json.loads(raw.replace(b'"mt_units":""""', b'"mt_units":""'))
        state["normalized_empty_mt_units"] = True
    assert state["project"] == "mt-pruning-platform" and state["batch"] == batch and state["kind"] == "gpu", state
    assert "/" + state["unit"] + ".service" in pathlib.Path("/proc/self/cgroup").read_text(), state["unit"]


def gpu_used():
    result = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True, timeout=10)
    value = result.stdout.strip()
    assert value.isdigit(), value
    return int(value)


def bank_shapes(tensors, anchor_tensors):
    """Every expert bank equals the frozen anchor's bank, with the experts on axis 0.
    Returns {operation: {shape: layers}} for the receipt."""
    assert len(tensors) == len(anchor_tensors) == 766 and set(tensors) == set(anchor_tensors)
    shapes = {}
    for layer in range(1, ARCHITECTURE["block_count"]):
        for operation in ("gate", "up", "down"):
            name = f"blk.{layer}.ffn_{operation}_exps.weight"
            shape = tuple(map(int, tensors[name].data.shape))
            assert shape == tuple(map(int, anchor_tensors[name].data.shape)), (layer, operation, shape)
            assert shape[0] == ARCHITECTURE["expert_count"], (layer, operation, shape)
            shapes.setdefault(operation, {}).setdefault(shape, 0)
            shapes[operation][shape] += 1
    return shapes


def architecture(reader):
    """MoE hyperparameters read from the GGUF metadata itself."""
    return {key: int(reader.fields["hy_v3." + key].contents()) for key in ARCHITECTURE}


def verify(work, arm, batch):
    lease(batch)
    started = time.monotonic()
    work = pathlib.Path(work)
    arm_dir = work / arm
    export = json.loads((arm_dir / "export-result.json").read_text())
    assert export["status"] == "PHYSICAL_EXPORT_PENDING_NATIVE_VERIFY" and export["arm"] == arm
    model = arm_dir / "k64-r37.gguf"
    assert sha(model) == export["output_sha256"] and model.stat().st_size == export["output_bytes"] == 11294002976
    assert sha(ANCHOR) == ANCHOR_SHA256 == export["anchor_sha256"]
    for name, expected in RUNTIME_HASHES.items():
        assert sha(BIN / name) == expected, name
    sys.path.insert(0, str(CACHE / "r28-flex/llama.cpp/gguf-py"))
    import gguf
    reader, anchor_reader = gguf.GGUFReader(model), gguf.GGUFReader(ANCHOR)
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    banks = bank_shapes(tensors, {tensor.name: tensor for tensor in anchor_reader.tensors})
    architecture_actual = architecture(reader)
    assert architecture_actual == architecture(anchor_reader) == ARCHITECTURE
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    log = arm_dir / "native-server.log"
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = str(BIN)
    env["CUDA_VISIBLE_DEVICES"] = "0"
    command = [str(BIN / "llama-server"), "-m", str(model), "--host", "127.0.0.1", "--port", str(port), "-c", "2048", "-b", "512", "--no-warmup"]
    peak = 0
    props = None
    with log.open("x", encoding="utf-8", newline="\n") as handle:
        process = subprocess.Popen(command, cwd=arm_dir, env=env, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            deadline = time.monotonic() + 120
            while time.monotonic() < deadline:
                assert process.poll() is None, ("server exited", process.returncode, log.read_text())
                peak = max(peak, gpu_used())
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/props", timeout=2) as response:
                        assert response.status == 200
                        candidate = json.loads(response.read())
                    if isinstance(candidate, dict) and candidate:
                        props = candidate
                        break
                except Exception:
                    time.sleep(1)
            assert props is not None, "native /props readiness timeout"
            peak = max(peak, gpu_used())
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=10)
    result = {
        "schema": "R37.1-D03-NATIVE-VERIFY-v1",
        "status": "NATIVE_LOAD_PASS",
        "arm": arm,
        "export_result_sha256": sha(arm_dir / "export-result.json"),
        "model_sha256": export["output_sha256"],
        "model_bytes": model.stat().st_size,
        "native_runtime_hashes": RUNTIME_HASHES,
        "props": props,
        "anchor_sha256": ANCHOR_SHA256,
        "gguf_architecture": architecture_actual,
        "expert_layers": ARCHITECTURE["block_count"] - 1,
        "experts_per_layer": architecture_actual["expert_count"],
        "logical_layers": architecture_actual["block_count"],
        "top_k": architecture_actual["expert_used_count"],
        "expert_bank_shapes": {operation: [{"shape": list(shape), "layers": count} for shape, count in sorted(shapes.items())] for operation, shapes in sorted(banks.items())},
        "peak_vram_mib": peak,
        "server_log_sha256": sha(log),
        "generation_requests": 0,
        "wall_seconds": time.monotonic() - started,
        "deployment_donor_dependency": False,
        "limits": "Native model load and /props only. No generation, D04 or quality claim."
    }
    assert peak <= 16384
    write_json(arm_dir / "native-result.json", result)
    print(json.dumps({"status": result["status"], "arm": arm, "peak_vram_mib": peak, "generation_requests": 0}, sort_keys=True), flush=True)


if __name__ == "__main__":
    verify(*sys.argv[1:4])
