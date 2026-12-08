"""D04 actual greedy free generation for one arm under the shared V100 lease."""
import hashlib
import json
import os
import pathlib
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request

CONTRACT_SHA256 = "9b291c931e6f64dc7b60af36da567f566b52e74e12c57ed40a2b4d81300428fc"
ARMS = ("fusion", "direct", "donor")
REQUESTS_PER_MODEL = 98


def sha(path):
    digest = hashlib.sha256()
    with pathlib.Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def load_json(path):
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def read_jsonl(path):
    return [json.loads(line) for line in pathlib.Path(path).read_text(encoding="utf-8").splitlines()] if pathlib.Path(path).exists() else []


def append_jsonl(path, value):
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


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
    assert state["project"] == "mt-pruning-platform" and state["batch"] == batch and state["kind"] == "gpu", state
    assert "/" + state["unit"] + ".service" in pathlib.Path("/proc/self/cgroup").read_text(), state["unit"]


def gpu_used():
    result = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True, timeout=10)
    value = result.stdout.strip()
    assert value.isdigit(), value
    return int(value)


def record_from_response(index, request, response, raw, arm, model_sha256):
    tokens = response["tokens"]
    return {
        "index": index,
        "id": request["id"],
        "role": request["role"],
        "direction": request["direction"],
        "repeat": request["repeat"],
        "arm": arm,
        "model_sha256": model_sha256,
        "request_sha256": request["request_sha256"],
        "response_sha256": sha_bytes(raw),
        "text": response["content"],
        "tokens": tokens,
        "tokens_sha256": sha_bytes(canonical(tokens)),
        "stop_type": response["stop_type"],
        "truncated": response["truncated"],
        "stopping_word": response["stopping_word"],
        "tokens_predicted": response["tokens_predicted"],
        "tokens_evaluated": response["tokens_evaluated"],
        "timings": response["timings"],
    }


def journal_records(out, requests, arm, model_sha256):
    """Validated journal lines in order; then adopt a persisted response whose journal line was lost.
    A torn or inconsistent journal is an error, never skipped."""
    journal = out / "runs.jsonl"
    done = []
    for line in read_jsonl(journal):
        record = line
        index = record["index"]
        assert index == len(done) < len(requests), index
        assert record["request_sha256"] == requests[index]["request_sha256"] and record["arm"] == arm and record["model_sha256"] == model_sha256, index
        raw = (out / f"request-{index:03d}" / "response.json").read_bytes()
        assert sha_bytes(raw) == record["response_sha256"], index
        rebuilt = {**record_from_response(index, requests[index], json.loads(raw), raw, arm, model_sha256), "wall_seconds": record["wall_seconds"], "adopted_after_interruption": record["adopted_after_interruption"]}
        assert rebuilt == record, index
        done.append(record)
    adopted = 0
    orphan = out / f"request-{len(done):03d}" / "response.json"
    if orphan.exists():
        # The server answered and the raw response was persisted before the process died.
        raw = orphan.read_bytes()
        record = {**record_from_response(len(done), requests[len(done)], json.loads(raw), raw, arm, model_sha256), "wall_seconds": None, "adopted_after_interruption": True}
        append_jsonl(journal, record)
        done.append(record)
        adopted = 1
    return done, adopted


def generate(work, arm, batch):
    lease(batch)
    started = time.monotonic()
    work = pathlib.Path(work)
    assert arm in ARMS
    preflight = load_json(work / "preflight-result.json")
    assert preflight["status"] == "PASS" and preflight["contract_sha256"] == CONTRACT_SHA256
    requests_path = work / "requests.jsonl"
    assert sha(requests_path) == preflight["requests_sha256"]
    requests = read_jsonl(requests_path)
    assert len(requests) == REQUESTS_PER_MODEL == preflight["requests_per_model"]
    assert [row["request_sha256"] for row in requests] == preflight["request_sha256_by_index"]
    model = preflight["models"][arm]
    model_path = pathlib.Path(model["path"])
    assert sha(model_path) == model["sha256"] and model_path.stat().st_size == model["bytes"]
    binary = pathlib.Path.home() / ".cache/mt-pruning/r28-flex/build/bin"
    assert {name: sha(binary / name) for name in preflight["native_runtime_hashes"]} == preflight["native_runtime_hashes"]
    out = work / arm
    out.mkdir(exist_ok=True)
    done, adopted = journal_records(out, requests, arm, model["sha256"])
    resumed_after, prior_sessions = len(done), read_jsonl(out / "sessions.jsonl")
    session = len(list(out.glob("props-*.json")))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = dict(os.environ, LD_LIBRARY_PATH=str(binary), CUDA_VISIBLE_DEVICES="0")
    command = [str(binary / "llama-server"), "-m", str(model_path), "--host", "127.0.0.1", "--port", str(port), "-c", "2048", "-b", "512"]
    peak, stop = [0], threading.Event()

    def watch():
        while not stop.is_set():
            try:
                peak[0] = max(peak[0], gpu_used())
            except Exception:
                pass
            stop.wait(0.5)

    with (out / "server.log").open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(f"\nR37D04_SESSION session={session} arm={arm} resumed_after={resumed_after} at={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
        handle.flush()
        process = subprocess.Popen(command, cwd=out, env=env, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
        try:
            deadline, props = time.monotonic() + 180, None
            while time.monotonic() < deadline and props is None:
                assert process.poll() is None, ("server exited", process.returncode, (out / "server.log").read_text()[-2000:])
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/props", timeout=2) as response:
                        assert response.status == 200
                        candidate = json.loads(response.read())
                    if isinstance(candidate, dict) and candidate:
                        props = candidate
                except Exception:
                    time.sleep(1)
            assert props is not None, "native /props readiness timeout"
            assert props["default_generation_settings"]["n_ctx"] == 2048 and props["total_slots"] == 1
            write_json(out / f"props-{session:03d}.json", props)
            for index in range(resumed_after, len(requests)):
                request = requests[index]
                body = canonical(request["request"])
                assert sha_bytes(body) == request["request_sha256"], index
                directory = out / f"request-{index:03d}"
                directory.mkdir(exist_ok=True)
                if (directory / "request.json").exists():
                    assert (directory / "request.json").read_bytes() == body, index
                else:
                    (directory / "request.json").write_bytes(body)
                began = time.monotonic()
                try:
                    with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/completion", data=body, headers={"Content-Type": "application/json"}), timeout=900) as response:
                        assert response.status == 200
                        raw = response.read()
                except Exception as error:
                    append_jsonl(out / "failures.jsonl", {"index": index, "time": time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), "error": repr(error)[:500], "model_sha256": model["sha256"]})
                    raise
                parsed = json.loads(raw)
                assert parsed["timings"]["prompt_n"] == len(request["request"]["prompt"]) and parsed["tokens_predicted"] == len(parsed["tokens"]), index
                (directory / "response.json").write_bytes(raw)
                append_jsonl(out / "runs.jsonl", {**record_from_response(index, request, parsed, raw, arm, model["sha256"]), "wall_seconds": time.monotonic() - began, "adopted_after_interruption": False})
            peak[0] = max(peak[0], gpu_used())
        finally:
            stop.set()
            watcher.join(timeout=10)
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=10)
    done, _ = journal_records(out, requests, arm, model["sha256"])
    append_jsonl(out / "sessions.jsonl", {"session": session, "requests_sent": len(done) - resumed_after, "resumed_after": resumed_after, "adopted": adopted, "wall_seconds": time.monotonic() - started, "vram_peak_mib": peak[0], "server_command": command})
    sessions = read_jsonl(out / "sessions.jsonl")
    failures = read_jsonl(out / "failures.jsonl")
    complete = {
        "schema": "R37.1-D04-GENERATION-RESULT-v1",
        "status": "NATIVE_GREEDY_RECORDS_COMPLETE_NOT_QUALITY",
        "arm": arm,
        "model_sha256": model["sha256"],
        "model_bytes": model["bytes"],
        "preflight_sha256": sha(work / "preflight-result.json"),
        "requests_sha256": sha(requests_path),
        "journal_sha256": sha(out / "runs.jsonl"),
        "requests": len(done),
        "unique_ids": len({row["id"] for row in done}),
        "repeats": sum(row["repeat"] for row in done),
        "generation_requests_sent": len(done) + len(failures),
        "completed_records_adopted_after_interruption": sum(row["adopted_after_interruption"] for row in done),
        "failed_attempts": len(failures),
        "interrupted_prior_sessions": len(prior_sessions) - sum(item["requests_sent"] + item["resumed_after"] == REQUESTS_PER_MODEL for item in prior_sessions),
        "sessions": len(sessions),
        "wall_seconds": sum(item["wall_seconds"] for item in sessions),
        "vram_peak_mib": max(item["vram_peak_mib"] for item in sessions),
        "server_log_sha256": sha(out / "server.log"),
        "server_internal_warmup": True,
        "limits": "Actual greedy free generation records only. No score, gate or quality result.",
    }
    assert complete["requests"] == REQUESTS_PER_MODEL and complete["unique_ids"] == 96 and complete["repeats"] == 2 and complete["vram_peak_mib"] <= 16384
    write_json(out / "complete.json", complete)
    print(json.dumps(complete, sort_keys=True), flush=True)


if __name__ == "__main__":
    generate(*sys.argv[1:4])
