"""One fixed 0.5 LoRA-delta interpolation of the R39-R2 bidirectional adapter.

The original weights stay untouched. Only alpha changes, so standard LoRA
computes half the original update. All evaluations remain exploratory.
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fresh_dev_eval as dev  # noqa: E402


def half_config(original):
    expected = {"r": 16, "lora_alpha": 32, "lora_dropout": 0.0, "use_rslora": False,
                "use_dora": False, "bias": "none", "rank_pattern": {}, "alpha_pattern": {}}
    if any(original.get(k) != v for k, v in expected.items()):
        raise ValueError("unexpected LoRA configuration")
    if set(original["target_modules"]) != {"q_proj", "k_proj", "v_proj", "o_proj"}:
        raise ValueError("unexpected target modules")
    return dict(original, lora_alpha=16)


def verify_tensors(path):
    import torch
    from safetensors.torch import load_file

    torch.set_num_threads(1)
    tensors = load_file(str(path), device="cpu")
    a_keys = sorted(k for k in tensors if k.endswith(".lora_A.weight"))
    if not a_keys or len(tensors) != 2 * len(a_keys):
        raise ValueError("unexpected adapter tensors")
    nonzero = 0
    for key in a_keys:
        a = tensors[key].float()
        b = tensors[key.replace(".lora_A.weight", ".lora_B.weight")].float()
        if a.shape[0] != 16 or b.shape[1] != 16 or not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise ValueError("invalid adapter tensor")
        block = b[:2] @ a[:, :4]
        if not torch.equal(block * 1.0, (block * 2.0) * 0.5):
            raise ValueError("delta scaling check failed")
        nonzero += bool(torch.count_nonzero(block))
    if not nonzero:
        raise ValueError("all sampled deltas are zero")
    return {"modules": len(a_keys), "nonzero_sample_blocks": nonzero, "scale": 0.5}


def half_facts(directory):
    source = dev.adapter_facts("bidir")
    adapter = directory / "adapter"
    original = json.loads((Path(source["path"]) / "adapter_config.json").read_text())
    actual = json.loads((adapter / "adapter_config.json").read_text())
    if actual != half_config(original):
        raise ValueError("half adapter configuration changed")
    weights = dev.sha(adapter / "adapter_model.safetensors")
    if weights != source["files"]["adapter_model.safetensors"]:
        raise ValueError("half adapter weights changed")
    return {"path": str(adapter), "files": {"adapter_config.json": dev.sha(adapter / "adapter_config.json"),
                                          "adapter_model.safetensors": weights}}


def prepare(panel, directory):
    reg = dev.registration(panel)
    source = reg["adapters"]["bidir"]
    original = Path(source["path"])
    config = half_config(json.loads((original / "adapter_config.json").read_text()))
    directory.mkdir(mode=0o700, exist_ok=False)
    target = directory / "adapter"
    target.mkdir(mode=0o700)
    dev.write_new(target / "adapter_config.json", config)
    shutil.copyfile(original / "adapter_model.safetensors", target / "adapter_model.safetensors")
    proof = verify_tensors(target / "adapter_model.safetensors")
    reg["adapters"]["half"] = half_facts(directory)
    reg["shrink"] = {"factor": 0.5, "source": source, "tensor_check": proof,
                     "rule": "alpha/r changed from 2 to 1; original A and B unchanged",
                     "panels": ["reserved-v2-development", "historical-dev192"],
                     "selection": "one fixed coefficient; no sweep or release"}
    dev.write_new(directory / "registration.json", reg)
    print("REGISTERED", reg["code_commit"], proof, flush=True)


def checked(directory):
    reg = json.loads((directory / "registration.json").read_text())
    if reg["code_commit"] != dev.head() or reg["adapters"]["half"] != half_facts(directory):
        raise ValueError("registered code or adapter changed")
    model = Path(dev.hf.p01_budget.HF["hy-mt3-1.8b"]) / "model.safetensors"
    if dev.sha(model) != reg["model_sha256"]:
        raise ValueError("registered model changed")
    return reg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", type=Path, required=True)
    ap.add_argument("--directory", type=Path, required=True)
    ap.add_argument("--step", choices=("prepare", "fresh", "historical"), required=True)
    args = ap.parse_args()
    if args.step == "prepare":
        prepare(args.panel, args.directory)
        return
    reg = checked(args.directory)
    if args.step == "fresh":
        original_facts = dev.adapter_facts
        dev.adapter_facts = lambda arm: half_facts(args.directory) if arm == "half" else original_facts(arm)
        dev.run(args.panel, args.directory, "half")
    else:
        if dev.sha(dev.hf.common.RESULTS / "P01/budget.json") != reg["budget_sha256"]:
            raise ValueError("budget changed")
        dev.hf.run("hf18-fp16", args.directory / "historical-half",
                   adapter=reg["adapters"]["half"]["path"])


if __name__ == "__main__":
    main()
