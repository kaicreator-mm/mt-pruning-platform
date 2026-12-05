"""I04: canonical semantic suffix contrast, not semantic equivalence classes.
Use the same correct CE training data in both arms. Contrast is a separate
source-weighted auxiliary term; do not use rejected strings as CE targets.
"""
import hashlib
import json
from pathlib import Path
import torch
import torch.nn.functional as F

PLAN_SHA = "ef9f6fdcb0a70f179aedf094fb857d7c5ba42c56f661de026143280a3b5961ff"
ANCHOR_SHA = "a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170"
DIRECTIONS = ("zh-my", "my-zh")
EOS = 120025

def read_pairs(plan_path, train_path):
    raw = Path(plan_path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != PLAN_SHA:
        raise ValueError("unrecognized contrast plan")
    plan = json.loads(raw)
    train = [json.loads(x) for x in Path(train_path).read_text().splitlines()]
    by_id = {r["id"]: r for r in train}
    if len(by_id) != len(train) or len(train) != 20:
        raise ValueError("unexpected I01 pilot cardinality")
    grouped = {}
    for r in plan["rows"]:
        g = grouped.setdefault(r["id"], {})
        if r["label"] in g or r["label"] not in ("correct", "contrast"):
            raise ValueError("invalid paired labels")
        g[r["label"]] = r
    pairs = []
    for id_, g in grouped.items():
        c, w = g["correct"], g["contrast"]
        t = by_id[id_]
        for k in ("direction", "source_sha256", "prompt"):
            if c[k] != w[k]:
                raise ValueError("nonmatched pair: " + k)
        if (t["source_sha256"] != c["source_sha256"] or
            t["direction"] != c["direction"]):
            raise ValueError("unbound train source")
        if t["input_ids"] != c["prompt"] + c["forced"]:
            raise ValueError("canonical correct differs from selected CE target")
        if not c["prompt"] or not c["forced"] or not w["forced"]:
            raise ValueError("empty path")
        if c["forced"][0] == w["forced"][0]:
            raise ValueError("not first-divergence prefix")
        for row in (c, w):
            seq = row["prompt"] + row["forced"]
            if len(seq) > 512 or seq[-1] != EOS or EOS in row["forced"][:-1]:
                raise ValueError("invalid length or EOS")
        pairs.append((c, w))
    if len(pairs) != 4 or any(sum(c["direction"] == d for c, _ in pairs) != 2 for d in DIRECTIONS):
        raise ValueError("unbalanced contrast pairs")
    return train, pairs

def suffix_score(model, row, device="cuda"):
    """Mean log probability from first divergence through EOS inclusive."""
    t = torch.tensor([row["prompt"] + row["forced"]], device=device)
    s = len(row["prompt"])
    z = model(t)
    # This is a canonical-path score, not a total probability of a meaning.
    return -F.cross_entropy(z[0, s-1:-1].float(), t[0, s:], reduction="mean")

def contrast_loss(correct_score, wrong_score):
    return F.softplus(wrong_score - correct_score)

def serial_pair_backward(model, correct, wrong, weight, device="cuda"):
    """Exact chain rule from two actual grad-enabled forwards; preserve
    pre-existing CE gradients. Keep one activation graph at a time and
    at most two cloned trainable-gradient sets (no repeated-forward assumption).
    """
    params = [p for p in model.parameters() if p.requires_grad]
    prior = [None if p.grad is None else p.grad.detach().clone() for p in params]
    def clear():
        for p in params:
            p.grad = None
    def one(row):
        clear()
        score = suffix_score(model, row, device)
        if not torch.isfinite(score):
            raise FloatingPointError("nonfinite path score")
        score.backward()
        value = score.detach()
        del score
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in params):
            raise FloatingPointError("nonfinite path gradient")
        return value
    c = one(correct)
    cg = [None if p.grad is None else p.grad.detach().clone() for p in params]
    w = one(wrong)
    v = contrast_loss(c, w)
    alpha = torch.sigmoid(w-c) * weight
    if not torch.isfinite(v) or not torch.isfinite(alpha):
        raise FloatingPointError("nonfinite contrast coefficient")
    # d softplus(w-c) = sigmoid(w-c) * (dw-dc)
    for p, base, good in zip(params, prior, cg):
        bad = p.grad
        if base is None and good is None and bad is None:
            continue
        g = torch.zeros_like(p) if base is None else base
        if good is not None:
            g.add_(good, alpha=-float(alpha))
        if bad is not None:
            g.add_(bad, alpha=float(alpha))
        if not torch.isfinite(g).all():
            raise FloatingPointError("nonfinite combined gradient")
        p.grad = g
    return {"correct":float(c),"wrong":float(w),"loss":float(v)}

def selftest():
    torch.manual_seed(19)
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.e = torch.nn.Embedding(13, 5)
            self.h = torch.nn.Linear(5, 13)
        def forward(self, t):
            return self.h(self.e(t).cumsum(1))
    c = {"prompt": [1,2,3], "forced": [4,5,6]}
    w = {"prompt": [1,2,3], "forced": [7,6]}
    m = Model()
    loss = contrast_loss(suffix_score(m,c,"cpu"),suffix_score(m,w,"cpu"))
    (0.125 * loss + 0.3 * suffix_score(m,c,"cpu")).backward()
    reference = [p.grad.clone() for p in m.parameters()]
    m.zero_grad(set_to_none=True)
    (0.3 * suffix_score(m,c,"cpu")).backward()
    serial_pair_backward(m,c,w,.125,"cpu")
    errors = [float((p.grad-g).abs().max()) for p,g in zip(m.parameters(),reference)]
    assert max(errors) < 2e-7, errors
    a=torch.tensor(-2.,requires_grad=True); b=torch.tensor(-1.,requires_grad=True)
    contrast_loss(a,b).backward()
    assert a.grad < 0 and b.grad > 0
    print(json.dumps({"synthetic_gradient_max_abs":max(errors),"gradient_sign":"PASS"}))

if __name__ == "__main__":
    selftest()
    import sys
    if len(sys.argv) == 3:
        train,pairs=read_pairs(sys.argv[1],sys.argv[2])
        print(json.dumps({"train":len(train),"pairs":len(pairs),"directions":{d:sum(c["direction"]==d for c,_ in pairs) for d in DIRECTIONS},"train_sha256":hashlib.sha256(Path(sys.argv[2]).read_bytes()).hexdigest()}))
