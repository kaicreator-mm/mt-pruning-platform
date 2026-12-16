"""Bounded full-prefix generation for an eligible L01 window.

This is intentionally not a Loop KV implementation. It is used only for a tiny semantic probe
after the teacher-forced diagnosis, so no unverified recurrent cache enters quality evidence.
"""
import time

import torch

import kv_generate


def window_logits(model, ids, adapter, layers, window, decode, *, recurrent,
                  theta=kv_generate.ROPE_THETA):
    """Next-token logits through the normal path or one extra visit of a two-block window."""
    packed = model.emb[torch.tensor(ids, device=model.emb.device)].contiguous()
    x = decode(packed, model.emb_kind).reshape(1, len(ids), -1)

    def forward(index, value):
        hook = None if adapter is None or index not in layers else lambda projected: adapter(index, projected)
        return kv_generate.prefill_block(model.blocks[index], value, hook, theta)[0]

    for index in range(window['end'] + 1):
        x = forward(index, x)
    if recurrent:
        for index in range(window['start'], window['end'] + 1):
            x = forward(index, x)
    for index in range(window['end'] + 1, len(model.blocks)):
        x = forward(index, x)
    return model.logits(model.norm(x[:, -1:]))


def greedy(model, prompt_ids, adapter, layers, window, decode, eos, cap, *, recurrent, check=None,
           theta=kv_generate.ROPE_THETA):
    """Greedy full-prefix generation with per-step top-2 margins and elapsed time."""
    new, margins = [], []
    started = time.monotonic()
    with torch.no_grad():
        for _ in range(cap):
            if check is not None:
                check()
            logits = window_logits(model, list(prompt_ids) + new, adapter, layers, window, decode,
                                   recurrent=recurrent, theta=theta)
            if not bool(torch.isfinite(logits).all()):
                raise RuntimeError('nonfinite Loop generation logits')
            leading = logits.float().topk(2, dim=-1).values[0, 0]
            margins.append(float(leading[0] - leading[1]))
            token = int(logits.argmax(-1))
            new.append(token)
            if token == eos:
                break
    return {'generated_ids': new, 'top2_margins': margins, 'prompt_tokens': len(prompt_ids),
            'eos': bool(new and new[-1] == eos), 'capped': len(new) == cap and (not new or new[-1] != eos),
            'seconds': time.monotonic() - started}
