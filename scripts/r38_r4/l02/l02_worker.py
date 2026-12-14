"""L02 four-arm bounded run entry. Binds the pinned W1 target model, the
matched arm schedule, the driver core, the generation evaluator, attribution
and a checkpoint manifest to the shared V100 lease queue.

Two phases: `controller` (outside the lease) checks status and starts the
bounded worker under v100_lease.sh; `worker` (inside the lease) runs the
chain via `chain()`. CPU mode uses an independent synthetic toy model so the
full chain is verifiable without the GPU. Synthetic inputs only: no fit data,
no corpus authority; the prior actual fit-binding refusal is not retried or
rerouted. Checkpoints are saved, never auto-recovered. No promotion authority.
"""
import argparse
import contextlib
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _name, _p in (('bridge', HERE.parents[1] / 'r32-recovery'), ('q00', HERE.parent / 'q00'),
                  ('eval_src', HERE), ('m02', HERE.parent / 'm02' / 'w1_memory')):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

MODEL = Path('/home/cc/.cache/mt-pruning/r32-capability-recovery-v2/anchor-fusion-v1/k64-q4mp.gguf')
MODEL_SHA256 = 'a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170'
GGUF_PY = Path('/home/cc/.cache/mt-pruning/r28-flex/llama.cpp/gguf-py')
QUANTS_SHA256 = 'f896726209ba8c91afd083dd87031c2d39dc4ef6a78e8a6c12763eeb8ed6ff84'
EOS = 120025
VOCAB = 120832
WIDTH = 2048
RANK = 4
LAYER = 23
LEASE = Path('/home/cc/audio-kg-full-two-r10/operator/research-r9/lease/v100_lease.sh')
LEASE_DIR = Path('/home/cc/.cache/v100-shared-lease')
WORKER_PY_GPU = Path('/home/cc/.cache/mt-pruning/r29-k64-qlora-feas-v1/venv/bin/python')
WORKER_PY_CPU = Path.home() / 'venvs/mt-pruning-cuda/bin/python'
PROJECT = 'mt-pruning-platform'
HOLDER = 'mt-r38r4-l02-local-integration'

PINS = {
    'driver': '707398c13d65577118ebd95bcf7466e4c0dd952c8d3df0e3364d3e4524658d91',
    'train_step': '0e804aa344479f10e9f5c93de19b0b860762bb530f238cb1a8b9f1f3826f787a',
    'response_ce': 'cc6991ad1bcfd87e4c9f1de38d15b15ce03f27af258fdbc162330eb9c68ae389',
    'matched_arms': 'ba55b2c1fed73340fb214466b42e609292795ef63877d20bf0c988f46797048a',
    'attribution': '3de1b873e7e0891ef8a22c9492796ca8b9a5d81773d3568d0abedf741957f208',
    'termination_screen': '3080452ece09b5984d9c4817a38676709807e38d11b4d8207e81e1938a637ac5',
    'quality': '11c367441c370f53ca7f58da64887bab66a04b048fdf3331fcc0b6364fb27939',
    'full_prefix_output': 'a6bccc188b8f256c615db51958ee0ba6ffa30cc8e05f53ae8bfb29ccebb2eef9',
    'output_adapter': '723d49fff6a634be044c2212153b436114d71b25f96b7d10aadd61091df7ced3',
    'i60': 'f36d237e38492f80fa64632998bc81aa0582f37cfb9e589c0f55fabfb28ba7c6',
    'i61': 'a432080fcd56e76435f8d69edf62044aa75e618c39b15a5e42bfd1f83359dd35',
}


def sha256_file(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def parse_legacy_json(raw):
    """The upstream status serializer double-quotes two known fields; same
    repair as the pinned live_entry.legacy_lease_json."""
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        for key in ('mt_units', 'mt_active_units'):
            bad = '"%s":%s' % (key, '"' * 4)
            if raw.count(bad) == 1:
                raw = raw.replace(bad, '"%s":%s' % (key, '"' * 2))
        raw = re.sub(r'("locks":)""([^"\\\r\n]*)""(?=,)', r'\1"\2"', raw, count=1)
        return json.loads(raw)


def assert_pins():
    import i60_gguf_linear
    import i61_gguf_model
    import matched_arms
    import output_adapter
    import full_prefix_output
    import attribution
    import termination_screen
    import driver
    import train_step
    import response_ce
    modules = {'driver': driver, 'train_step': train_step, 'response_ce': response_ce,
               'matched_arms': matched_arms, 'attribution': attribution,
               'termination_screen': termination_screen, 'full_prefix_output': full_prefix_output,
               'output_adapter': output_adapter, 'i60': i60_gguf_linear, 'i61': i61_gguf_model}
    for name, mod in modules.items():
        got = sha256_file(Path(mod.__file__))
        if got != PINS[name]:
            raise RuntimeError('pin drift: %s' % name)
    return modules


def synthetic_panel(vocab, seed):
    """Independent synthetic rows; no corpus, panel or fit identity is reused."""
    import random
    rng = random.Random(seed)
    directions = ('my-zh', 'zh-my')
    rows = {'train': [], 'probe': [], 'generation': []}
    seen_tokens, seen_groups = set(), set()
    for role, n in (('train', 12), ('probe', 4), ('generation', 2)):
        for i in range(n):
            d = directions[i % 2]
            while True:
                length = rng.randint(6, 24)
                start = rng.randint(1, length - 2)
                ids = [rng.randrange(vocab) for _ in range(length)]
                token = hashlib.sha256(json.dumps([d, ids, start], separators=(',', ':')).encode()).hexdigest()
                group = hashlib.sha256(('group:%d' % rng.randrange(2 ** 62)).encode()).hexdigest()
                if token not in seen_tokens and group not in seen_groups:
                    break
            seen_tokens.add(token)
            seen_groups.add(group)
            rows[role].append({'direction': d, 'ids': ids, 'start': start,
                               'token_record_sha256': token, 'group': group})
    return rows


def decode_synthetic(ids):
    """Deterministic synthetic-alphabet surface form (no real tokenizer binding)."""
    return ''.join(str(t % 10) if t % 2 == 0 else chr(97 + t % 26) for t in ids)


def score_row(row, new_ids):
    import l02_eval
    hyp = decode_synthetic(new_ids)
    ref = decode_synthetic(row['ids'][row['start']:])
    return l02_eval.score_texts(hyp, ref)


def lease_status():
    out = subprocess.run([str(LEASE), 'status'], capture_output=True, text=True, timeout=30)
    if out.returncode != 0:
        raise RuntimeError('lease status failed')
    state = parse_legacy_json(out.stdout.strip().splitlines()[0])
    return {'lease': state.get('lease'), 'locks_all_free': bool(state.get('locks_all_free')),
            'gpu_used_mib': state.get('gpu_used_mib')}


def lease_history():
    history = LEASE_DIR / 'history.ndjson'
    try:
        with history.open('rb') as f:
            stat = os.fstat(f.fileno())
            raw = f.read()
    except FileNotFoundError:
        return None, b''
    if raw and not raw.endswith(b'\n'):
        raise RuntimeError('incomplete lease history')
    return (stat.st_dev, stat.st_ino), raw


def batch_records(raw, batch):
    records = []
    for line in raw.splitlines():
        try:
            rec = parse_legacy_json(line.decode('utf-8'))
        except (ValueError, UnicodeError):
            continue
        if isinstance(rec, dict) and rec.get('batch') == batch:
            records.append(rec)
    return records


def fresh_release(batch, mode, before):
    identity, prefix = before
    current_identity, raw = lease_history()
    if (identity is not None and identity != current_identity) or not raw.startswith(prefix):
        return None
    records = batch_records(raw[len(prefix):], batch)
    if len(records) != 2:
        return None
    acquire, release = records
    for rec in records:
        if (rec.get('holder'), rec.get('project'), rec.get('kind')) != (HOLDER, PROJECT, mode):
            return None
    if (acquire.get('event') != 'acquire' or release.get('event') != 'release'
            or not acquire.get('unit') or acquire.get('unit') != release.get('unit')
            or release.get('rc') != 0 or release.get('result') != 'success'
            or release.get('tree_terminated') is not True):
        return None
    return release


def worker_terminal(run_dir, batch, mode):
    path = Path(run_dir) / 'worker_receipt.json'
    try:
        raw = path.read_bytes()
        rec = json.loads(raw)
        terminal = json.loads((Path(run_dir) / 'terminal.json').read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(rec, dict) or not isinstance(terminal, dict):
        return None
    if (rec.get('batch') != batch or rec.get('mode') != mode
            or rec.get('terminal_status') != 'DEVELOPMENT_TERMINAL'
            or terminal.get('status') != 'DEVELOPMENT_TERMINAL'
            or rec.get('promotion_eligible') is not False
            or rec.get('totals') != terminal.get('totals')
            or any(rec.get('totals', {}).get(k) != n for k, n in
                   [('update_attempts', 24), ('confirmed_updates', 24),
                    ('generation_attempts', 8), ('scored_generations', 8)])
            or rec.get('checkpoints') != 6):
        return None
    return hashlib.sha256(raw).hexdigest()


def write_receipt(path, receipt):
    # The initial exclusive reservation is retained on crash; replacement is
    # atomic and never creates a receipt inside the driver's run directory.
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('x', encoding='utf-8') as f:
        json.dump(receipt, f, sort_keys=True)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def guard_from_lease(batch):
    """Lease liveness: the state file must name this batch/holder and be unexpired."""
    import datetime

    def guard():
        state = LEASE_DIR / 'lease.json'
        if not state.is_file():
            raise RuntimeError('shared lease state missing')
        lease = parse_legacy_json(state.read_text())
        if lease.get('batch') != batch or lease.get('holder') != HOLDER:
            raise RuntimeError('shared lease held by another batch')
        deadline = datetime.datetime.fromisoformat(lease['deadline_utc'].replace('Z', '+00:00')).timestamp()
        if time.time() > deadline:
            raise RuntimeError('shared lease expired')
    return guard


def build_toy(seed=20261213):
    """Independent synthetic toy model: 48 distinct frozen buffer-only blocks."""
    import torch
    from torch.utils.checkpoint import checkpoint
    import matched_arms
    torch.manual_seed(seed)
    width, vocab, eos, layer = 8, 64, 0, 23

    class ToyBlock(torch.nn.Module):
        def __init__(self, s):
            super().__init__()
            g = torch.Generator().manual_seed(s)
            self.register_buffer('w1', torch.randn(width, width, generator=g) * 0.3)
            self.register_buffer('w2', torch.randn(width, width, generator=g) * 0.3)

        def forward(self, v, ad=None):
            o = torch.tanh(v @ self.w1)
            h = v + (ad(o) if ad is not None else o)
            return h + torch.tanh(h @ self.w2)

    blocks = [ToyBlock(1000 + i) for i in range(48)]
    g = torch.Generator().manual_seed(seed + 7)
    emb = torch.randn(vocab, width, generator=g) * 0.5
    head = torch.randn(vocab, width, generator=g) * 0.5

    def adapted_forward(block, z, adapter):
        return block(z, adapter)

    def hidden(arm, ad, ids, training):
        x = emb[ids].unsqueeze(0)
        active = arm in ('NONREPEAT_ADAPTER', 'REPEAT_ADAPTER')

        def replay(fn, value):
            return checkpoint(fn, value, use_reentrant=False) if training else fn(value)

        return matched_arms.execute(blocks, x, arm, layer, ad if active else None,
                                    adapted_forward=adapted_forward if active else None,
                                    replay=replay if training else None)

    def logits_fn(h):
        return h @ head.T

    def frozen_identity():
        parts = [int(emb[:4].to(torch.int64).sum()), int(head[:4].to(torch.int64).sum()),
                 int(blocks[layer].w1.to(torch.int64).sum())]
        return hashlib.sha256(json.dumps(parts).encode()).hexdigest()

    return {'hidden': hidden, 'logits': logits_fn, 'frozen_identity': frozen_identity,
            'eos': eos, 'vocab': vocab, 'device': 'cpu', 'name': 'toy'}


def build_target():
    """Pinned W1 target model binding through the i61 bridge (GPU)."""
    import torch
    if str(GGUF_PY) not in sys.path:
        sys.path.insert(0, str(GGUF_PY))
    import gguf
    import i60_gguf_linear
    import i61_gguf_model
    import matched_arms
    from i60_gguf_linear import decode
    if torch.cuda.get_device_capability() != (7, 0):
        raise RuntimeError('sm70 required')
    free, _total = torch.cuda.mem_get_info()
    if free < 14000 << 20:
        raise RuntimeError('insufficient gpu capacity')
    torch.manual_seed(20261213)
    torch.cuda.manual_seed_all(20261213)
    torch.set_num_threads(2)
    if sha256_file(MODEL) != MODEL_SHA256:
        raise RuntimeError('target model pin drift')
    reader_tensors = gguf.GGUFReader(str(MODEL)).tensors
    if len(reader_tensors) != 766:
        raise RuntimeError('tensor count')
    store = i61_gguf_model.Store(reader_tensors, device='cuda')
    model = i61_gguf_model.Model(store, adapt=False)
    if set(dict(model.named_parameters())) != set():
        raise RuntimeError('bridge model must be fully frozen')

    def rot(z, c, s):
        u, v = z.chunk(2, -1)
        return z * c + torch.cat((-v, u), -1) * s

    def hidden(arm, ad, ids, training):
        ctx = contextlib.nullcontext() if training else torch.no_grad()
        with ctx:
            packed = model.emb[ids.reshape(-1)].contiguous()
            x0 = decode(packed, model.emb_kind).reshape(1, -1, WIDTH)
            x = matched_arms.run_matched_arm(model.blocks, x0, arm, LAYER, ad, rot, training=training)
            return model.norm(x)

    def frozen_identity():
        with torch.no_grad():
            parts = [int(model.emb[:64].view(torch.int16).to(torch.int64).sum()),
                     int(model.head[:64].to(torch.int64).sum()),
                     int(model.norm.weight.view(torch.int32).to(torch.int64).sum()),
                     int(model.blocks[LAYER].o.weight[:16].view(torch.int16).to(torch.int64).sum()),
                     int(model.blocks[LAYER].mlp.gate.packed[0, :1024, :8].to(torch.int64).sum())]
        return hashlib.sha256(json.dumps(parts).encode()).hexdigest()

    return {'hidden': hidden, 'logits': model.logits, 'frozen_identity': frozen_identity,
            'eos': EOS, 'vocab': VOCAB, 'device': 'cuda', 'name': 'w1-target-a196d5a',
            'model': model}


def chain(binding, run_dir, *, guard, cap, lr, seed, frozen_identity=None):
    """One bounded four-arm chain: driver core + attribution + checkpoint manifest."""
    import json as _json
    from output_adapter import matched_pair
    import driver
    import attribution
    rows = synthetic_panel(binding['vocab'], seed)
    width = WIDTH if binding['device'] == 'cuda' else 8
    nonloop, loop = matched_pair(width, RANK, seed)
    adapters = {'NONREPEAT_ADAPTER': nonloop.to(binding['device']),
                'REPEAT_ADAPTER': loop.to(binding['device'])}
    expected = binding['frozen_identity']()
    identity_fn = frozen_identity or binding['frozen_identity']
    result = driver.run(Path(run_dir), rows, adapters, binding['hidden'], binding['logits'], score_row,
                        guard=guard, frozen_identity=identity_fn,
                        expected_frozen=expected, eos=binding['eos'], device=binding['device'],
                        lr=lr, cap=cap)
    arms = {arm: [_json.loads(p.read_text()) for p in sorted((Path(run_dir) / arm).glob('gen-*.result.json'))]
            for arm in ('BASE', 'BARE_REPEAT', 'NONREPEAT_ADAPTER', 'REPEAT_ADAPTER')}
    attr = attribution.analyze(arms)
    with (Path(run_dir) / 'attribution.json').open('x', encoding='utf-8') as f:
        _json.dump(attr, f, sort_keys=True, allow_nan=False)
        f.write('\n')
    manifest = [{'path': str(p.relative_to(run_dir)), 'sha256': sha256_file(p)}
                for p in sorted(Path(run_dir).rglob('*.pt'))]
    with (Path(run_dir) / 'checkpoints.json').open('x', encoding='utf-8') as f:
        _json.dump({'checkpoints': manifest, 'recovery': 'SAVED_NOT_AUTOMATIC'}, f, sort_keys=True)
        f.write('\n')
    return result, attr, manifest


def worker(args):
    import torch
    import l02_eval  # imported so the receipt's pin set covers the evaluator used by score_row
    assert l02_eval.CHAR_ORDER == 6
    assert_pins()
    t0 = time.monotonic()
    run_dir = Path(args.run_dir)
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    mode = args.mode
    guard = guard_from_lease(args.batch) if mode == 'gpu' else (lambda: None)
    guard()
    binding = build_target() if mode == 'gpu' else build_toy()
    guard()
    result, attr, manifest = chain(binding, run_dir, guard=guard, cap=args.cap, lr=args.lr, seed=args.seed)
    rec = {'batch': args.batch, 'mode': mode, 'binding': binding['name'], 'model_sha256': MODEL_SHA256 if mode == 'gpu' else None,
           'eos': binding['eos'], 'cap': args.cap, 'lr': args.lr, 'seed': args.seed,
           'totals': result['totals'], 'terminal_status': result['status'],
           'attribution_directions': {d: attr['directions'][d] for d in attr['directions']},
           'promotion_eligible': False, 'checkpoints': len(manifest),
           'pins': sorted(PINS), 'worker_wall_s': round(time.monotonic() - t0, 1)}
    if mode == 'gpu':
        rec['memory'] = {'allocated_peak_mib': torch.cuda.max_memory_allocated() >> 20,
                         'reserved_peak_mib': torch.cuda.max_memory_reserved() >> 20}
        del binding
        torch.cuda.empty_cache()
        free2, _ = torch.cuda.mem_get_info()
        rec['gpu_free_mib_after_free'] = free2 >> 20
    with (run_dir / 'worker_receipt.json').open('x', encoding='utf-8') as f:
        json.dump(rec, f, sort_keys=True, allow_nan=False)
        f.write('\n')
    print(json.dumps(rec, sort_keys=True), flush=True)
    return 0


def controller(args):
    run_dir = Path(args.run_dir).resolve()
    out = Path(args.out).resolve() if args.out else run_dir.with_name(run_dir.name + '.chain_receipt.json')
    claim = run_dir.with_name(run_dir.name + '.controller_claim')
    tmp = out.with_name(out.name + '.tmp')
    if (out == run_dir or run_dir in out.parents or out in run_dir.parents
            or out == claim or tmp == claim or tmp == run_dir):
        raise SystemExit('receipt path conflicts with run or claim')
    if any(p.exists() or p.is_symlink() for p in (run_dir, claim, out, tmp)):
        raise SystemExit('run or receipt identity exists; no replay')
    status = lease_status()
    if args.mode == 'gpu' and status['gpu_used_mib'] != 0 and not args.allow_busy:
        raise SystemExit('gpu busy or unknown; complete CPU work first, do not preempt')
    before = lease_history()
    if batch_records(before[1], args.batch):
        raise SystemExit('batch identity exists; no replay')
    claim.parent.mkdir(parents=True, exist_ok=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    receipt = {'label': 'MT_PRUNING_R38_R4_L02_FINAL_LOCAL_INTEGRATION',
               'batch': args.batch, 'mode': args.mode, 'status': 'CONTROLLER_RESERVED'}
    # Exclusive reservation before launching the lease, including custom out.
    with claim.open('x', encoding='utf-8') as f:
        f.write(args.batch + '\n')
    with out.open('x', encoding='utf-8') as f:
        json.dump(receipt, f, sort_keys=True)
        f.write('\n')
    worker_py = WORKER_PY_GPU if args.mode == 'gpu' else WORKER_PY_CPU
    cmd = [str(LEASE), 'run', '--holder', HOLDER, '--project', PROJECT, '--batch', args.batch,
           '--kind', 'gpu' if args.mode == 'gpu' else 'cpu', '--max-minutes', str(args.max_minutes),
           '--unit', args.batch, '--hold-akg-lock', '--',
           '/usr/bin/timeout', '--signal=TERM', '--kill-after=10s', '%ds' % args.timeout_s,
           str(worker_py), '-B', str(Path(__file__).resolve()), 'worker',
           '--run-dir', str(run_dir), '--mode', args.mode, '--batch', args.batch,
           '--cap', str(args.cap), '--lr', str(args.lr), '--seed', str(args.seed)]
    try:
        rc = subprocess.run(cmd).returncode
        release = fresh_release(args.batch, args.mode, before)
        worker_sha = worker_terminal(run_dir, args.batch, args.mode)
        complete = rc == 0 and release is not None and worker_sha is not None
        receipt.update(return_code=rc, release=release, worker_receipt_sha256=worker_sha,
                       status='CHAIN_TERMINAL' if complete else 'CHAIN_FAILED_NO_REPLAY')
    except Exception as exc:
        complete, rc = False, 4
        receipt.update(return_code=rc, error=type(exc).__name__, status='CHAIN_FAILED_NO_REPLAY')
    write_receipt(out, receipt)
    print(json.dumps(receipt, sort_keys=True), flush=True)
    return 0 if complete else (rc or 4)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='phase', required=True)
    c = sub.add_parser('controller')
    c.add_argument('--run-dir', required=True)
    c.add_argument('--mode', default='gpu', choices=('gpu', 'cpu'))
    c.add_argument('--batch', default='r38-r4-l02-chain-integration-v1')
    c.add_argument('--cap', type=int, default=8)
    c.add_argument('--lr', type=float, default=0.001)
    c.add_argument('--seed', type=int, default=20261213)
    c.add_argument('--max-minutes', type=int, default=40)
    c.add_argument('--timeout-s', type=int, default=2300)
    c.add_argument('--allow-busy', action='store_true')
    c.add_argument('--out', default='')
    w = sub.add_parser('worker')
    w.add_argument('--run-dir', required=True)
    w.add_argument('--mode', required=True, choices=('gpu', 'cpu'))
    w.add_argument('--batch', default='r38-r4-l02-chain-integration-v1')
    w.add_argument('--cap', type=int, default=8)
    w.add_argument('--lr', type=float, default=0.001)
    w.add_argument('--seed', type=int, default=20261213)
    args = ap.parse_args()
    if args.phase == 'controller':
        raise SystemExit(controller(args))
    try:
        raise SystemExit(worker(args))
    except SystemExit:
        raise
    except Exception:
        import traceback
        tb = traceback.format_exc()
        try:
            Path(args.run_dir + '.worker_error.log').write_text(tb, encoding='utf-8')
        except OSError:
            pass
        print(tb, flush=True)
        raise SystemExit(4)


if __name__ == '__main__':
    main()
