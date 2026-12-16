"""R38-R6 B03: preference and contrastive-margin training, the training loop.

The loop is that of the B01 stage (stage2_driver.run_stage: a verified start that must
reproduce its own probe, AdamW with a warmup and a cosine at the reduced peak, a verified
checkpoint every `checkpoint_interval` updates, an explicit reload). What differs is the unit
of an update. A sample is one pair: a chosen row and, for the two contrastive arms, its
rejected twin. With nll the response cross-entropy of a translation (its mean negative
log-probability per token) and n its number of target tokens:

  ce      four chosen rows per update; the loss of a sample is nll(chosen)
  margin  two pairs per update;
            L = nll(chosen) + w * max(0, target - normalized_logP(chosen) + normalized_logP(rejected))
          the contrastive margin of the R5 task, where normalized_logP is -nll and the target
          is fixed per direction by the start model (margin_targets)
  dpo     two pairs per update; with logpi and logref the sums of token log-probabilities
          under the model and under the start model,
            L = -log sigmoid(beta * [(logpi(chosen) - logref(chosen))
                                     - (logpi(rejected) - logref(rejected))])
          the reference model is the start model, measured once by reference_pass.

Every arm spends 512 forward and backward passes. The caller supplies the panel, the
schedule, the frozen model and a guard; this module confers no data or promotion authority
and never replays a run.
"""
import hashlib
import math
import os
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent / 'b01', HERE.parents[1] / 'r38_r5' / 'b01', HERE.parents[1] / 'r38_r4' / 'l02'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import torch
import torch.nn.functional as F

from real_driver import (_adapter_identity, _gpu_memory, _verify_final_reload,
                         _weight_norm, write)
from response_ce import response_ce

import b01_driver
import pref_rows
import stage2_driver

LABEL = 'R38_R6_B03_PREFERENCE'
ARMS = pref_rows.ARMS
TERMS = ('translation', 'margin', 'preference')
BETA = 0.1             # the scale of the preference margin (the usual DPO value)
MARGIN_WEIGHT = 1.0    # the contrastive margin next to the cross-entropy
DIRECTIONS = b01_driver.DIRECTIONS
MAX_GRAD_NORM = b01_driver.MAX_GRAD_NORM
REFERENCE_STATUS = 'REFERENCE_PASS_COMPLETE'


def config(arm, targets=None):
    """The configuration of an arm: the B01 stage settings plus the numbers of its objective.
    The margin arm needs the targets measured under its start model."""
    if arm not in ARMS:
        raise ValueError('unknown arm: %s' % arm)
    base = dict(stage2_driver.STAGE)
    if arm == 'ce':
        return base
    if arm == 'dpo':
        return dict(base, beta=BETA)
    if (not isinstance(targets, dict) or sorted(targets) != sorted(DIRECTIONS)
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in targets.values())):
        raise ValueError('the margin arm needs a finite target per direction')
    return dict(base, margin_weight=MARGIN_WEIGHT, margin_target=dict(targets))


def margin_targets(records):
    """Per direction, the median gap of the pairs under the start model: the mean
    log-probability of the chosen translation minus that of its twin."""
    targets = {}
    for direction in DIRECTIONS:
        gaps = [record['gap'] for record in records if record['direction'] == direction]
        if not gaps:
            raise ValueError('no pair in ' + direction)
        targets[direction] = statistics.median(gaps)
    return targets


def summarize(records):
    """How the start model ranks chosen and rejected translations, per direction and category."""
    def part(rows):
        return {'pairs': len(rows),
                'mean_gap': sum(r['gap'] for r in rows) / len(rows) if rows else None,
                'prefers_chosen': sum(r['gap'] > 0 for r in rows),
                'prefers_chosen_in_sum': sum(r['gap_sum'] > 0 for r in rows)}
    summary = {'per_direction': {}, 'per_category': {}}
    for direction in DIRECTIONS:
        rows = [r for r in records if r['direction'] == direction]
        summary['per_direction'][direction] = dict(
            part(rows), by_category={'%s:%s' % (direction, category): part([r for r in rows if r['semantic_difference'] == category])
                                     for category in sorted({r['semantic_difference'] for r in rows})})
    for category in sorted({r['semantic_difference'] for r in records}):
        summary['per_category'][category] = part([r for r in records if r['semantic_difference'] == category])
    return summary


def reference_pass(panel, adapter, hidden, logits, *, guard, device, chunk=8):
    """The start model's mean log-probability of every chosen translation and of its twin,
    teacher-forced and without a gradient."""
    by_hash = {row['token_record_sha256']: row for row in panel['rows']['train']}
    records = []
    with torch.no_grad():
        for pair in panel['pairs']:
            guard()
            chosen, twin = by_hash[pair['chosen']], panel['rows']['rejected'][pair['chosen']]
            scores = {}
            for row in (chosen, twin):
                ids = torch.tensor(row['ids'], device=device, dtype=torch.long)
                scores[id(row)] = float(response_ce(hidden(adapter, ids, False), ids, row['start'], logits,
                                                    chunk=chunk, training=False))
            n_c, n_r = len(chosen['ids']) - chosen['start'], len(twin['ids']) - twin['start']
            records.append({
                'chosen': pair['chosen'], 'direction': pair['direction'],
                'semantic_difference': pair['semantic_difference'], 'error_severity': pair['error_severity'],
                'tokens': n_c, 'rejected_tokens': n_r,
                'logp_chosen': -scores[id(chosen)], 'logp_rejected': -scores[id(twin)],
                'gap': scores[id(twin)] - scores[id(chosen)],
                'gap_sum': scores[id(twin)] * n_r - scores[id(chosen)] * n_c})
    return {'status': REFERENCE_STATUS, 'pairs': records, 'margin_targets': margin_targets(records),
            'summary': summarize(records)}


def validate_reference(reference, panel, start_sha256):
    """The reference pass belongs to this panel and to this start model, and covers every pair."""
    if (reference.get('status') != REFERENCE_STATUS or reference.get('panel_sha256') is None
            or reference.get('start_checkpoint_sha256') != start_sha256
            or reference.get('by_chosen') is None):
        raise ValueError('the reference pass does not match the panel and the start')
    if sorted(reference['by_chosen']) != sorted(pair['chosen'] for pair in panel['pairs']):
        raise ValueError('the reference pass does not cover every pair')
    for pair in panel['pairs']:
        entry = reference['by_chosen'][pair['chosen']]
        if (entry['direction'] != pair['direction'] or entry['tokens'] != pair['chosen_tokens']
                or entry['rejected_tokens'] != pair['rejected_tokens']
                or any(type(entry[k]) not in (float, int) or not math.isfinite(entry[k])
                       for k in ('logp_chosen', 'logp_rejected'))):
            raise ValueError('a reference entry does not match its pair')
    if reference['margin_targets'] != margin_targets(list(reference['by_chosen'].values())):
        raise ValueError('the margin targets are not the medians of the reference gaps')


def pair_loss(nll_chosen, nll_rejected, lengths, entry, arm, settings, direction):
    """The loss of one pair and its parts as detached numbers (see the module docstring)."""
    n_c, n_r = lengths
    logp_chosen, logp_rejected = -nll_chosen, -nll_rejected
    gap = logp_chosen - logp_rejected
    if arm == 'margin':
        hinge = torch.clamp(settings['margin_target'][direction] - gap, min=0.0)
        loss = nll_chosen + settings['margin_weight'] * hinge
        return loss, {'translation': float(nll_chosen.detach()), 'margin': float(hinge.detach()),
                      'active': float(hinge.detach()) > 0, 'gap': float(gap.detach()),
                      'start_gap': entry['gap'],
                      'logp_chosen': float(logp_chosen.detach()), 'logp_rejected': float(logp_rejected.detach())}
    change = (n_c * logp_chosen - n_r * logp_rejected) - entry['gap_sum']
    loss = F.softplus(-settings['beta'] * change)
    return loss, {'preference': float(loss.detach()), 'active': float(change.detach()) < 0,
                  'gap': float(gap.detach()), 'start_gap': entry['gap'],
                  'gap_sum_change': float(change.detach()),
                  'logp_chosen': float(logp_chosen.detach()), 'logp_rejected': float(logp_rejected.detach())}


def run_preference(out, panel, adapter, hidden, logits, *, arm, schedule, start, guard,
                   frozen_identity, expected_frozen, eos, device='cpu', lr=0.0001,
                   weight_decay=0.01, source_commit, dataset_manifest_sha256, config, reference,
                   stop_after=None, resume=None):
    """`config['initial_optimizer_steps']` updates of arm `arm` from the checkpoint `start`
    describes ({'path', 'sha256', 'step', 'training_config_sha256', 'dataset_manifest_sha256',
    'stage_arm', 'source_commit'}), never replayed. `reference` is the pass of the start model
    over the panel, required for margin and DPO; plain CE passes None.

    `stop_after` ends this run at a verified checkpoint before the last update; `resume`
    ({'path', 'sha256', 'step', 'arm'}) continues the arm from such a checkpoint of an earlier
    segment. The schedule and the learning rate depend on the update index only, so the
    segments compose into the uninterrupted run."""
    if arm not in ARMS:
        raise ValueError('unknown arm: %s' % arm)
    pref_rows.validate_panel(panel)
    pref_rows.validate_schedule(schedule, panel, arm, config)
    if arm == 'margin' and config['margin_target'] != reference['margin_targets']:
        raise ValueError('the margin targets of the configuration are not those of the reference pass')
    steps = config['initial_optimizer_steps']
    every = config['checkpoint_interval']
    if steps % every or not source_commit or len(dataset_manifest_sha256) != 64:
        raise ValueError('preference config')
    stop_after = steps if stop_after is None else stop_after
    if type(stop_after) is not int or stop_after % every or not every <= stop_after <= steps:
        raise ValueError('stop after must be a checkpoint update')
    if resume is not None and (stop_after != steps or type(resume.get('step')) is not int
                               or resume['step'] % every
                               or not every <= resume['step'] - start['step'] < steps
                               or resume.get('arm') != arm):
        raise ValueError('a resumed segment runs from a checkpoint update to the end')
    last_update = stop_after
    dev = torch.device(device)
    if dev.type == 'cuda':
        if not torch.cuda.is_available():
            raise ValueError('CUDA unavailable')
        if dev.index is None:
            dev = torch.device('cuda', torch.cuda.current_device())
    if type(eos) is not int or eos < 0:
        raise ValueError('EOS')
    if arm != 'ce':
        if reference is None:
            raise ValueError('a pair objective needs the reference pass')
        if set(reference['by_chosen']) != {pair['chosen'] for _, _, pair in
                                           (sample for update in schedule for sample in update)}:
            raise ValueError('the reference pass does not cover the schedule')
    weights = len(schedule[0])

    def bound(module):
        # Rebind after every explicit swap of the adapter object (start load, reload).
        current = dict(module.named_parameters())
        if not current or any(not p.requires_grad or p.device != dev for p in current.values()):
            raise ValueError('adapter parameters/device')
        return current

    def check():
        guard()
        if frozen_identity() != expected_frozen:
            raise RuntimeError('frozen identity drift')

    digest = b01_driver.digest(config)
    out = Path(out)
    out.mkdir(mode=0o700, exist_ok=False)
    arm_dir = out / 'B01'
    arm_dir.mkdir(mode=0o700)
    run_started = time.monotonic()
    write(out / 'attempt.json', {
        'status': 'RESERVED_NO_REPLAY', 'scope': 'B03_DEVELOPMENT_ONLY', 'stage': LABEL, 'arm': arm,
        'source_commit': source_commit, 'dataset_manifest_sha256': dataset_manifest_sha256,
        'config': config, 'config_sha256': digest,
        'model_identity': expected_frozen, 'promotion_eligible': False,
        'start': dict(start, path=str(start['path'])), 'schedule': pref_rows.schedule_summary(schedule),
        'margin_targets': reference.get('margin_targets') if reference is not None else None,
        'segment': {'first_update': (resume['step'] - start['step'] + 1) if resume else 1,
                    'last_update': last_update, 'stop_after': stop_after},
        'resumed_from': dict(resume, path=str(resume['path'])) if resume else None})
    # The tensors of a row are built once and reused by every sample that holds the row.
    rows = {}
    for update in schedule:
        for chosen, twin, _ in update:
            rows[id(chosen)] = chosen
            if twin is not None:
                rows[id(twin)] = twin
    tensors = {key: torch.tensor(row['ids'], device=dev, dtype=torch.long) for key, row in rows.items()}
    phase, train_seconds = 'LOAD_START', 0.0
    totals, base_step, checkpoints, step_records = {}, 0, [], []
    try:
        check()
        if resume is None:
            adapter, optimizer, saved = stage2_driver.load_start(
                adapter, start['path'], expected_sha256=start['sha256'], expected_step=start['step'],
                stage1_config_sha256=start['training_config_sha256'],
                stage1_dataset_sha256=start['dataset_manifest_sha256'], source_commit=source_commit,
                model_identity=frozen_identity(), lr=lr, weight_decay=weight_decay,
                start_source_commit=start.get('source_commit'), start_stage_arm=start.get('stage_arm'))
        else:
            adapter, optimizer, saved = stage2_driver.load_start(
                adapter, resume['path'], expected_sha256=resume['sha256'],
                expected_step=resume['step'], stage1_config_sha256=start['training_config_sha256'],
                stage1_dataset_sha256=dataset_manifest_sha256, source_commit=source_commit,
                model_identity=frozen_identity(), lr=lr, weight_decay=weight_decay,
                stage_arm=arm, stage_config_sha256=digest)
        # A segment goes on where its checkpoint stopped; a start trains from its first update.
        base_step = start['step']
        first_update = saved.get('stage_updates', 0) + 1 if resume is not None else 1
        params = bound(adapter)
        phase = 'BEFORE_PROBE'
        # The loaded state must reproduce the checkpoint's own probe before any update.
        before = b01_driver.probe_rows(panel['rows']['probe'], adapter, hidden, logits, check, dev)
        write(arm_dir / 'probe-before.json', before)
        expected, actual = saved['validation_result']['after'], b01_driver.summarize_probe(before)
        if ((actual['rows'], actual['tokens']) != (expected['rows'], expected['tokens'])
                or any(abs(actual['directions'][d]['weighted_nll']
                           - expected['directions'][d]['weighted_nll']) > 1e-6 for d in DIRECTIONS)):
            raise RuntimeError('the start does not reproduce the checkpoint probe')
        totals, train_seconds = dict(saved['totals']), float(saved['train_seconds'])
        # The start's micro-steps were counted with its own samples per update; this run adds
        # its own.
        micro_steps_before = totals['micro_steps']
        phase = 'TRAIN'
        for update in range(first_update, last_update + 1):
            samples = schedule[update - 1]
            current_lr = stage2_driver.stage_learning_rate(
                update, lr, steps, config['warmup_steps'], config['learning_rate_multiplier'])
            for group in optimizer.param_groups:
                group['lr'] = current_lr
            optimizer.zero_grad(set_to_none=True)
            previous = {name: p.detach().clone() for name, p in params.items()}
            sample_losses, term_losses, measured, started = [], {}, [], time.monotonic()
            for chosen, twin, pair in samples:
                check()
                ids_chosen = tensors[id(chosen)]
                nll_chosen = response_ce(hidden(adapter, ids_chosen, True), ids_chosen, chosen['start'],
                                         logits, chunk=8, training=True)
                if twin is None:
                    loss, parts = nll_chosen, {'translation': float(nll_chosen.detach())}
                else:
                    ids_twin = tensors[id(twin)]
                    nll_twin = response_ce(hidden(adapter, ids_twin, True), ids_twin, twin['start'],
                                           logits, chunk=8, training=True)
                    loss, parts = pair_loss(
                        nll_chosen, nll_twin, (len(chosen['ids']) - chosen['start'],
                                               len(twin['ids']) - twin['start']),
                        reference['by_chosen'][pair['chosen']], arm, config, pair['direction'])
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError('nonfinite sample loss')
                (loss / weights).backward()
                sample_losses.append(float(loss.detach()))
                for name, value in parts.items():
                    if type(value) is float:
                        term_losses.setdefault(name, []).append(value)
                # The numbers of a pair are written with its sample: the gap under the model
                # and under the start, whether the loss was active.
                numbers = {k: v for k, v in parts.items() if k not in ('translation', 'margin', 'preference')}
                measured.append(dict(
                    {'token_record_sha256': chosen['token_record_sha256'], 'direction': chosen['direction'],
                     'pool': chosen['pool'], 'origin': chosen['origin'],
                     'terms': [name for name in TERMS if name in parts],
                     'tokens': len(chosen['ids']) - chosen['start'],
                     'sample_loss': float(loss.detach())},
                    **({'rejected_tokens': len(twin['ids']) - twin['start'],
                        'semantic_difference': pair['semantic_difference'],
                        'error_severity': pair['error_severity']} | numbers if twin is not None else {})))
            check()
            grad_norms = {}
            for name, parameter in params.items():
                if parameter.grad is None or not bool(torch.isfinite(parameter.grad).all()):
                    raise RuntimeError('missing/nonfinite gradient')
                grad_norms[name] = float(parameter.grad.detach().float().norm())
            gradient_norm = float(torch.nn.utils.clip_grad_norm_(list(params.values()), MAX_GRAD_NORM))
            if not math.isfinite(gradient_norm) or max(grad_norms.values()) <= 0:
                raise RuntimeError('ineffective gradient')
            optimizer.step()
            change_norms = {name: float((p.detach().float() - previous[name].float()).norm())
                            for name, p in params.items()}
            change_norm = math.sqrt(sum(value * value for value in change_norms.values()))
            if not math.isfinite(change_norm) or change_norm <= 0:
                raise RuntimeError('adapter did not change')
            if not any(change_norms[name] > 0 for name in change_norms if name.endswith('up.weight')):
                raise RuntimeError('no effective output projection update')
            if not all(bool(torch.isfinite(p).all()) for p in params.values()):
                raise RuntimeError('nonfinite adapter')
            optimizer.zero_grad(set_to_none=True)
            check()
            elapsed = time.monotonic() - started
            train_seconds += elapsed
            tokens = sum(m['tokens'] + m.get('rejected_tokens', 0) for m in measured)
            totals['optimizer_steps'] += 1
            totals['micro_steps'] += weights
            totals['supervised_tokens'] += tokens
            memory = _gpu_memory(dev)
            step = base_step + update
            pairs_of = [m for m in measured if 'rejected_tokens' in m]
            record = {
                'step': step, 'stage_update': update, 'global_step': step, 'micro_steps': weights,
                'learning_rate': current_lr, 'weight_decay': weight_decay,
                'train_loss': sum(sample_losses) / weights, 'micro_losses': sample_losses,
                'ce_loss': (sum(term_losses['translation']) / weights
                            if 'translation' in term_losses else 0.0),
                'margin_loss': (sum(term_losses['margin']) / weights if 'margin' in term_losses else 0.0),
                'preference_loss': (sum(term_losses['preference']) / weights
                                    if 'preference' in term_losses else 0.0),
                'kd_loss': 0.0, 'retention_loss': 0.0, 'semantic_loss': 0.0,
                'pairs_active': sum(m['active'] for m in pairs_of), 'pairs': len(pairs_of),
                'mean_gap': (sum(m['gap'] for m in pairs_of) / len(pairs_of)) if pairs_of else None,
                'mean_start_gap': (sum(m['start_gap'] for m in pairs_of) / len(pairs_of)) if pairs_of else None,
                'gradient_norm': gradient_norm,
                'gradient_norm_post_clip': min(gradient_norm, MAX_GRAD_NORM),
                'gradient_norms': grad_norms,
                'adapter_weight_norm': _weight_norm(params.values()),
                'adapter_change_norm': change_norm,
                'adapter_change_norms': change_norms,
                'train_tokens': tokens,
                'training_tokens_per_second': tokens / elapsed,
                'optimizer_step_seconds': elapsed,
                'direction_tokens': {direction: sum(m['tokens'] for m in measured
                                                    if m['direction'] == direction) for direction in DIRECTIONS},
                'micro_samples': measured,
                'gpu': memory, 'elapsed_seconds': elapsed,
                'gpu_memory_allocated': memory['allocated_bytes'],
                'gpu_memory_reserved': memory['reserved_bytes'],
                'model_identity': frozen_identity(), 'frozen_unchanged': True}
            write(arm_dir / ('%03d.result.json' % step), record)
            step_records.append(record)
            if update % every and update != last_update:
                continue
            phase = 'CHECKPOINT'
            after = b01_driver.probe_rows(panel['rows']['probe'], adapter, hidden, logits, check, dev)
            write(arm_dir / ('probe-%03d.json' % step), after)
            # The R5 start carries its own base probe; a later checkpoint carries that
            # probe onward under the stage's key.
            carried = saved['validation_result']
            validation = {'r5_base': carried['r5_base'] if 'r5_base' in carried else carried['base'],
                          'before': b01_driver.summarize_probe(before),
                          'after': b01_driver.summarize_probe(after)}
            checkpoint = arm_dir / ('%03d.pt' % step)
            adapter_identity = _adapter_identity(adapter)
            payload = {
                'arm': 'B01', 'stage_arm': arm, 'step': step, 'global_step': step,
                'optimizer_steps': step, 'stage_updates': update,
                'adapter': {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()},
                'optimizer': optimizer.state_dict(), 'cpu_rng': torch.get_rng_state(),
                'cuda_rng': torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
                'model_identity': frozen_identity(), 'adapter_identity': adapter_identity,
                'source_commit': source_commit, 'dataset_manifest_sha256': dataset_manifest_sha256,
                'training_config_sha256': digest,
                'stage1_training_config_sha256': saved['training_config_sha256'],
                'validation_result': validation,
                'totals': dict(totals), 'train_seconds': train_seconds,
                'started_from_step': base_step}
            with checkpoint.open('xb') as handle:
                torch.save(payload, handle)
                handle.flush()
                os.fsync(handle.fileno())
            checkpoint_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            adapter, optimizer, reload_record = _verify_final_reload(
                adapter, optimizer, checkpoint, step=step, arm='B01',
                lr=optimizer.param_groups[0]['lr'], weight_decay=weight_decay,
                model_identity=frozen_identity(), expected_frozen=expected_frozen,
                adapter_identity=adapter_identity, source_commit=source_commit,
                dataset_manifest_sha256=dataset_manifest_sha256, training_config_sha256=digest,
                checkpoint_sha256=checkpoint_sha)
            write(arm_dir / ('reload-%03d.json' % step), reload_record)
            params = bound(adapter)
            checkpoints.append({'step': step, 'path': checkpoint.name, 'sha256': checkpoint_sha,
                                'adapter_identity': adapter_identity, 'reload_verified': True,
                                'probe': validation['after']})
            phase = 'TRAIN'
        if (totals['optimizer_steps'] != base_step + last_update
                or totals['micro_steps'] != micro_steps_before + last_update * weights):
            raise RuntimeError('stage totals mismatch')
        complete = last_update == steps
        segment = {'first_update': first_update, 'last_update': last_update,
                   'stop_after': stop_after, 'complete_stage': complete}
        write(arm_dir / 'probe-after.json', after)
        write(arm_dir / 'reload.json', reload_record)
        write(arm_dir / 'checkpoints.json', {
            'recovery': 'EXPLICIT_CHECKPOINT_RELOAD_VERIFIED_NO_AUTOMATIC_RESUME',
            'checkpoints': checkpoints, 'segment': segment,
            'started_from': dict(start, path=str(start['path'])), 'validation_result': validation})
        result = {
            'status': 'DEVELOPMENT_TRAINING_TERMINAL' if complete else 'DEVELOPMENT_TRAINING_SEGMENT_END',
            'promotion_eligible': False, 'stage': LABEL, 'arm': arm, 'segment': segment,
            'resumed_from': dict(resume, path=str(resume['path'])) if resume else None,
            'totals': totals, 'train_seconds': train_seconds,
            'wall_seconds': time.monotonic() - run_started,
            'source_commit': source_commit, 'dataset_manifest_sha256': dataset_manifest_sha256,
            'config': config, 'stage_config_sha256': digest,
            'model_identity': expected_frozen, 'checkpoint_sha256': checkpoints[-1]['sha256'],
            'checkpoints': checkpoints, 'start_step': base_step, 'probe': validation,
            'steps': step_records, 'final_reload': reload_record,
            'schedule': pref_rows.schedule_summary(schedule)}
        write(out / 'terminal.json', result)
        return result
    except Exception as exc:
        write(out / 'terminal.json', {
            'status': 'FAILED_NO_REPLAY', 'phase': phase,
            'error_type': type(exc).__name__, 'error': str(exc), 'totals': totals,
            'promotion_eligible': False})
        raise
