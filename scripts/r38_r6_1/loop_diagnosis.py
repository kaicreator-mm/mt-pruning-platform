"""R38-R6.1 L01 real recurrent-state diagnosis.

Two evidence-driven windows of length two, one extra visit, no training and no unqualified
Loop KV generation. Teacher hidden-state alignment is NOT_MEASURED: R5/R6 have no such cache.
"""
WINDOWS = (
    {'name': 'W15_16', 'start': 15, 'end': 16,
     'evidence': 'R38-R2 final-fit110 layer map L15-18; prior comparator region, now length two'},
    {'name': 'W30_31', 'start': 30, 'end': 31,
     'evidence': 'R38-R2 final-fit110 layer map L30-33; high my-zh prefill drift and L31 routing evidence'},
)
ARMS = ('BASE', 'R5')
EXTRA_VISITS = 1
LAYER_MAP = 'docs/research/r38-r2/a01/final-fit110-layer-map.json'
# Mechanical eligibility for a small L02 experiment, fixed before L01 runs. Teacher-forced
# signals select a research block only; they are not translation-quality evidence.
MIN_RECOVERIES = 2
MIN_MEAN_TARGET_LOGP_DELTA = 0.0
MIN_RELATIVE_DELTA = 0.01


def validate_windows(windows=WINDOWS):
    if len(windows) != 2:
        raise ValueError('exactly two evidence-driven windows')
    names = set()
    for window in windows:
        start, end = window['start'], window['end']
        if not 0 <= start < end < 48 or end - start + 1 != 2:
            raise ValueError('window geometry')
        if window['name'] in names:
            raise ValueError('duplicate window')
        names.add(window['name'])
    return True


def block_visits(window):
    """Normal 48 blocks plus a second window visit and the recurrent remainder."""
    normal = 48
    extra = 2 + (47 - window['end'])
    return {'normal': normal, 'extra': extra, 'total': normal + extra,
            'extra_fraction': extra / normal}


def position_metrics(h0, h1, h2, normal_logits, recurrent_logits, targets, start):
    """Per-response-position state, target and margin records (torch, no text)."""
    import torch
    import torch.nn.functional as F
    if not (h0.shape == h1.shape == h2.shape):
        raise ValueError('state geometry')
    states = [state[:, start - 1:-1].float() for state in (h0, h1, h2)]
    normal = normal_logits[:, start - 1:-1].float()
    recurrent = recurrent_logits[:, start - 1:-1].float()
    if states[0].shape[1] != targets.numel() or normal.shape != recurrent.shape:
        raise ValueError('response alignment')
    h0, h1, h2 = states
    delta = h2 - h1
    eps = 1e-8
    rms = lambda x: x.square().mean(-1).sqrt()  # noqa: E731
    target = targets.reshape(1, -1, 1)
    normal_target_logits = normal.gather(-1, target).squeeze(-1)
    recurrent_target_logits = recurrent.gather(-1, target).squeeze(-1)
    normal_other = normal.scatter(-1, target, float('-inf')).max(-1).values
    recurrent_other = recurrent.scatter(-1, target, float('-inf')).max(-1).values
    normal_margin = normal_target_logits - normal_other
    recurrent_margin = recurrent_target_logits - recurrent_other
    normal_logp = F.log_softmax(normal, dim=-1).gather(-1, target).squeeze(-1)
    recurrent_logp = F.log_softmax(recurrent, dim=-1).gather(-1, target).squeeze(-1)
    normal_top = normal.topk(2, dim=-1).values
    recurrent_top = recurrent.topk(2, dim=-1).values
    return {
        'h0_rms': rms(h0)[0], 'h1_rms': rms(h1)[0], 'h2_rms': rms(h2)[0],
        'delta_rms': rms(delta)[0],
        'relative_delta': (rms(delta) / (rms(h1) + eps))[0],
        'cosine_h1_h2': F.cosine_similarity(h1, h2, dim=-1)[0],
        'cosine_first_delta_second_delta': F.cosine_similarity(h1 - h0, delta, dim=-1)[0],
        'normal_target_logp': normal_logp[0], 'recurrent_target_logp': recurrent_logp[0],
        'target_logp_delta': (recurrent_logp - normal_logp)[0],
        'normal_target_margin': normal_margin[0], 'recurrent_target_margin': recurrent_margin[0],
        'target_margin_delta': (recurrent_margin - normal_margin)[0],
        'normal_top2_margin': (normal_top[..., 0] - normal_top[..., 1])[0],
        'recurrent_top2_margin': (recurrent_top[..., 0] - recurrent_top[..., 1])[0],
        'argmax_changed': (normal.argmax(-1) != recurrent.argmax(-1))[0],
    }


def mean(value):
    return float(value.float().mean()) if value is not None and value.numel() else None


def summarize_row(metrics, route_overlap=None):
    """One row/window/arm summary with only scalar values."""
    normal_margin = metrics['normal_target_margin']
    recurrent_margin = metrics['recurrent_target_margin']
    recoveries = int(((normal_margin < 0) & (recurrent_margin >= 0)).sum())
    harms = int(((normal_margin >= 0) & (recurrent_margin < 0)).sum())
    result = {
        'positions': int(normal_margin.numel()),
        'h0_rms_mean': mean(metrics['h0_rms']), 'h1_rms_mean': mean(metrics['h1_rms']),
        'h2_rms_mean': mean(metrics['h2_rms']), 'delta_rms_mean': mean(metrics['delta_rms']),
        'relative_delta_mean': mean(metrics['relative_delta']),
        'relative_delta_median': float(metrics['relative_delta'].median()),
        'cosine_h1_h2_mean': mean(metrics['cosine_h1_h2']),
        'cosine_first_delta_second_delta_mean': mean(metrics['cosine_first_delta_second_delta']),
        'normal_target_logp_mean': mean(metrics['normal_target_logp']),
        'recurrent_target_logp_mean': mean(metrics['recurrent_target_logp']),
        'target_logp_delta_mean': mean(metrics['target_logp_delta']),
        'normal_target_margin_mean': mean(metrics['normal_target_margin']),
        'recurrent_target_margin_mean': mean(metrics['recurrent_target_margin']),
        'target_margin_delta_mean': mean(metrics['target_margin_delta']),
        'normal_top2_margin_mean': mean(metrics['normal_top2_margin']),
        'recurrent_top2_margin_mean': mean(metrics['recurrent_top2_margin']),
        'argmax_changed_positions': int(metrics['argmax_changed'].sum()),
        'margin_recoveries': recoveries, 'margin_harms': harms,
        'target_logp_improved_positions': int((metrics['target_logp_delta'] > 0).sum()),
        'target_logp_worsened_positions': int((metrics['target_logp_delta'] < 0).sum()),
        'teacher_state_alignment': 'NOT_MEASURED_NO_TEACHER_HIDDEN_STATE_CACHE',
    }
    if route_overlap is not None:
        result['router_top8_overlap_mean'] = mean(route_overlap)
        result['router_changed_block_positions'] = int((route_overlap < 1).sum())
    return result


def aggregate(rows, key):
    groups = {}
    for row in rows:
        groups.setdefault(key(row), []).append(row)
    result = {}
    for name, subset in sorted(groups.items()):
        positions = sum(row['positions'] for row in subset)
        weighted = lambda field: sum(row[field] * row['positions'] for row in subset) / positions  # noqa: E731
        result[name] = {
            'rows': len(subset), 'positions': positions,
            'relative_delta_mean': weighted('relative_delta_mean'),
            'cosine_h1_h2_mean': weighted('cosine_h1_h2_mean'),
            'target_logp_delta_mean': weighted('target_logp_delta_mean'),
            'target_margin_delta_mean': weighted('target_margin_delta_mean'),
            'margin_recoveries': sum(row['margin_recoveries'] for row in subset),
            'margin_harms': sum(row['margin_harms'] for row in subset),
            'argmax_changed_positions': sum(row['argmax_changed_positions'] for row in subset),
            'teacher_state_alignment': 'NOT_MEASURED_NO_TEACHER_HIDDEN_STATE_CACHE'}
    return result


def l02_eligibility(summary):
    """Whether one window's aggregate teacher-forced evidence justifies a bounded L02."""
    return bool(summary['relative_delta_mean'] >= MIN_RELATIVE_DELTA
                and summary['target_logp_delta_mean'] > MIN_MEAN_TARGET_LOGP_DELTA
                and summary['margin_recoveries'] >= MIN_RECOVERIES
                and summary['margin_harms'] <= summary['margin_recoveries'])
