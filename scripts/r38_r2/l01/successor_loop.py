"""Bounded V4 controller loop, injected backend; no executable dispatch entry.

Backend must bind authority and exact frozen plan, use original resource gates,
create the request root (import 66 without reallocating), run the original
worker and independently reconcile private/external release receipts. The
caller owns the canonical root and controller lock. CPU fixture coverage is not
actual admission or a complete source adapter.
"""
import json
import math
from successor_boundary import (Boundary, canonical, digest, require,
    REQUEST_CAP, DECISION_CAP, QUANTUM, WALL_CAP, DEADLINE, INHERITED_WALL)


def run_remaining(journal, plan, *, plan_pin, backend, elapsed, now):
    """No retry or reopen. Return complete counters only after final reconcile."""
    require(journal.state == Boundary() and not journal.poisoned, 'fresh successor')
    raw = canonical(plan)
    require(digest(raw) == plan_pin, 'frozen canonical plan drift')
    rows = json.loads(raw)['rows']
    require([r['index'] for r in rows] == list(range(1, REQUEST_CAP+1)), 'panel order')
    for row in rows[65:]:
        start = 0
        require(row['lease_groups'], 'empty groups')
        for group in row['lease_groups']:
            n = group['segments']
            end = group['end_decision_exclusive']
            require(type(n) is int and n > 0 and group['start_decision'] == start
                    and end == start+n*QUANTUM <= DECISION_CAP, 'group partition')
            start = end
        require(start == DECISION_CAP, 'incomplete request partition')

    def time_check(*, reserve):
        e, t = elapsed(), now()
        require(type(e) in (int,float) and math.isfinite(e) and INHERITED_WALL <= e
                and e+(11100 if reserve else 0) <= WALL_CAP
                and type(t) in (int,float) and math.isfinite(t) and 0 < t
                and t+(11100 if reserve else 0) <= DEADLINE, 'remaining wall/deadline')
        return e,t

    def gate(row, gi):
        require(backend.authority(plan_pin) == journal.admission_sha, 'authority drift')
        backend.guard(journal.state, row, gi)
        return time_check(reserve=True)

    try:
        for row in rows[65:]:
            index = row['index']
            require(journal.state.completed+1 == index, 'request cursor')
            gate(row, 0)
            backend.open_request(row, imported=(index==66))
            for gi, group in enumerate(row['lease_groups']):
                e,t = gate(row, gi)
                s = journal.state
                require(s.request_decisions == group['start_decision'], 'prefix drift')
                n = group['segments']
                attempt = journal.reserve(index=index,slot=s.leases+1,
                    planned_segments=n,planned_decisions=n*QUANTUM,
                    current_request_decisions=s.request_decisions,elapsed=e,now=t)
                # This callback must use the actual durable attempt identity and
                # release verifier, not simply return a self-reported worker.
                receipt = backend.execute_reconciled(row,gi,group,s.leases+1,attempt)
                require(receipt['attempt_sha']==attempt and receipt['index']==index
                        and receipt['slot']==s.leases+1 and receipt['group_index']==gi,
                        'reconciled identity')
                require(type(receipt['terminal']) is bool and (receipt['terminal'] or
                    (receipt['segments']==n and receipt['decisions']==n*QUANTUM)),
                    'nonterminal group incomplete')
                time_check(reserve=False)
                journal.record(attempt_sha=attempt,seal_sha=receipt['seal_sha'],
                    release_sha=receipt['release_sha'],planned_segments=n,
                    planned_decisions=n*QUANTUM,segments=receipt['segments'],
                    decisions=receipt['decisions'],terminal=receipt['terminal'])
                if receipt['terminal']:
                    break
            require(journal.state.completed==index, 'missing terminal')
        require(journal.state.completed==REQUEST_CAP and journal.state.pending is None,
                'all requests terminal')
        require(backend.authority(plan_pin)==journal.admission_sha, 'final authority drift')
        backend.final_reconcile(journal.state)
        time_check(reserve=False)
        return journal.state
    except BaseException:
        journal.poisoned = True
        raise
