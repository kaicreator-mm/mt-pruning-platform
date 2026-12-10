"""CPU preparation of bounded, pinned fit segments; not a GPU dispatcher."""
import copy
from matched_step import matched_step
from training_ledger import canonical, sha


def pinned_rows(schedule, fit):
    """Bind exact token IDs and target boundary, not just a group label."""
    rows = []
    if not isinstance(schedule, list) or not schedule:
        raise ValueError('empty schedule')
    for entry in schedule:
        if set(entry) != {'group', 'row_sha256'}:
            raise ValueError('schedule entry schema')
        row = copy.deepcopy(fit[entry['group']])
        if set(row) != {'group','role','direction','ids','start'} or row['group'] != entry['group'] or row['role'] != 'fit':
            raise ValueError('fit row identity')
        if row['direction'] not in ('zh-my','my-zh') or not isinstance(row['ids'],list) or any(type(x) is not int or x<0 for x in row['ids']) or type(row['start']) is not int or not 1<=row['start']<len(row['ids']):
            raise ValueError('fit row token boundary')
        if sha(canonical(row)) != entry['row_sha256']:
            raise ValueError('fit row digest')
        rows.append(row)
    if len({r['group'] for r in rows}) != len(rows) or sum(r['direction']=='zh-my' for r in rows)*2 != len(rows):
        raise ValueError('balanced unique groups required')
    return rows


def run_segment(ledger, model, candidate, optimizer, schedules, fit, loss_fn, *, updates):
    """Single-writer local segment. Only a separately authorized caller may use it.

    Start from the caller's exact initial candidate/optimizer or restore the
    sealed prefix. Validate all input rows before reserving any new step.
    """
    if type(updates) is not int or not 1<=updates<=2:
        raise ValueError('bounded segment')
    if tuple(sha(canonical(s)) for s in schedules) != ledger.schedule:
        raise ValueError('schedule digest mismatch')
    done,_ = ledger.scan()
    start=len(done)
    if start+updates>len(schedules):
        raise ValueError('segment exceeds budget')
    batches=[pinned_rows(s,fit) for s in schedules[start:start+updates]]
    if ledger.restore(candidate,optimizer)!=start:
        raise ValueError('resume position')
    receipts=[]
    for index,rows in enumerate(batches,start+1):
        step=ledger.reserve()
        if step!=index:
            raise ValueError('reservation drift; HOLD')
        metrics=matched_step(model,candidate,optimizer,rows,loss_fn)
        receipts.append(ledger.finish(step,candidate,optimizer,metrics))
    return {'status':'LOCAL_SEGMENT_COMPLETE_NOT_AUTHORIZATION','start':start,'end':start+updates,'receipt_sha256':receipts}
