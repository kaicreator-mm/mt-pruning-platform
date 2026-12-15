"""R38-R5 B01: close a controller chain that a host reboot interrupted.

A controller writes CONTROLLER_RESERVED before it asks for the lease and the final status
after its worker ends. If the host reboots in between, both die and the receipt stays
reserved. This records what the lease history and the boot time show, marks the chain
CHAIN_FAILED_NO_REPLAY (it is never replayed) and leaves every run file untouched, so a
later chain may still continue from a checkpoint the driver had verified.

Usage: reconcile.py BATCH
"""
import datetime
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path('/home/cc/.cache/mt-pruning')
HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parents[1] / 'r38_r4' / 'l02'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import l02_worker


def iso(epoch):
    return datetime.datetime.fromtimestamp(epoch, datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def boot_time():
    for line in Path('/proc/stat').read_text().splitlines():
        if line.startswith('btime '):
            return int(line.split()[1])
    raise RuntimeError('boot time not found')


def reconcile(batch, *, receipt_path, claim_path, history_raw, boot, unit_active, stale_lease):
    """Close the reserved chain at `receipt_path` when the evidence shows a reboot."""
    receipt = json.loads(Path(receipt_path).read_bytes())
    if receipt.get('status') != 'CONTROLLER_RESERVED' or receipt.get('batch') != batch:
        raise SystemExit('chain is not a reserved identity: %s' % receipt.get('status'))
    records = l02_worker.batch_records(history_raw, batch)
    if len(records) != 1 or records[0].get('event') != 'acquire':
        raise SystemExit('lease history does not show exactly one unreleased acquire')
    if records[0].get('unit') != batch:
        raise SystemExit('lease unit does not name the batch')
    if unit_active:
        raise SystemExit('the batch unit is still active')
    claimed = Path(claim_path).stat().st_mtime
    if boot <= claimed:
        raise SystemExit('the host did not reboot since the claim; the chain may still run')
    if stale_lease and stale_lease.get('batch') != batch:
        raise SystemExit('the lease state names another batch')
    receipt.update(
        status='CHAIN_FAILED_NO_REPLAY', interrupted_by='HOST_REBOOT', return_code=None,
        release=None, worker_receipt_sha256=None,
        host_boot_utc=iso(boot), claim_utc=iso(claimed), lease_acquire=records[0],
        stale_lease=stale_lease,
        note='controller and worker died with the host; run files untouched')
    l02_worker.write_receipt(receipt_path, receipt)
    return receipt


def main():
    if len(sys.argv) != 2:
        raise SystemExit('usage: reconcile.py BATCH')
    batch = sys.argv[1]
    receipt_path = ROOT / (batch + '.chain_receipt.json')
    claim_path = ROOT / (batch + '.controller_claim')
    if not receipt_path.is_file() or not claim_path.is_file():
        raise SystemExit('reserved chain not found')
    _, history_raw = l02_worker.lease_history()
    if history_raw is None:
        raise SystemExit('lease history missing')
    active = subprocess.run(['systemctl', '--user', 'is-active', '--quiet', batch + '.service'],
                            capture_output=True).returncode == 0
    state = l02_worker.LEASE_DIR / 'lease.json'
    stale = l02_worker.parse_legacy_json(state.read_text()) if state.is_file() else None
    receipt = reconcile(batch, receipt_path=receipt_path, claim_path=claim_path,
                        history_raw=history_raw, boot=boot_time(), unit_active=active,
                        stale_lease=stale)
    print(json.dumps({k: receipt[k] for k in ('batch', 'status', 'interrupted_by', 'host_boot_utc',
                                              'claim_utc')}, sort_keys=True))


if __name__ == '__main__':
    main()
