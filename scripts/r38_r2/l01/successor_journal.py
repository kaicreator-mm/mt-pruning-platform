"""Exclusive, single-process successor journal; never reopens a consumed root.

CPU preparation only. Caller must authenticate authority, hold controller lock,
verify historical custody, and independently reconcile actual worker/releases.
No subprocess, GPU, network, data read or automatic recovery is implemented.
"""
import os
from dataclasses import asdict
from pathlib import Path
from successor_boundary import Boundary, metadata, canonical, digest, require


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def exclusive(path, raw):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'wb') as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    sync_dir(path.parent)


class Journal:
    def __init__(self, root, raw, identity, *, admission_sha):
        require(type(admission_sha) is str and len(admission_sha) == 64
                and all(c in '0123456789abcdef' for c in admission_sha), 'admission pin syntax')
        metadata(raw, identity)
        self.root = Path(root)
        self.state = Boundary()
        self.poisoned = True
        self.attempt = None
        self.admission_sha = admission_sha
        # A preexisting or partially created root is a permanent refusal, not resume.
        self.root.mkdir(mode=0o700, exist_ok=False)
        sync_dir(self.root.parent)
        exclusive(self.root / 'imported-request-066.json', raw)
        exclusive(self.root / 'entry.json', canonical(dict(
            admission_sha=admission_sha, request_sha=digest(raw),
            inherited=asdict(self.state), first_index=66, first_slot=67)))
        self.poisoned = False

    def reserve(self, **plan):
        require(not self.poisoned, 'journal HOLD')
        self.poisoned = True
        next_state = self.state.reserve(**plan)
        slot = next_state.leases
        body = canonical(dict(admission_sha=self.admission_sha, plan=plan,
                              before=asdict(self.state), reserved=asdict(next_state)))
        exclusive(self.root / f'{slot:03}.attempt.json', body)
        self.state, self.attempt = next_state, digest(body)
        self.poisoned = False
        return self.attempt

    def record(self, *, attempt_sha, seal_sha, release_sha, **actual):
        require(not self.poisoned, 'journal HOLD')
        self.poisoned = True
        require(self.attempt is not None and attempt_sha == self.attempt, 'attempt binding')
        for pin in (seal_sha, release_sha):
            require(type(pin) is str and len(pin) == 64
                    and all(c in '0123456789abcdef' for c in pin), 'receipt pin syntax')
        slot = self.state.leases
        require(digest((self.root / f'{slot:03}.attempt.json').read_bytes()) == attempt_sha, 'durable attempt drift')
        next_state = self.state.record(**actual)
        exclusive(self.root / f'{slot:03}.sealed.json', canonical(dict(
            attempt_sha=attempt_sha, seal_sha=seal_sha, release_sha=release_sha,
            actual=actual, after=asdict(next_state))))
        self.state, self.attempt = next_state, None
        self.poisoned = False
        return next_state
