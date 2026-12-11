"""V4 preparation only: budget and metadata import guards, not a dispatcher."""
import hashlib
import json
import math
from dataclasses import dataclass, replace

SEGMENT_CAP = 7680
DECISION_CAP = 640
REQUEST_CAP = 192
LEASE_CAP = 384
RESERVATION_CAP = 193
WALL_CAP = 604800
DEADLINE = 1797510014.8991466
QUANTUM = 16
INHERITED_WALL = 30889
METADATA_SHA = 'e358ac9464b2324568214cde53b3d71d21432ad179cefcbfeae55ec18cc26f3f'
IDENTITY_SHA = 'ec9b6f6ef9c2ab773b1b0a00ce8366e3bb9a75240580a796026a44e6cab61e83'


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()


def metadata(raw, expected_identity, *, byte_pin=METADATA_SHA, identity_pin=IDENTITY_SHA):
    """Return verified bytes only; caller proves old root is metadata-only.

    Pins may be overridden only by synthetic tests, never actual admission.
    No writes, no replay, no authority implied by this helper.
    """
    require(type(raw) is bytes and len(raw) <= 1024*1024, 'metadata bytes')
    require(digest(raw) == byte_pin and digest(canonical(expected_identity)) == identity_pin, 'identity pins')
    value = json.loads(raw)
    require(value == dict(identity=expected_identity, limit=640, eos=120025,
                          vocab=120832, max_segment=QUANTUM), 'metadata schema')
    require(expected_identity['index'] == 66, 'first unfinished request')
    return raw


@dataclass(frozen=True)
class Boundary:
    completed: int = 65
    reserved_requests: int = 67
    leases: int = 66
    segments: int = 270
    decisions: int = 3890
    request_decisions: int = 0
    pending: tuple | None = None

    def validate(self):
        fields = (self.completed, self.reserved_requests, self.leases, self.segments, self.decisions, self.request_decisions)
        require(all(type(x) is int for x in fields), 'integer accounting')
        require(65 <= self.completed <= REQUEST_CAP and 67 <= self.reserved_requests <= RESERVATION_CAP
                and 66 <= self.leases <= LEASE_CAP and 270 <= self.segments <= SEGMENT_CAP
                and 3890 <= self.decisions <= REQUEST_CAP*DECISION_CAP, 'aggregate counters')
        require(self.reserved_requests in (self.completed+1, self.completed+2), 'logical reservation accounting')
        require(self.leases >= self.completed+1, 'lease accounting including refusal')
        require(0 <= self.request_decisions <= DECISION_CAP, 'current request decisions')
        require(self.pending is None or (type(self.pending) is tuple and len(self.pending)==2
                and all(type(x) is int for x in self.pending) and 1 <= self.pending[0] <= 40
                and self.pending[1]==self.pending[0]*QUANTUM), 'pending plan')
        return self

    def reserve(self, *, index, slot, planned_segments, planned_decisions,
                current_request_decisions, elapsed, now):
        """Pure pre-reservation arithmetic, not a durable writer or resource gate."""
        self.validate()
        require(all(type(v) is int for v in (index,slot,planned_segments,planned_decisions,current_request_decisions)), 'integer plan')
        require(self.pending is None and current_request_decisions == self.request_decisions, 'pending or prefix drift')
        require(index == self.completed+1 <= REQUEST_CAP and slot == self.leases+1, 'next identity')
        require(type(elapsed) in (int,float) and math.isfinite(elapsed) and INHERITED_WALL <= elapsed < WALL_CAP
                and type(now) in (int,float) and math.isfinite(now) and 0 < now < DEADLINE, 'wall/deadline')
        require(1 <= planned_segments <= DECISION_CAP//QUANTUM and planned_decisions == planned_segments*QUANTUM
                and 0 <= current_request_decisions and current_request_decisions+planned_decisions <= DECISION_CAP, 'request plan')
        require(self.segments+planned_segments <= SEGMENT_CAP and self.decisions+planned_decisions <= REQUEST_CAP*DECISION_CAP, 'planned aggregate')
        require(slot+REQUEST_CAP-index <= LEASE_CAP, 'minimum remaining leases')
        reservations = max(self.reserved_requests, index+1)
        return replace(self, leases=slot, reserved_requests=reservations, pending=(planned_segments,planned_decisions)).validate()

    def record(self, *, planned_segments, planned_decisions, segments, decisions, terminal):
        """Record only successful sealed work; caller binds exact attempt/release.

        Does not handle a failed reservation or establish its outcome. HOLD on
        uncertainty; no retry. Planned counts come from immutable attempt, not output.
        """
        self.validate()
        require(all(type(v) is int for v in (planned_segments,planned_decisions,segments,decisions)), 'integer actual')
        require(self.pending == (planned_segments,planned_decisions) and type(terminal) is bool and self.reserved_requests == self.completed+2
                and self.leases >= self.completed+2, 'active reservation required')
        require(1 <= planned_segments <= 40 and planned_decisions == planned_segments*QUANTUM
                and 1 <= segments <= planned_segments and 1 <= decisions <= min(planned_decisions,segments*QUANTUM), 'actual within plan')
        total = self.request_decisions+decisions
        require(total <= DECISION_CAP and (terminal or total < DECISION_CAP), 'request actual budget')
        return replace(self, completed=self.completed+int(terminal), segments=self.segments+segments,
                       decisions=self.decisions+decisions, pending=None,
                       request_decisions=0 if terminal else total).validate()
