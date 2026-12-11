"""Offline, negative-only A02 review projection; never grants consumer admission."""
import hashlib
import json
import re


def _pairs(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError('duplicate JSON key')
        out[key] = value
    return out


def _decode(raw):
    return json.loads(raw.decode('utf-8'), object_pairs_hook=_pairs,
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError('nonfinite')))


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def disposition(raw, level, item_id, overlay_raw, trusted_overlay_sha256):
    """Digest must be pinned independently by caller; result is metadata only."""
    deny = {'state': 'HOLD_UNBOUND', 'fit_admitted': False, 'lookup_admitted': False,
            'single_factor_admitted': False}
    try:
        if _sha(overlay_raw) != trusted_overlay_sha256:
            return deny
        overlay = _decode(overlay_raw)
        if (overlay['schema'] != 'r38-r3-a02-targeted-disposition-overlay/v1'
                or overlay['state'] != 'CANDIDATE_ONLY_NOT_CONSUMER_AUTHORITY'
                or overlay['independent_review'] != '#30/7620468167'
                or type(overlay['fit_admitted']) is not int or overlay['fit_admitted'] != 0):
            return deny
        entries = overlay['items']
        keys = [(x['level'], x['id']) for x in entries]
        if len(entries) != 23 or len(set(keys)) != 23 or any(x['fit_admitted'] is not False for x in entries):
            return deny
        matches = [x for x in entries if (x['level'], x['id']) == (level, item_id)]
        if len(matches) != 1 or _sha(raw) != matches[0]['row_sha256']:
            return deny
        row = _decode(raw)
        if row['role'] != 'QUARANTINE_CANDIDATE_ONLY' or row['reference_status'] != 'UNVERIFIED_SYNTHETIC':
            return deny
        if level == 'family':
            if row['record_id'] != item_id:
                return deny
        elif level == 'example':
            if item_id.rsplit('-EX', 1)[0] != row['record_id'] or sum(x['example_id'] == item_id for x in row['examples']) != 1:
                return deny
        else:
            return deny
        state = matches[0]['state']
        if not (re.fullmatch(r'HOLD_[A-Z_]+', state) or state in ('CANDIDATE_ACCOUNT_CONTEXT_ONLY', 'CANDIDATE_METADATA_REPAIR_ONLY')):
            return deny
        return dict(deny, state=state)
    except (KeyError, TypeError, ValueError, AttributeError, UnicodeError):
        return deny
