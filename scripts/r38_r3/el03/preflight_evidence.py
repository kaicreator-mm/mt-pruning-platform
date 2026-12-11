"""EL03 preparation: reconcile positive-candidate evidence with a pinned plan.

Structural/accounting check only. Does not establish authority, authenticate
receipts, open artifacts, select a window, or accept a task. Negative/HOLD
results must be preserved separately; never force them into this contract.
"""
import math
import re


WITNESSES = ('baseline_observer', 'route_storage', 'gradient', 'cache_causal',
             'context_resource', 'release')
PINS = ('r00', 'l01_disposition', 'data_authority', 'jit_claim', 'lease',
        'model', 'runtime', 'tokenizer', 'fit_rows', 'schedule', 'bridge_policy')


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def check(plan, receipt):
    """Both inputs are caller-provided; compare against independently pinned plan.

    Return accounting only, never a PASS/ACCEPT token. No tolerance or data
    authority is inferred. The independent reviewer must inspect witness bytes.
    """
    need(plan['window'] in ('L3', 'L15-18'), 'window')
    need(plan['axis'] in ('router', 'attention', 'combined'), 'axis')
    need(plan['scope'] in ('CORE_LIMITED', 'EXPANDED_FIT'), 'scope')
    need(set(plan['pins']) == set(PINS) and all(map(digest, plan['pins'].values())), 'plan pins')
    ids = plan['configurations']
    need(type(ids) is list and 1 <= len(ids) <= 4 and
         all(isinstance(x, str) and x for x in ids) and len(set(ids)) == len(ids), 'configuration cap')
    cap = plan['reserved_limit_mib']
    need(type(cap) is int and 0 < cap <= 15000, 'memory cap')
    for key in ('window', 'axis', 'scope', 'pins'):
        need(receipt[key] == plan[key], 'identity mismatch: ' + key)
    need(receipt['source'] == 'ACTUAL_PACKED_REFERENCE', 'actual packed evidence only')
    rows = receipt['configurations']
    need(type(rows) is list and [r['id'] for r in rows] == ids, 'configuration coverage/order')
    for r in rows:
        for key in ('optimizer_updates', 'free_generation_requests'):
            need(type(r[key]) is int and r[key] == 0, 'zero budget: ' + key)
        need(set(r['witnesses']) == set(WITNESSES) and
             all(map(digest, r['witnesses'].values())), 'witness coverage')
        for key in ('peak_reserved_mib', 'peak_allocated_mib', 'wall_seconds'):
            v = r[key]
            need(type(v) in (int, float) and math.isfinite(v) and v > 0, 'metric: ' + key)
        need(r['peak_allocated_mib'] <= r['peak_reserved_mib'] <= cap, 'resource bound')
        need(r['terminal'] == 'COMPLETE' and r['released'] is True, 'terminal release')
    return {'configuration_count': len(rows), 'optimizer_updates': 0,
            'free_generation_requests': 0,
            'qualification': 'STRUCTURE_ONLY_NOT_ACCEPTANCE'}


def _self_test():
    import copy
    import unittest

    class Tests(unittest.TestCase):
        def setUp(self):
            self.p = dict(window='L3', axis='router', scope='CORE_LIMITED',
                          pins={k:'a'*64 for k in PINS}, configurations=['a','b'], reserved_limit_mib=14000)
            self.r = {k:copy.deepcopy(self.p[k]) for k in ('window','axis','scope','pins')}
            self.r.update(source='ACTUAL_PACKED_REFERENCE', configurations=[dict(
                id=x, optimizer_updates=0, free_generation_requests=0,
                witnesses={k:'b'*64 for k in WITNESSES}, peak_reserved_mib=12000,
                peak_allocated_mib=11000, wall_seconds=2.5, terminal='COMPLETE', released=True)
                for x in self.p['configurations']])

        def test_structure(self):
            self.assertEqual(check(self.p,self.r)['qualification'], 'STRUCTURE_ONLY_NOT_ACCEPTANCE')

        def test_rejections(self):
            cases = [('source', 'SYNTHETIC'), ('scope','EXPANDED_FIT'), ('window','L15-18')]
            for key,value in cases:
                with self.subTest(key=key):
                    r=copy.deepcopy(self.r); r[key]=value
                    with self.assertRaises(ValueError): check(self.p,r)
            cases = [('optimizer_updates',1), ('free_generation_requests',1), ('released',False),
                     ('terminal','HOLD'), ('peak_reserved_mib',14001), ('wall_seconds',float('nan')),
                     ('witnesses',{}), ('peak_allocated_mib',13000)]
            for key,value in cases:
                with self.subTest(key=key):
                    r=copy.deepcopy(self.r); r['configurations'][0][key]=value
                    with self.assertRaises(ValueError): check(self.p,r)

        def test_identity_and_coverage(self):
            r=copy.deepcopy(self.r); r['pins']['model']='c'*64
            with self.assertRaises(ValueError): check(self.p,r)
            r=copy.deepcopy(self.r); r['configurations'].reverse()
            with self.assertRaises(ValueError): check(self.p,r)
            p=copy.deepcopy(self.p); p['configurations']=list('abcde')
            with self.assertRaises(ValueError): check(p,self.r)

    return unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests)).wasSuccessful()


if __name__ == '__main__':
    import sys
    if sys.argv[1:] != ['--self-test']:
        raise SystemExit('Only synthetic --self-test is exposed')
    raise SystemExit(0 if _self_test() else 1)
