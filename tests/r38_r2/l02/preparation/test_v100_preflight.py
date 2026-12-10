import copy
import json
import unittest
from v100_preflight import validate, digest


def fixture():
    base = {'arm':'L15_18_LOOP','window':[15,18],'rank':4,'visits':2,
            'checkpoint_sha256':'a'*64,'fit_sha256':'b'*64,'eval_sha256':'c'*64}
    receipt = {'schema':'l02-preparation-input/v1','disposition':'POSITIVE_L01',
               'requests_reconciled':192,'semantic_review':'PASS','both_directions':True,'baseline':base}
    raw = json.dumps(receipt).encode()
    plan = {'schema':'l02-preparation-plan/v1','receipt_sha256':digest(raw),'window':[15,18],
            **{k:base[k] for k in ('checkpoint_sha256','fit_sha256','eval_sha256')},
            'candidates':[{'axis':'rank','rank':16,'visits':2},{'axis':'depth','rank':4,'visits':3},
                          {'axis':'depth','rank':4,'visits':4}], 'updates_per_arm':300,'requests_per_arm':128}
    return receipt, raw, plan


class Tests(unittest.TestCase):
    def test_complete_envelope(self):
        _,r,p=fixture();out=validate(r,digest(r),p)
        self.assertEqual(out['totals'],{'arms':6,'updates':1800,'requests':768})
        self.assertEqual(out['status'],'PREPARATION_ONLY_NOT_AUTHORIZED')
    def test_missing_positive(self):
        r,_,p=fixture()
        for k,v in [('disposition','HOLD'),('requests_reconciled',191),('semantic_review','PENDING'),('both_directions',False)]:
            x={**r,k:v};raw=json.dumps(x).encode()
            with self.assertRaises(ValueError):validate(raw,digest(raw),{**p,'receipt_sha256':digest(raw)})
    def test_pin_mismatch(self):
        _,r,p=fixture()
        with self.assertRaises(ValueError):validate(r,'0'*64,p)
        for k in ('receipt_sha256','checkpoint_sha256','fit_sha256','eval_sha256'):
            with self.assertRaises(ValueError):validate(r,digest(r),{**p,k:'0'*64})
    def test_axes_and_duplicates(self):
        _,r,p=fixture()
        for candidates in ([{'axis':'rank','rank':16,'visits':3}], [{'axis':'rank','rank':4,'visits':2}],
                           [{'axis':'depth','rank':16,'visits':2}],p['candidates'][:1]*2,p['candidates']+[p['candidates'][0]]):
            with self.assertRaises(ValueError):validate(r,digest(r),{**p,'candidates':candidates})
    def test_budget(self):
        _,r,p=fixture()
        for k,v in [('updates_per_arm',301),('requests_per_arm',129),('updates_per_arm',0),('requests_per_arm',True)]:
            with self.assertRaises(ValueError):validate(r,digest(r),{**p,k:v})
    def test_wrong_baseline(self):
        r,_,p=fixture();r=copy.deepcopy(r);r['baseline']['arm']='L15_18_PAR';raw=json.dumps(r).encode()
        with self.assertRaises(ValueError):validate(raw,digest(raw),{**p,'receipt_sha256':digest(raw)})
        _,raw,p=fixture()
        with self.assertRaises(ValueError):validate(raw,digest(raw),{**p,'window':[3,3]})

if __name__=='__main__':unittest.main()
