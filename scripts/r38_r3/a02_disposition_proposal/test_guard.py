import hashlib, json, pathlib, unittest
from guard import disposition

ROOT = pathlib.Path('/mnt/data')
# Exact reviewed IDs and row digests come from parent #30/7620549019, not generated labels.
PINS = '''E2-002-0001-EX2 d41687ec25b02121671ec8c1d98838151c0a8ab874659401f79e3fd857dcd955 HOLD_MISSING_ARRANGEMENT
E2-002-0011-EX2 bd5f19c62288649c7abf7b90db9621978bc7e4edf3f927278c6147356309f669 HOLD_MANNER
E2-002-0151-EX3 dba1387f9c90a32af3f758edab2b4a0987b790e63645b68051addf3ee3bb924e HOLD_RATE
E2-002-0152-EX2 81cc88be2220a7a411711fd5e0c6c74d8c272b63a0d67d787788dc6077cf8f20 HOLD_ADDED_AMOUNT
E2-002-0158-EX1 506155faf7ca59c13f2b0459d3957d99518485c7125f294f391f7b230d0b0be5 CANDIDATE_ACCOUNT_CONTEXT_ONLY
E2-002-0158-EX2 506155faf7ca59c13f2b0459d3957d99518485c7125f294f391f7b230d0b0be5 HOLD_SENSE_SPLIT
E2-002-0158-EX3 506155faf7ca59c13f2b0459d3957d99518485c7125f294f391f7b230d0b0be5 CANDIDATE_ACCOUNT_CONTEXT_ONLY
E2-002-0161-EX1 13de4f8186f4cd914b2eef7e38fc746c71f1e67a938cb86c4ae40e5957253baa HOLD_NATIVE_WORDING
E2-002-0161-EX3 13de4f8186f4cd914b2eef7e38fc746c71f1e67a938cb86c4ae40e5957253baa HOLD_LINEAGE
E2-002-0163-EX1 f27eff82fbe95362805386fffa72433ac040b2dace8272751ca7dace1cc12995 HOLD_TEMPORAL_SCOPE
E2-002-0001 d41687ec25b02121671ec8c1d98838151c0a8ab874659401f79e3fd857dcd955 HOLD_ALIAS
E2-002-0003 ae04599ff0bf0642406a39af3ca436bb8fabbf9cc41b411a9f71494ce1e12b41 HOLD_ALIAS
E2-002-0007 6c82cb3c6f21aa9f18aab9d8c2dc0fde7cfa9973e2fe803392f9987e812af169 HOLD_ALIAS
E2-002-0008 378b38e7522c890d54aad5efa4deaba6143883d382530e381807d6bb808044cf HOLD_ALIAS
E2-002-0009 41f051d533e14b760726518ff5d442ba7e5a68be04e653857ccbb040290aaa2a HOLD_ALIAS
E2-002-0153 c88066b03e68009549230ead58942974ac36c63f341a19d063e1ef13f80c24b1 HOLD_ALIAS
E2-002-0162 6618a973aa4c516d43f2df8e8fd71b90a70cd983a43793ce38fc53f94ec760a5 HOLD_ALIAS
E2-002-0165 a488e945192874372f60c9b0d19ff195ac446b6a147798665dd23c8ab808daad HOLD_ALIAS
L-002-0057 047ded8257259c30bf1a7064333118f08cdb8e3418c71ef6e7ccc0be38f879a6 HOLD_SINGLE
L-003-0005 6d4d27410a9422b75eb0f087dbbc34cd1eafe858368f6ac95d64f11037f1b907 HOLD_SINGLE
L-003-0020 8a6ee530a1df8e9738027cd6b22e25a1d62cd05b74046942f8b4352bf3b92109 HOLD_SINGLE
L-003-0028 e6d6fcefec29f1dc7152bda28f5267a1f86af0de569a5919f6a898b95bb0c070 CANDIDATE_METADATA_REPAIR_ONLY
L-003-0098 36ff8c7e628487834be9ab342e322ed715d19a903109d8937c46237db94052ba HOLD_SINGLE'''
ITEMS = [dict(id=i, level='example' if '-EX' in i else 'family', row_sha256=h, state=s, fit_admitted=False) for i,h,s in map(str.split,PINS.splitlines())]
OVERLAY = dict(schema='r38-r3-a02-targeted-disposition-overlay/v1',state='CANDIDATE_ONLY_NOT_CONSUMER_AUTHORITY',independent_review='#30/7620468167',fit_admitted=0,items=ITEMS)
RAW = json.dumps(OVERLAY,sort_keys=True).encode()
SHA = hashlib.sha256(RAW).hexdigest()
class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = {}
        targets = {x['id'].split('-EX')[0] for x in ITEMS}
        for p in sorted(ROOT.glob('*-part*.jsonl.json')):
            for row in p.read_bytes().splitlines():
                if not row.strip(): continue
                obj = json.loads(row)
                if obj['record_id'] in targets:
                    cls.rows[obj['record_id']] = row
        assert set(cls.rows) == targets
    def check(self,x,raw=None,overlay=RAW,pin=SHA,state=None):
        r=disposition(self.rows[x['id'].split('-EX')[0]] if raw is None else raw,x['level'],x['id'],overlay,pin)
        self.assertEqual(r,dict(state=state or x['state'],fit_admitted=False,lookup_admitted=False,single_factor_admitted=False))
    def test_all_23_pins(self):
        for x in ITEMS:
            with self.subTest(id=x['id']): self.check(x)
    def test_all_23_byte_drift(self):
        for x in ITEMS:
            with self.subTest(id=x['id']): self.check(x,self.rows[x['id'].split('-EX')[0]]+b' ',state='HOLD_UNBOUND')
    def test_wrong_id(self): self.check(dict(ITEMS[0],id=ITEMS[1]['id']),self.rows['E2-002-0001'],state='HOLD_UNBOUND')
    def test_unknown_id(self):
        self.check(dict(ITEMS[0],id='E2-002-0001-EX1'),self.rows['E2-002-0001'],state='HOLD_UNBOUND')
    def test_overlay_drift(self): self.check(ITEMS[0],overlay=RAW+b' ',state='HOLD_UNBOUND')
    def test_duplicate_items(self):
        o=json.dumps(dict(OVERLAY,items=ITEMS[:-1]+[ITEMS[0]])).encode();self.check(ITEMS[0],overlay=o,pin=hashlib.sha256(o).hexdigest(),state='HOLD_UNBOUND')
    def test_positive_flag(self):
        o=json.dumps(dict(OVERLAY,items=[dict(ITEMS[0],fit_admitted=True)]+ITEMS[1:])).encode();self.check(ITEMS[0],overlay=o,pin=hashlib.sha256(o).hexdigest(),state='HOLD_UNBOUND')
    def test_duplicate_keys(self):
        o=RAW[:-1]+b',"fit_admitted":0}';self.check(ITEMS[0],overlay=o,pin=hashlib.sha256(o).hexdigest(),state='HOLD_UNBOUND')
    def test_metadata_proposal_not_applied(self):
        x=next(x for x in ITEMS if x['id']=='L-003-0028'); self.check(x)
        row=json.loads(self.rows[x['id']]); before=json.dumps(row['variants'],ensure_ascii=False)
        a,b=row['variants']; self.assertIn('medium=现金',a['semantic_invariants']); self.assertIn('installments=分两期',b['semantic_invariants']);self.assertNotIn('installments=分两期',a['semantic_invariants'])
        self.assertEqual(before,json.dumps(row['variants'],ensure_ascii=False))
if __name__=='__main__':unittest.main()
