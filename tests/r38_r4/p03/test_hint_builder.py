import unittest
from poi_lookup import PoiLookup,digest
from hint_builder import Mention,build_hints,exact_target_diagnostics
def make():
    rows=[];receipts={}
    for eid,region,my,zh,en,aliases in [('a','north','က','甲地','A',['同名']),('b','south','ခ','乙地','B',['同名'])]:
        row=dict(entity_id=eid,group_id=eid,role='fit',names={'my':my,'zh':zh,'en':en},aliases={'zh':aliases},context={'category':'town','state_region':region,'district':None,'township':None})
        rows.append(row);receipts[eid]=dict(row_sha256=digest(row),status='ACCEPT_EXACT',role='fit',group_id=eid,evidence_id='synthetic-only',source_verified=True,rights_verified=True,trilingual_verified=True,role_verified=True)
    return PoiLookup(rows,receipts,[('zh','未核实')])
class Tests(unittest.TestCase):
    def setUp(self):self.l=make()
    def test_exact(self):
        p=build_hints('到甲地',[Mention(1,3,{})],self.l,'zh','my','fit')
        self.assertEqual(p['name_hints'],[{'source_name':'甲地','target_name':'က'}]);self.assertEqual(p['source_text'],'到甲地')
    def test_ambiguous(self):
        p=build_hints('同名',[Mention(0,2,{})],self.l,'zh','my','fit');self.assertFalse(p['name_hints']);self.assertEqual(p['decisions'][0]['reason'],'AMBIGUOUS')
    def test_context(self):
        p=build_hints('同名',[Mention(0,2,{'state_region':'south'})],self.l,'zh','my','fit');self.assertEqual(p['name_hints'][0]['target_name'],'ခ')
    def test_unknown_context(self):
        p=build_hints('甲地',[Mention(0,2,{'district':'x'})],self.l,'zh','my','fit');self.assertFalse(p['name_hints'])
    def test_quarantine(self):
        p=build_hints('未核实',[Mention(0,3,{})],self.l,'zh','my','fit');self.assertEqual(p['decisions'][0]['reason'],'UNRESOLVED_ALIAS')
    def test_role(self):
        p=build_hints('甲地',[Mention(0,2,{})],self.l,'zh','my','independent_test');self.assertFalse(p['name_hints'])
    def test_overlap(self):
        self.assertRaises(ValueError,build_hints,'甲地乙地',[Mention(0,2,{}),Mention(1,3,{})],self.l,'zh','my','fit')
    def test_duplicate(self):
        p=build_hints('甲地甲地',[Mention(0,2,{}),Mention(2,4,{})],self.l,'zh','my','fit');self.assertEqual(len(p['name_hints']),1);self.assertEqual(p['decisions'][1]['status'],'DUPLICATE')
    def test_budget(self):
        p=build_hints('甲地乙地',[Mention(0,2,{}),Mention(2,4,{})],self.l,'zh','my','fit',max_hints=1);self.assertEqual(p['decisions'][1]['status'],'BUDGET_OMITTED')
    def test_reverse(self):
        p=build_hints('က',[Mention(0,1,{})],self.l,'my','zh','fit');self.assertEqual(p['name_hints'][0]['target_name'],'甲地')
    def test_diagnostic(self):
        p=build_hints('甲地',[Mention(0,2,{})],self.l,'zh','my','fit');self.assertEqual(exact_target_diagnostics(p,'က')['literal_present'],1);self.assertEqual(exact_target_diagnostics(p,'')['literal_missing'],1)
if __name__=='__main__':unittest.main()
