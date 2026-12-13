import unittest,copy
from poi_lookup import PoiLookup,digest

def row(i='a',group='g1',role='fit',region='North',district='D1',category='township',name='Fictional'):
    # Deliberately invented identifiers and labels; no real POI or protected data.
    return dict(entity_id=i,group_id=group,role=role,names={'en':name,'zh':'测试甲'+i,'my':'စမ်းသပ်'+i},aliases={'en':['Alias '+i]},context={'category':category,'state_region':region,'district':district,'township':''})
def receipts(rows):
    return {r['entity_id']:dict(row_sha256=digest(r),status='ACCEPT_EXACT',role=r['role'],group_id=r['group_id'],evidence_id='SYNTHETIC_ONLY',source_verified=True,rights_verified=True,trilingual_verified=True,role_verified=True) for r in rows}
class Tests(unittest.TestCase):
    def test_exact_and_case(self):
        a=row();x=PoiLookup([a],receipts([a]));self.assertEqual(x.query(' ALIAS a ','en','zh','fit').target_name,a['names']['zh'])
    def test_my_zh(self):
        a=row();x=PoiLookup([a],receipts([a]));self.assertEqual(x.query(a['names']['my'],'my','zh','fit').entity_id,'a')
    def test_zh_my(self):
        a=row();x=PoiLookup([a],receipts([a]));self.assertEqual(x.query(a['names']['zh'],'zh','my','fit').target_name,a['names']['my'])
    def test_no_substring(self):
        a=row();x=PoiLookup([a],receipts([a]));self.assertEqual(x.query('Fict','en','zh','fit').status,'ABSTAIN')
    def test_context(self):
        a,b=row(),row('b','g2',region='South');x=PoiLookup([a,b],receipts([a,b]));self.assertEqual(x.query('Fictional','en','zh','fit',{'state_region':'South'}).entity_id,'b')
    def test_ambiguity(self):
        a,b=row(),row('b','g2');x=PoiLookup([a,b],receipts([a,b]));self.assertEqual(x.query('Fictional','en','zh','fit').reason,'AMBIGUOUS')
    def test_type(self):
        a,b=row(),row('b','g2',category='city_town');x=PoiLookup([a,b],receipts([a,b]));self.assertEqual(x.query('Fictional','en','zh','fit',{'category':'city_town'}).entity_id,'b')
    def test_missing_context(self):
        a,b=row(),row('b','g2',district='');x=PoiLookup([a,b],receipts([a,b]));self.assertEqual(x.query('Fictional','en','zh','fit',{'district':'D1'}).reason,'CONTEXT_INCOMPLETE')
    def test_no_context_match(self):
        a=row();x=PoiLookup([a],receipts([a]));self.assertEqual(x.query('Fictional','en','zh','fit',{'district':'D2'}).reason,'NO_MATCH')
    def test_quarantine(self):
        a=row();x=PoiLookup([a],receipts([a]),[('en','Fictional')]);self.assertEqual(x.query('Fictional','en','zh','fit').reason,'UNRESOLVED_ALIAS')
    def test_unqualified(self):
        a=row();self.assertRaises(ValueError,PoiLookup,[a],{})
    def test_tamper(self):
        a=row();r=receipts([a]);a['names']['zh']='变更';self.assertRaises(ValueError,PoiLookup,[a],r)
    def test_rights_false(self):
        a=row();r=receipts([a]);r['a']['rights_verified']=False;self.assertRaises(ValueError,PoiLookup,[a],r)
    def test_roles(self):
        a=row(role='independent_test');x=PoiLookup([a],receipts([a]),release_role='independent_test');self.assertEqual(x.query('Fictional','en','zh','fit').reason,'ROLE_NOT_ALLOWED')
    def test_mixed_roles_refused(self):
        a,b=row(),row('b','g2',role='independent_test');self.assertRaises(ValueError,PoiLookup,[a,b],receipts([a,b]))
    def test_same_group_cross_role_refused(self):
        a,b=row(),row('b','g1',role='independent_test');self.assertRaises(ValueError,PoiLookup,[a,b],receipts([a,b]))
    def test_duplicate(self):
        a=row();self.assertRaises(ValueError,PoiLookup,[a,a],receipts([a]))
    def test_bad_context(self):
        a=row();x=PoiLookup([a],receipts([a]));self.assertRaises(ValueError,x.query,'Fictional','en','zh','fit',{'unknown':'x'})
if __name__=='__main__':unittest.main()
