import unittest
from poi_lookup import digest
from release_builder import prepare_release

def row(eid="a",gid="g",role="fit",name="Fictional"):
    return {"entity_id":eid,"group_id":gid,"role":role,"names":{"en":name,"zh":"测试"+eid,"my":"စမ်းသပ်"+eid},"aliases":{"en":["alias "+eid]},"context":{"category":"township","state_region":"N","district":"D","township":""}}
def receipt(r):
    return dict(row_sha256=digest(r),status="ACCEPT_EXACT",role=r["role"],group_id=r["group_id"],evidence_id="SYNTHETIC_ONLY",source_verified=True,rights_verified=True,trilingual_verified=True,role_verified=True)
class ReleaseTests(unittest.TestCase):
    def build(self,rs,rr=None,g=None,e=None,role="fit"):
        return prepare_release(rs,rr if rr is not None else {r["entity_id"]:receipt(r) for r in rs},g or {},e or {},role=role)
    def test_empty(self):
        _,m=self.build([]);self.assertEqual(m["indexed_count"],0)
    def test_unqualified_quarantine(self):
        a,b=row(),row("b","h");x,m=self.build([a,b],{"a":receipt(a)})
        self.assertEqual(m["indexed_count"],1);self.assertEqual(x.query("Fictional","en","zh","fit").reason,"UNRESOLVED_ALIAS")
    def test_missing_receipt_never_indexed(self):
        x,m=self.build([row()],{});self.assertEqual(m["indexed_count"],0);self.assertEqual(x.query("alias a","en","zh","fit").reason,"UNRESOLVED_ALIAS")
    def test_historical_group_conflict(self):
        self.assertRaises(ValueError,self.build,[row()],None,{"g":"development"})
    def test_historical_entity_reassignment(self):
        self.assertRaises(ValueError,self.build,[row()],None,{"h":"fit"},{"a":("h","fit")})
    def test_cross_role_group(self):
        self.assertRaises(ValueError,self.build,[row(),row("b","g","development")])
    def test_role_isolation(self):
        a,b=row(),row("b","h","development","Different");x,m=self.build([a,b])
        self.assertEqual(m["indexed_count"],1);self.assertEqual(x.query("Different","en","zh","fit").reason,"NO_MATCH");self.assertEqual(m["groups"],{"g":"fit","h":"development"})
    def test_tampered_other_role(self):
        a,b=row(),row("b","h","development");r={"a":receipt(a),"b":receipt(b)};b["names"]["en"]="Tampered"
        self.assertRaises(ValueError,self.build,[a,b],r)
    def test_duplicate_identity(self):
        self.assertRaises(ValueError,self.build,[row(),row()])
    def test_no_input_mutation(self):
        g={"old":"fit"};e={"old":("old","fit")};self.build([row()],None,g,e);self.assertEqual(g,{"old":"fit"});self.assertEqual(e,{"old":("old","fit")})
    def test_bad_historical_manifest(self):
        self.assertRaises(ValueError,self.build,[],None,{"g":"fit"},{"a":("g","development")})
if __name__=="__main__":unittest.main()
