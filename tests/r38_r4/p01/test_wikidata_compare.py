import unittest,copy
from wikidata_compare import compare,compare_batch,candidate_qid
def row():
    return {'entity_id':'fixture-a','source_id':'SRC-WIKIDATA','source_record_id':'Q123','source_url':'https://www.wikidata.org/wiki/Q123','claimed_qids':['Q123'],'names':{'en':' Fictional Place ','my':'စမ်းသပ်','zh':'测试'}}
def entry(lang,value):return {'language':lang,'value':value}
def source():
    return {'id':'Q123','lastrevid':42,'labels':{'en':entry('en','fictional place'),'my':entry('my','စမ်းသပ်'),'zh-hans':entry('zh-hans','测试')},'aliases':{}}
class Tests(unittest.TestCase):
    def test_all_labels(self):
        x=compare(row(),source());self.assertEqual(x['status'],'THREE_LANGUAGE_SURFACE_MATCH_CONTEXT_PENDING');self.assertFalse(x['training_eligible'])
    def test_alias(self):
        s=source();s['labels'].pop('zh-hans');s['aliases']['zh']=[entry('zh','测试')]
        self.assertEqual(compare(row(),s)['language']['zh']['status'],'EXACT_ALIAS')
    def test_traditional_not_inferred(self):
        s=source();s['labels']['zh-hans']['value']='測試'
        self.assertEqual(compare(row(),s)['language']['zh']['status'],'DIFFERENT')
    def test_missing_language(self):
        s=source();s['labels'].pop('my');self.assertEqual(compare(row(),s)['language']['my']['status'],'MISSING_LANGUAGE')
    def test_redirect(self):
        s=source();s['id']='Q124';self.assertEqual(compare(row(),s)['status'],'HOLD_IDENTITY_OR_REDIRECT')
    def test_missing_revision(self):
        s=source();s.pop('lastrevid');self.assertEqual(compare(row(),s)['status'],'HOLD_SOURCE_REVISION')
    def test_missing_source(self):
        self.assertEqual(compare(row(),None)['status'],'HOLD_SOURCE_MISSING')
    def test_source_qid_mismatch(self):
        r=row();r['source_record_id']='Q124';self.assertRaises(ValueError,candidate_qid,r)
    def test_wrong_url(self):
        r=row();r['source_url']='https://example.org/wiki/Q123';self.assertRaises(ValueError,candidate_qid,r)
    def test_language_mismatch(self):
        s=source();s['labels']['my']['language']='en';self.assertRaises(ValueError,compare,row(),s)
    def test_duplicate_qid(self):
        a,b=row(),row();b['entity_id']='fixture-b';self.assertRaises(ValueError,compare_batch,[a,b],{})
    def test_revision_binding(self):
        a=source();b=copy.deepcopy(a);b['lastrevid']=43;self.assertNotEqual(compare(row(),a)['source_projection_sha256'],compare(row(),b)['source_projection_sha256'])
if __name__=='__main__':unittest.main()
