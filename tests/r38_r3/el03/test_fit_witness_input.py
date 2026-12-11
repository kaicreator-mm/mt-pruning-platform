import copy,unittest
from fit_witness_input import *

class Tests(unittest.TestCase):
    def setup(self):
        rows=[];fit={}
        for i in range(110):
            g='ALT_ARTICLE:'+str(i);d='my-zh' if i<55 else 'zh-my';ids=[i+1,120025];h=sha(canon(ids))
            rows.append(dict(group=g,role='fit',train_allowed=True,protected=False,source_id='ALT:'+str(i),direction=d,token_record_sha256=h,tokens=2,response_tokens=1))
            fit[g]=dict(ids=ids,start=1,direction=d,token_record_sha256=h)
        p=dict(scope='CORE_LIMITED',window='L3',axis='router',rank=4,arms=ARMS,seed=7,atol=.002,rtol=0.,max_context=2048,source_role_sha256=ROLE,source_plan_sha256=PLAN,rows=[dict(group=r['group'],direction=r['direction'],token_record_sha256=r['token_record_sha256'],tokens=2,response_start=1) for r in (rows[0],rows[55])])
        return p,dict(rows=rows),fit
    def test_exact_bidir_binding(self):
        p,c,f=self.setup();h,rows=bind_rows(p,c,f)
        self.assertEqual(h,validate_plan(p))
        self.assertEqual([r['group'] for r in rows],['ALT_ARTICLE:0','ALT_ARTICLE:55'])
        self.assertEqual([r['direction'] for r in rows],['my-zh','zh-my'])
    def test_reject_postselection_and_data_drift(self):
        p,c,f=self.setup()
        for key,value in [('scope','EXPANDED_FIT'),('window','L15-18'),('source_role_sha256','0'*64),('max_context',2049)]:
            q=copy.deepcopy(p);q[key]=value
            with self.assertRaises(ValueError):bind_rows(q,c,f)
        q=copy.deepcopy(p);q['rows'][1]=q['rows'][0]
        with self.assertRaises(ValueError):bind_rows(q,c,f)
        f['ALT_ARTICLE:0']['ids'][0]=99
        with self.assertRaisesRegex(ValueError,'token record'):bind_rows(p,c,f)
    def test_reject_rights_and_missing_direction(self):
        p,c,f=self.setup();c['rows'][0]['protected']=True
        with self.assertRaisesRegex(ValueError,'fit rights'):bind_rows(p,c,f)
        p['rows'][1]['direction']='my-zh'
        with self.assertRaisesRegex(ValueError,'bidirectional'):validate_plan(p)
    def test_reject_extra_or_missing_fit(self):
        p,c,f=self.setup();f.pop('ALT_ARTICLE:109')
        with self.assertRaisesRegex(ValueError,'ALT110'):bind_rows(p,c,f)
