import copy, importlib.util, json, tempfile, unittest
from pathlib import Path
spec=importlib.util.spec_from_file_location('analysis',Path(__file__).with_name('i36_paired_analysis.py'));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class Test(unittest.TestCase):
    def labels(self):
        rows=[]; v={}
        for i in m.PROTECTED:
            rows.append(dict(id=i,split='historical_held_retention',arms={a:dict(finish='eos') for a in m.ARMS}))
            v[i]={a:dict(role='NA',facts='PASS',note='synthetic fact') for a in m.ARMS}
        for k,split in [('h','hold'),('fit','fit')]:
            for role in ('request','future'):
                i=k+':'+role; rows.append(dict(id=i,split=split,role=role,base_id=k,arms={a:dict(finish='eos') for a in m.ARMS}))
                v[i]={a:dict(role='PASS' if a=='contrast' or role=='future' else 'FAIL',facts='PASS',note='synthetic role') for a in m.ARMS}
        return rows,v
    def test_screen(self):
        r,v=self.labels(); x=m.screen(r,v)
        self.assertTrue(x['contrast']['advance_broad_eval']);self.assertFalse(x['ce']['advance_broad_eval']);self.assertEqual(x['contrast']['incremental_strict_vs_ce'],['h'])
        v[next(iter(m.PROTECTED))]['contrast']['facts']='HOLD'; self.assertFalse(m.screen(r,v)['contrast']['advance_broad_eval'])
    def test_no_fit_credit(self):
        r,v=self.labels(); v['h:request']['contrast']['role']='FAIL';self.assertFalse(m.screen(r,v)['contrast']['advance_broad_eval'])
    def test_frozen_baseline(self):
        r,v=self.labels();v[next(iter(m.PROTECTED))]['fusion']['facts']='HOLD'
        with self.assertRaises(AssertionError):m.screen(r,v)
    def test_missing_verdict(self):
        r,v=self.labels();del v['h:request'];
        with self.assertRaises(AssertionError):m.screen(r,v)
    def test_truncated(self):
        r,v=self.labels();r[-1]['arms']['contrast']['finish']='length'
        with self.assertRaises(AssertionError):m.screen(r,v)
    def test_raw_and_request(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);run=root/'run';base=run/'fusion';base.mkdir(parents=True)
            row=dict(id='x',direction='my-zh',prompt_ids=[1,2]); req=dict(prompt=[1,2],temperature=0,top_k=1); resp=dict(content='x',tokens=[3,4]); recs=[]
            for i in range(2):
                q=base/str(i);q.mkdir();m.dump(q/'request.json',req);m.dump(q/'response.json',resp);(q/'server.log').write_text('test')
                recs.append(dict(id='x',direction='my-zh',model_sha256='m',request_directory=str(i),text='x',raw_tokens=[3,4],finish='eos',repeat=bool(i),**{k:m.sha(q/n) for n,k in [('request.json','request_sha256'),('response.json','response_sha256'),('server.log','server_log_sha256')]}))
            j=base/'runs.jsonl';j.write_text('\n'.join(map(json.dumps,recs)));m.dump(run/'result.json',dict(rows=1,metrics={'fusion':dict(model_sha256='m',journal_sha256=m.sha(j))}));m.dump(run/'complete.json',dict(result_sha256=m.sha(run/'result.json')))
            files={};self.assertEqual(set(m.load_arm(run,'fusion',[row],'m',files,root)),{'x'});self.assertEqual(len(files),6)
            with self.assertRaises(AssertionError):m.load_arm(run,'fusion',[dict(row,prompt_ids=[9])],'m',{},root)
            (base/'0'/'server.log').write_text('changed')
            with self.assertRaises(AssertionError):m.load_arm(run,'fusion',[row],'m',{},root)
if __name__=='__main__':unittest.main(verbosity=2)
