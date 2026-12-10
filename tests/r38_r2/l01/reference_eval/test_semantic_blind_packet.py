import unittest,json,hashlib,sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/'scripts/r38_r2/l01/reference_eval'))
from copy import deepcopy
import semantic_blind_packet as b

def fixture():
    rows=[];records=[]
    for role in ('calibration','selection'):
        for direction in b.DIRECTIONS:
            for g in range(8):
                for arm in b.ARMS:
                    i=len(rows)+1
                    r=dict(index=i,role=role,direction=direction,group=f'{role}/{direction}/{g}',arm=arm,request_sha256=b.sha_text(str(i)))
                    rows.append(r)
                    records.append(dict(r,source='source '+str(g),reference='reference '+str(g),prediction='same translation',prediction_sha256=b.sha_text('same translation'),terminal_sha256=b.sha_text('terminal'+str(i)),score=99,seconds=12))
    p=json.dumps({'rows':rows}).encode()
    return p,records,hashlib.sha256(p).hexdigest()

class TestBlind(unittest.TestCase):
    def build(self,p,r,d,key=b'x'*32,role='calibration'):
        return b.build(p,role,r,key,expected_plan_sha=d)
    def test_equal_arms_and_blinding(self):
        p,r,d=fixture();packet,m=self.build(p,r[:96],d)
        self.assertEqual(len(packet['groups']),16);self.assertEqual(len(m['mapping']),96)
        for g in packet['groups']:
            self.assertEqual(set(g),{'group_id','direction','source','reference','candidates'})
            self.assertEqual(len(g['candidates']),6)
            self.assertEqual(len({c['candidate_id'] for c in g['candidates']}),6)
            self.assertTrue(all(set(c)=={'candidate_id','translation'} for c in g['candidates']))
        self.assertNotIn('L3_LOOP',str(packet));self.assertNotIn('sha256',str(packet))
        self.assertEqual(m['packet_sha256'],b.digest(packet))
    def test_reproducibility_and_key_isolation(self):
        p,r,d=fixture();a,_=self.build(p,r[:96],d);q,_=self.build(p,list(reversed(r[:96])),d)
        self.assertEqual(a,q)
        c,_=self.build(p,r[:96],d,key=b'y'*32)
        self.assertNotEqual(a,c)
        s,_=self.build(p,r[96:],d,role='selection')
        self.assertTrue({g['group_id'] for g in a['groups']}.isdisjoint({g['group_id'] for g in s['groups']}))
    def test_reject_incomplete_duplicate_wrong_role(self):
        p,r,d=fixture()
        for x in (r[:95],r[:95]+[r[0]],r[:95]+[r[96]],r):
            with self.assertRaises(ValueError):self.build(p,x,d)
    def test_reject_drift(self):
        p,r,d=fixture()
        for field,val in [('prediction','changed'),('source','changed'),('reference','changed'),('arm','bad'),('terminal_sha256','bad'),('request_sha256','0'*64)]:
            x=deepcopy(r[:96]);x[0][field]=val
            with self.assertRaises(ValueError):self.build(p,x,d)
        with self.assertRaises(ValueError):self.build(p,r[:96],'0'*64)
        with self.assertRaises(ValueError):self.build(p,r[:96],d,key=b'short')
    def test_judgments_coverage_only(self):
        p,r,d=fixture();packet,_=self.build(p,r[:96],d)
        j=[dict(candidate_id=c['candidate_id'],judgment={'note':'synthetic only'}) for g in packet['groups'] for c in g['candidates']]
        self.assertEqual(b.bind_judgments(packet,j)['count'],96)
        self.assertEqual(b.bind_judgments(packet,j)['status'],'COVERAGE_ONLY_NOT_SEMANTIC_ACCEPTANCE')
        for x in (j[:-1],j[:-1]+[j[0]],j[:-1]+[dict(candidate_id='unknown',judgment={'note':'x'})]):
            with self.assertRaises(ValueError):b.bind_judgments(packet,x)

    def review_fixture(self):
        p,r,d=fixture()
        packet,m=self.build(p,r[:96],d)
        j=[dict(candidate_id=c['candidate_id'],judgment={'note':'synthetic only'}) for g in packet['groups'] for c in g['candidates']]
        cov=b.bind_judgments(packet,j)
        pins=dict(trusted_packet_sha=b.digest(packet),trusted_map_sha=b.digest(m),trusted_coverage_sha=b.digest(cov),expected_plan_sha=d)
        return p,packet,m,j,cov,pins
    def test_reconcile_exact_mapping(self):
        p,packet,m,j,cov,pins=self.review_fixture()
        out=b.reconcile_blind_review(p,packet,m,list(reversed(j)),cov,b'x'*32,**pins)
        self.assertEqual([r['index'] for r in out['records']],list(range(1,97)))
        self.assertEqual(out['status'],'IDENTITY_COVERAGE_ONLY_NOT_SEMANTIC_ACCEPTANCE')
        self.assertEqual(out['records'][0]['arm'],b.ARMS[0])
    def test_reconcile_rejects_post_seal_drift(self):
        p,packet,m,j,cov,pins=self.review_fixture()
        changed=deepcopy(j);changed[0]['judgment']['note']='changed'
        with self.assertRaises(ValueError):b.reconcile_blind_review(p,packet,m,changed,cov,b'x'*32,**pins)
        changed=deepcopy(m);changed['mapping'][next(iter(changed['mapping']))]['index']=999
        with self.assertRaises(ValueError):b.reconcile_blind_review(p,packet,changed,j,cov,b'x'*32,**pins)
        changed=deepcopy(packet);changed['groups'][0]['source']='changed'
        with self.assertRaises(ValueError):b.reconcile_blind_review(p,changed,m,j,cov,b'x'*32,**pins)
        with self.assertRaises(ValueError):b.reconcile_blind_review(p,packet,m,j,cov,b'y'*32,**pins)
    def test_reconcile_rejects_inconsistent_mapping_even_with_new_hash(self):
        p,packet,m,j,cov,pins=self.review_fixture()
        changed=deepcopy(m);ids=list(changed['mapping']);changed['mapping'][ids[0]],changed['mapping'][ids[1]]=changed['mapping'][ids[1]],changed['mapping'][ids[0]]
        pins['trusted_map_sha']=b.digest(changed)
        with self.assertRaises(ValueError):b.reconcile_blind_review(p,packet,changed,j,cov,b'x'*32,**pins)

    def test_end_to_end_both_roles_with_distinct_judgments(self):
        p,r,d=fixture()
        for x in r:
            x['prediction']='synthetic prediction '+str(x['index'])
            x['prediction_sha256']=b.sha_text(x['prediction'])
        results={}
        artifacts={}
        for role,records in [('calibration',r[:96]),('selection',r[96:])]:
            packet,m=self.build(p,list(reversed(records)),d,role=role)
            j=[dict(candidate_id=c['candidate_id'],judgment={'synthetic_observation':c['translation']}) for g in packet['groups'] for c in g['candidates']]
            cov=b.bind_judgments(packet,j)
            pins=dict(trusted_packet_sha=b.digest(packet),trusted_map_sha=b.digest(m),trusted_coverage_sha=b.digest(cov),expected_plan_sha=d)
            out=b.reconcile_blind_review(p,packet,m,list(reversed(j)),cov,b'x'*32,**pins)
            self.assertEqual(out['count'],96)
            for row in out['records']:
                self.assertEqual(row['judgment']['synthetic_observation'],'synthetic prediction '+str(row['index']))
                self.assertEqual(row['arm'],r[row['index']-1]['arm'])
            results[role]=out
            artifacts[role]=(packet,m,j,cov,pins)
        self.assertEqual({x['index'] for out in results.values() for x in out['records']},set(range(1,193)))
        self.assertEqual(len({x['index'] for out in results.values() for x in out['records']}),192)
        packet,m,j,cov,pins=artifacts['calibration']
        other=artifacts['selection'][1]
        with self.assertRaises(ValueError):
            b.reconcile_blind_review(p,packet,other,j,cov,b'x'*32,**dict(pins,trusted_map_sha=b.digest(other)))

if __name__=='__main__':unittest.main()
