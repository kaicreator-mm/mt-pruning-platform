import unittest,json,copy
from replay_panel import plan,digest,meta
def fixture():
    j={};i=0
    for k,n in [('train',6),('probe',2),('generation',1)]:
        j[k]=[]
        for d in ('my-zh','zh-my'):
            for _ in range(n):
                i+=1;j[k].append(meta({'group':str(i),'direction':d,'ids':[1,2,3],'start':1,'token_record_sha256':digest(('tok'+str(i)).encode())}))
    return j
def run(j):
    b=json.dumps(j).encode();return plan(b,digest(b))
class Tests(unittest.TestCase):
    def test_scope(self):
        p=run(fixture());self.assertFalse(p['fresh']);self.assertFalse(p['independent']);self.assertFalse(p['promotion_eligible'])
    def test_pin(self):
        self.assertRaises(ValueError,plan,b'{}')
    def test_duplicate_group(self):
        j=fixture();j['probe'][0]['group_sha256']=j['train'][0]['group_sha256'];self.assertRaises(ValueError,run,j)
    def test_duplicate_token(self):
        j=fixture();j['generation'][0]['token_record_sha256']=j['train'][0]['token_record_sha256'];self.assertRaises(ValueError,run,j)
    def test_direction(self):
        j=fixture();j['probe'][0]['direction']='zh-my';self.assertRaises(ValueError,run,j)
    def test_geometry(self):
        j=fixture();j['train'][0]['response_tokens']=512;self.assertRaises(ValueError,run,j)
    def test_unknown_field(self):
        j=fixture();j['train'][0]['role']='final';self.assertRaises(ValueError,run,j)
if __name__=='__main__':unittest.main()
