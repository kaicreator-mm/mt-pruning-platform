import unittest
from attribution import analyze,ARMS
def fixture():
    return {a:[dict(direction=d,token_record_sha256=d,reference_sha256='ref'+d,hypothesis_sha256=a+d,chrfpp=s,eos=True,capped=False,generated_tokens=20,digit_multiset_diff=False) for d in ('my-zh','zh-my')] for a,s in zip(ARMS,(50,45,53,52))}
class Tests(unittest.TestCase):
    def test_interaction(self):
        p=analyze(fixture());r=p['rows'][0];self.assertEqual(r['eligible_deltas']['bare_repeat'],-5);self.assertEqual(r['eligible_deltas']['repeat_adapter'],7);self.assertEqual(r['interaction'],4);self.assertFalse(p['promotion_eligible'])
    def test_incomplete(self):
        a=fixture();a['REPEAT_ADAPTER'][0].update(eos=False,capped=True);r=analyze(a)['rows'][0];self.assertIsNone(r['interaction']);self.assertIsNone(r['eligible_deltas'])
    def test_digit_error(self):
        a=fixture();a['NONREPEAT_ADAPTER'][0]['digit_multiset_diff']=True;self.assertTrue(analyze(a)['rows'][0]['new_digit_error'])
    def test_same(self):
        a=fixture();a['REPEAT_ADAPTER']=[dict(r) for r in a['BARE_REPEAT']];self.assertTrue(analyze(a)['rows'][0]['same_output']['repeat_adapter'])
    def test_mismatch(self):
        a=fixture();a['BASE'][0]['reference_sha256']='bad';self.assertRaises(ValueError,analyze,a)
    def test_missing(self):
        a=fixture();del a['BARE_REPEAT'];self.assertRaises(ValueError,analyze,a)
    def test_duplicate(self):
        a=fixture();a['BASE'].append(a['BASE'][0]);self.assertRaises(ValueError,analyze,a)
if __name__=='__main__':unittest.main()
