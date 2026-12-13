import unittest
from group_diagnostic import summarize
def fixture():
    a=[];b=[]
    for p in ('fresh','retention'):
        for d in ('my-zh','zh-my'):
            for i,delta in enumerate((2,6)):
                r=dict(panel=p,direction=d,group_id=p+d+str(i),token_record_sha256=p+d+str(i),reference_sha256='ref',hypothesis_sha256='base',eos=True,capped=False,generated_tokens=3,chrfpp=50,digit_multiset_diff=False)
                a.append(r);b.append(dict(r,hypothesis_sha256='candidate',chrfpp=50+delta))
    return a,b
class Tests(unittest.TestCase):
    def test_balanced(self):
        a,b=fixture();q=summarize(a,b,draws=100);r=q['panels']['fresh']['my-zh'];self.assertEqual(r['mean_group_sentence_delta_complete_only'],4);self.assertEqual(r['bootstrap_95_group_percentile'],[2,6]);self.assertFalse(q['promotion_eligible'])
    def test_group_weight(self):
        a,b=fixture();a.append(dict(a[0],token_record_sha256='extra'));b.append(dict(b[0],token_record_sha256='extra',chrfpp=56));r=summarize(a,b,draws=100)['panels']['fresh']['my-zh'];self.assertEqual(r['mean_group_sentence_delta_complete_only'],5)
    def test_incomplete(self):
        a,b=fixture();b[0].update(eos=False,capped=True);r=summarize(a,b,draws=100)['panels']['fresh']['my-zh'];self.assertIsNone(r['bootstrap_95_group_percentile']);self.assertEqual(r['incomplete_rows'],1)
    def test_cross_panel(self):
        a,b=fixture();a[4]['group_id']=b[4]['group_id']=a[0]['group_id'];self.assertRaises(ValueError,summarize,a,b)
    def test_mismatch(self):
        a,b=fixture();b[0]['group_id']='other';self.assertRaises(ValueError,summarize,a,b)
    def test_digit(self):
        a,b=fixture();b[0]['digit_multiset_diff']=True;self.assertEqual(summarize(a,b,draws=100)['panels']['fresh']['my-zh']['new_digit_errors'],1)
    def test_one_group(self):
        a,b=fixture();a[1]['group_id']=b[1]['group_id']=a[0]['group_id'];r=summarize(a,b,draws=100)['panels']['fresh']['my-zh'];self.assertIsNone(r['bootstrap_95_group_percentile'])
    def test_deterministic(self):
        a,b=fixture();self.assertEqual(summarize(a,b,draws=100),summarize(list(reversed(a)),list(reversed(b)),draws=100))
if __name__=='__main__':unittest.main()
