import unittest
from termination_screen import compare_pair,compare_panel
def row(d='my-zh',key='a',score=50,eos=True,capped=False,h='x'):
    return dict(direction=d,token_record_sha256=key,reference_sha256='ref'+key,chrfpp=score,eos=eos,capped=capped,generated_tokens=20,hypothesis_sha256=h)
class Tests(unittest.TestCase):
    def test_capped_gain(self):
        p=compare_pair(row(),row(score=90,eos=False,capped=True,h='y'))
        self.assertEqual(p['diagnostic_delta'],40);self.assertIsNone(p['eligible_delta']);self.assertEqual(p['status'],'HOLD_INCOMPLETE')
    def test_no_eos(self):
        self.assertFalse(compare_pair(row(),row(eos=False))['complete_pair'])
    def test_unchanged_capped(self):
        a=row(eos=False,capped=True)
        self.assertTrue(compare_pair(a,a)['same_output']);self.assertIsNone(compare_pair(a,a)['eligible_delta'])
    def test_complete(self):
        p=compare_pair(row(),row(score=55,h='y'));self.assertEqual(p['eligible_delta'],5);self.assertFalse(p['promotion_eligible'])
    def test_same_hash_score(self):self.assertRaises(ValueError,compare_pair,row(),row(score=51))
    def test_flags(self):self.assertRaises(ValueError,compare_pair,row(),row(capped=True))
    def test_identity(self):self.assertRaises(ValueError,compare_pair,row(),row(key='b'))
    def test_panel(self):
        a=[row(),row('zh-my','b')];b=[row(),row('zh-my','b',90,False,True,'y')]
        p=compare_panel(a,b);self.assertEqual(p['directions']['my-zh']['complete'],1);self.assertEqual(p['directions']['zh-my']['incomplete'],1)
    def test_missing_direction(self):self.assertRaises(ValueError,compare_panel,[row()],[row()])
    def test_duplicate(self):self.assertRaises(ValueError,compare_panel,[row(),row()],[row()])
if __name__=='__main__':unittest.main()
