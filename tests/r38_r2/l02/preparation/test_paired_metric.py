import unittest
import copy
import sacrebleu
from paired_metric import paired_summary, sentence_score


def fixture():
    rows=[];groups={'a':'zh-my','b':'zh-my','c':'my-zh','d':'my-zh'}
    refs={'a':'မင်္ဂလာပါ','b':'ဒီနေ့ ကျောင်းသွားမယ်။','c':'你好','d':'今天我们一起去学校。'}
    base={'a':'မင်္ဂလာပါ','b':'ကျောင်း','c':'你好','d':'学校'}
    for g,d in groups.items():
        for arm in ('base','candidate'):
            rows.append(dict(arm=arm,group=g,role='calibration',direction=d,prediction=base[g] if arm=='base' else refs[g],reference=refs[g]))
    return rows,groups


def run(rows,groups):
    return paired_summary(rows,role='calibration',control='base',candidate='candidate',expected_groups=groups)


class Tests(unittest.TestCase):
    def test_actual_metric_and_corpus(self):
        rows,groups=fixture();r=run(rows,groups)
        self.assertEqual(r['status'],'MATCHED_METRIC_ONLY_SEMANTIC_REVIEW_REQUIRED')
        for d in ('zh-my','my-zh'):
            a=[x for x in rows if x['direction']==d and x['arm']=='base']
            expected=sacrebleu.corpus_chrf([x['prediction'] for x in a],[[x['reference'] for x in a]],word_order=2).score
            out=r['directions'][d]
            self.assertAlmostEqual(out['control_corpus_chrf2pp'],expected)
            self.assertNotAlmostEqual(out['control_corpus_chrf2pp'],out['control_mean_sentence_chrf2pp'])
            self.assertAlmostEqual(out['candidate_corpus_chrf2pp'],100.)
            self.assertEqual((out['wins'],out['ties'],out['losses']),(1,1,0))
            print(d,out)
    def test_sentence_matches_l01(self):
        for hyp,ref in [('你好','你好'),('ကျောင်း','ကျောင်းသွားမယ်'),('','你好')]:
            self.assertEqual(sentence_score(hyp,ref),sacrebleu.sentence_chrf(hyp,[ref],word_order=2).score)
    def test_reject_incomplete_and_drift(self):
        rows,groups=fixture()
        for bad in (rows[:-1],rows+[rows[0]], [{**rows[0],'role':'selection'},*rows[1:]], [{**rows[0],'reference':'different'},*rows[1:]]):
            with self.assertRaises(ValueError):run(bad,groups)
    def test_no_text_or_mixed_roles(self):
        rows,groups=fixture();r=run(rows,groups)
        self.assertNotIn('你好',str(r));self.assertNotIn('မင်္ဂလာပါ',str(r))
        with self.assertRaises(ValueError):run(rows,{'a':'zh-my','b':'zh-my','c':'my-zh'})

if __name__=='__main__':unittest.main()
