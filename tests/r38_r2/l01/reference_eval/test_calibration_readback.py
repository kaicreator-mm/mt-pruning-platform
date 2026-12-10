import sys, unittest, math, tempfile
from pathlib import Path
from copy import deepcopy
sys.path.insert(0,str(Path.cwd()/'scripts/r38_r2/l01/reference_eval'))
import calibration_readback as c

def fixture():
    rows=[]
    for role in ('calibration','selection'):
        for direction in c.DIRECTIONS:
            for g in range(8):
                for arm in c.ARMS:
                    rows.append(dict(index=len(rows)+1,role=role,direction=direction,group=f'{role}/{direction}/{g}',arm=arm))
    return rows

def record(r,score=20):
    return dict(r,chrf2pp=score,prediction_sha256='a'*64,stop='EOS',semantic_guards='PENDING_INDEPENDENT_REFERENCE_REVIEW',peak_reserved_mib=11000,lease_seconds=120,max_lease_seconds=120,load_inclusive_seconds=100,decisions=16)

class CalibrationReadbackTest(unittest.TestCase):
    def test_plan_shape(self):
        rows=fixture()
        self.assertEqual(c.plan_rows({'rows':rows}),rows)
        for key,value in [('arm','wrong'),('role','selection'),('direction','zh-my'),('index',99)]:
            bad=deepcopy(rows);bad[0][key]=value
            with self.assertRaises(ValueError):c.plan_rows({'rows':bad})
    def test_complete_only_and_paired(self):
        rows=fixture()
        records=[record(r,i+10) for i,r in enumerate(rows[:6])]+[record(rows[6],100)]
        x=c.report(rows,records)
        d=x['directions']['my-zh']
        self.assertEqual(x['sealed_calibration_requests'],7)
        self.assertEqual(d['complete_matched_groups'],1)
        self.assertEqual(d['partial_group_result_counts'],[1])
        self.assertEqual(d['arms']['L3_LOOP']['mean_sentence_chrfpp'],10)
        self.assertEqual(d['paired']['L3_LOOP'],dict(mean_paired_delta=-1,wins=0,ties=0,losses=1))
        self.assertEqual(x['directions']['zh-my']['arms'],{})
    def test_direction_separation(self):
        rows=fixture()
        x=c.report(rows,[record(r,10) for r in rows[:6]]+[record(r,90) for r in rows[48:54]])
        self.assertEqual(x['directions']['my-zh']['arms']['FUSION_OFF']['mean_sentence_chrfpp'],10)
        self.assertEqual(x['directions']['zh-my']['arms']['FUSION_OFF']['mean_sentence_chrfpp'],90)
    def test_selection_and_duplicates_rejected(self):
        rows=fixture();r=record(rows[0])
        for values in ([record(rows[96])],[r,r],[dict(r,arm='FUSION_OFF')],[dict(r,role='selection')]):
            with self.assertRaises(ValueError):c.report(rows,values)
    def test_invalid_metric_terminal_and_resource(self):
        rows=fixture();r=record(rows[0])
        for k,v in [('chrf2pp',math.nan),('chrf2pp',101),('stop','FAILED'),('semantic_guards','ACCEPT'),('peak_reserved_mib',15001),('max_lease_seconds',10801),('decisions',0)]:
            with self.assertRaises(ValueError):c.report(rows,[dict(r,**{k:v})])
    def test_multiple_leases_not_single_cap(self):
        rows=fixture();r=record(rows[0])
        self.assertEqual(c.report(rows,[dict(r,lease_seconds=15000,max_lease_seconds=8000)])['sealed_calibration_requests'],1)
    def test_equivalence_independent_of_scores_and_no_digest_export(self):
        rows=fixture()
        records=[record(r,20) for r in rows[:6]]
        records[0]['prediction_sha256']='b'*64
        records[2]['chrf2pp']=30
        # Equal score can still have different text. A score is not a digest.
        records.append(dict(record(rows[6]),prediction_sha256='c'*64))
        out=c.report(rows,records)
        d=out['directions']['my-zh']
        self.assertEqual(d['decoded_text_equivalence']['L3_LOOP/L3_PAR'],dict(identical=0,changed=1,matched_groups=1))
        self.assertEqual(d['decoded_text_equivalence']['L15_18_LOOP/L15_18_PAR'],dict(identical=1,changed=0,matched_groups=1))
        self.assertEqual(d['distinct_decoded_texts_per_group_histogram'],{2:1})
        self.assertNotIn('a'*64,str(out))
        self.assertNotIn('b'*64,str(out))
        self.assertNotIn('c'*64,str(out))
        with self.assertRaises(ValueError):c.report(rows,[dict(records[0],prediction_sha256='invalid')])
    def test_empty_snapshot(self):
        rows=fixture()
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)
            self.assertEqual(c.collect(p,p,rows),[])
            self.assertEqual(c.report(rows,[])['sealed_calibration_requests'],0)

if __name__=='__main__':unittest.main()
