import copy
import unittest
from trace_analysis import analyze


def record(repeat=False):
    rows=[]
    for i in range(48):
        for j in range(2 if repeat and i==3 else 1):
            r={'layer':i,'visit':j,'metrics':{k:{'max_abs':0.00001} for k in ('input','attention_residual','normalized','output')}}
            if i:r.update(route_set_equal=True,route_overlap=8,weight_max_abs=0.,margin_full=.01,margin_other=.01)
            rows.append(r)
    return dict(repeat=repeat,observer_parity={'max_abs':0.},observer_argmax=True,full_split={'max_abs':.00001},split_rewind_replay={'max_abs':0.},full_split_argmax=True,rewind_argmax=True,per_visit=rows,rewind_per_visit=copy.deepcopy(rows))

class TraceTests(unittest.TestCase):
    def test_match(self):
        for repeat in (False,True):
            self.assertEqual(analyze(record(repeat))['status'],'SCOPED_NUMERICAL_MATCH')
    def test_first_route_and_stage(self):
        r=record(True); row=r['per_visit'][4]; row['metrics']['normalized']['max_abs']=.003;row.update(route_set_equal=False,route_overlap=7,weight_max_abs=.1);r['full_split']['max_abs']=.004
        a=analyze(r);self.assertEqual(a['status'],'FULL_SPLIT_DIVERGENCE');self.assertEqual(a['full_split_trace']['first_stage_over_tolerance']['stage'],'normalized');self.assertEqual(a['full_split_trace']['first_route_set_change']['visit'],1)
    def test_rewind(self):
        r=record();r['split_rewind_replay']['max_abs']=.003;self.assertEqual(analyze(r)['status'],'REWIND_REPLAY_DIVERGENCE')
    def test_argmax(self):
        r=record();r['full_split_argmax']=False;self.assertEqual(analyze(r)['status'],'FULL_SPLIT_DIVERGENCE')
    def test_observer(self):
        r=record();r['observer_parity']['max_abs']=.003;self.assertEqual(analyze(r)['status'],'HOLD_OBSERVER_DRIFT')
    def test_incomplete(self):
        r=record();r['per_visit'].pop();self.assertRaises(ValueError,analyze,r)
    def test_bad_routing(self):
        r=record();r['per_visit'][1]['route_overlap']=7;self.assertRaises(ValueError,analyze,r)
    def test_nan(self):
        r=record();r['per_visit'][0]['metrics']['input']['max_abs']=float('nan');self.assertRaises(ValueError,analyze,r)
    def test_no_relaxation(self):
        self.assertRaises(ValueError,analyze,record(),.003)
    def test_observer_argmax(self):
        r=record();r['observer_argmax']=False;self.assertEqual(analyze(r)['status'],'HOLD_OBSERVER_DRIFT')
    def test_bad_sequence(self):
        r=record(True);r['per_visit'][4],r['per_visit'][5]=r['per_visit'][5],r['per_visit'][4];self.assertRaises(ValueError,analyze,r)
    def test_no_formal_pass(self):
        self.assertFalse(analyze(record())['formal_pass'])

if __name__=='__main__':unittest.main()
