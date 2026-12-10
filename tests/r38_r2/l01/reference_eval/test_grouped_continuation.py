import sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/'scripts/r38_r2/l01/reference_eval'))
from grouped_continuation import *
class TestGrouped(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.prompt=[1,2,3];self.seg=Segments(Path(self.temp.name)/'segments',dict(prompt_ids_sha256=sha(self.prompt),routed_expert_visits_per_token=376),limit=640,eos=EOS)
        self.seg.create();self.mem=lambda:dict(peak_allocated_mib=10000,peak_reserved_mib=11000)
        self.group=dict(start_decision=0,end_decision_exclusive=32,segments=2,max_segment_scenario_seconds=600.)
    def greedy(self,ids,n,eos):return [4]*n,'LENGTH',376*(n*len(ids)+n*(n-1)//2)
    def test_two_segments_one_group_and_continuation(self):
        seen=[]
        def call(ids,n,eos):seen.append(len(ids));return self.greedy(ids,n,eos)
        x=run_group(self.seg,self.prompt,self.group,call,self.mem,lambda:10000,clock=lambda:0)
        self.assertEqual(seen,[3,19]);self.assertIsNone(x['terminal']);self.assertEqual(self.seg.state()['segments'],2)
        g=dict(start_decision=32,end_decision_exclusive=48,segments=1,max_segment_scenario_seconds=600.)
        def end(ids,n,eos):return [7],'EOS',376*(2*len(ids)+1)
        x=run_group(self.seg,self.prompt,g,end,self.mem,lambda:10000,clock=lambda:0,score=lambda _:60.,decode=lambda _: 'test')
        self.assertEqual(x['terminal']['stop'],'EOS');self.assertEqual(len(x['terminal']['prediction_tokens']),33)
    def test_no_lease_time_no_attempt(self):
        with self.assertRaises(ValueError):run_group(self.seg,self.prompt,self.group,self.greedy,self.mem,lambda:1000,clock=lambda:0)
        self.assertEqual(self.seg.state()['segments'],0)
    def test_failed_segment_consumed(self):
        with self.assertRaises(ValueError):run_group(self.seg,self.prompt,self.group,lambda *_:([4]*16,'LENGTH',1),self.mem,lambda:10000,clock=lambda:0)
        with self.assertRaises(ValueError):self.seg.state()
    def test_release_and_prior_binding(self):
        prior=manifest(self.seg);att=dict(batch='b',prior_manifest_sha256=sha(prior),prompt_tokens=3)
        x=run_group(self.seg,self.prompt,self.group,self.greedy,self.mem,lambda:10000,clock=lambda:0)
        w=dict(attempt_sha256=sha(att),batch='b',lease='l',manifest=x['manifest'],segments=x['segments'],terminal_sha256=None,memory=self.mem(),load_inclusive_seconds=30)
        rr=[dict(event='release',unit='l',batch='b',project='mt-pruning-platform',kind='gpu',rc=0,tree_terminated=True,wall_ms=40000)]
        z=reconcile(self.seg,self.group,att,w,rr,prior,sha(prior));self.assertEqual(z['actual_decisions'],32)
        with self.assertRaises(ValueError):reconcile(self.seg,self.group,att,w,[],prior,sha(prior))
        with self.assertRaises(ValueError):reconcile(self.seg,self.group,att,w,rr,prior,'a'*64)
    def test_aggregate_cap(self):
        budget(0,383,192,7679,122879,completed=191)
        with self.assertRaises(ValueError):budget(0,384,1,0,0,completed=0)
        with self.assertRaises(ValueError):budget(WALL_CAP-1,0,1,0,0,completed=0)

    def test_minimum_completion_capacity(self):
        with self.assertRaises(ValueError):budget(1000,383,100,100,1000,completed=99)
        budget(1000,291,100,100,1000,completed=99)
        with self.assertRaises(ValueError):budget(1000,292,100,100,1000,completed=99)
        with self.assertRaises(ValueError):budget(1000,0,100,100,1000,completed=100)

    def test_observed_projection_only_at_matched_boundary(self):
        self.assertEqual(progress(100,6,6)['observed_projection_leases'],192)
        with self.assertRaises(ValueError):progress(100,13,6)
        with self.assertRaises(ValueError):progress(WALL_CAP/16,6,6)
        self.assertEqual(progress(100,13,7)['completed_requests'],7)
