import unittest,json
from pathlib import Path
from segment_policy import *
class Tests(unittest.TestCase):
    def setUp(self):
        self.q=json.loads(Path("queue.json").read_text())
        self.parts=self.q["segments"]
    def test_actual_draft_no_dispatch(self):
        self.assertEqual(eligible_segments(self.parts,set()),[])
        self.assertTrue(all(x["command"] is None for x in self.parts))
    def test_blocked_loop_independent_memory(self):
        p=[dict(s,status="READY",exact_authority_verified=True,command=["fixture"]) for s in self.parts]
        self.assertEqual(eligible_segments(p,{"NG01_DONE","NG02_EXACT_AUTHORITY","A02_QUALIFIED"}),["NG02.DATA"])
    def test_direction_isolation(self):
        p=[dict(s,status="READY",exact_authority_verified=True,command=["fixture"]) for s in self.parts]
        self.assertEqual(eligible_segments(p,{"EL07_NATIVE_PASS","EL07_ZH_MY_PASS"}),["EL07.ZH_MY","EL07.MY_ZH"])
        self.assertEqual(closure_status(self.parts,{"EL07.NATIVE":"PASS","EL07.ZH_MY":"PASS","EL07.MY_ZH":"FAIL","EL07.JOIN":"PASS"},"EL07"),"HOLD")
    def test_optional_skip_requires_disposition(self):
        r={"EL04.CORE":"PASS","EL04.ATTN":"AUTHORIZED_NOT_RUN"}
        self.assertEqual(closure_status(self.parts,r,"EL04"),"HOLD")
        r["EL04.COMBO"]="AUTHORIZED_NOT_RUN"
        self.assertEqual(closure_status(self.parts,r,"EL04"),"READY_FOR_INDEPENDENT_RESULT_REVIEW")
    def test_missing_core_cannot_skip(self):
        self.assertEqual(closure_status(self.parts,{"EL04.CORE":"FAIL","EL04.ATTN":"PASS","EL04.COMBO":"PASS"},"EL04"),"HOLD")
    def test_budget_across_segments(self):
        cap=next(e["cap"] for e in self.q["entries"] if e["task"]=="EL04")
        used=dict(candidate_arms=4,optimizer_steps_all_arms=800,new_free_generation_requests=512)
        self.assertTrue(remaining_budget(cap,used,dict(candidate_arms=2,optimizer_steps_all_arms=400,new_free_generation_requests=256)))
        self.assertFalse(remaining_budget(cap,used,dict(candidate_arms=3,optimizer_steps_all_arms=400,new_free_generation_requests=256)))
    def test_no_authority_no_selection(self):
        s=dict(self.parts[0],status="READY",command=["fixture"])
        self.assertEqual(eligible_segments([s],{"NEW_EXACT_EL03_AUTHORITY"}),[])
if __name__=="__main__":unittest.main()
