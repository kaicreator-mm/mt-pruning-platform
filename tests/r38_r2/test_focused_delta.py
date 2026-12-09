"""Deterministic contract counterexamples, not model or performance evidence."""
import json
import math
import pathlib
import subprocess
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
D = ROOT / "docs/research/r38-r2"
DAG = json.loads((D / "task-dag.json").read_text())
DELTA = json.loads((D / "review-delta.json").read_text())
TASKS = {x["id"]: x for x in DAG["tasks"]}
C = DELTA["p1_02"]
DIRECTIONS = ("zh-my", "my-zh")
PHASES = ("pp", "tg", "training")


def native_admission(t01, l02, n05, actual_gates, independent):
    return all(x == "POSITIVE" for x in (t01, l02, n05)) and actual_gates and independent


def match_controls(params, actual_flops, useful, same_dose):
    if not useful or not same_dose:
        return False
    if set(params) != set(C["C03"]["trained_arms"]):
        return False
    if any(type(v) is not int or v <= 0 for v in params.values()):
        return False
    if any(params[k] != params["F11"] for k in ("MC", "LC")):
        return False
    if set(actual_flops) != {"F11", "LC"}:
        return False
    for d in DIRECTIONS:
        for p in PHASES:
            b = actual_flops["F11"].get((d, p))
            a = actual_flops["LC"].get((d, p))
            if b is None or a is None or not math.isfinite(b) or not math.isfinite(a) or b <= 0 or a <= 0 or abs(a-b)*100 > 5*b:
                return False
    return True


def panel_complete(arms, diag_configs, rows, diagnostic_requests, retry_requests):
    c = C["C04"]
    if len(arms) != len(set(arms)) or set(arms) != set(c["arms"]):
        return False
    if set(diag_configs) != set(c["diagnostic_configurations"]):
        return False
    if len(set(arms) | set(diag_configs)) > c["configuration_ceiling"]:
        return False
    if set(rows) != set(arms):
        return False
    expected = {(d, s, i) for d in DIRECTIONS for s, n in (("fresh", 32), ("retention", 16)) for i in range(n)}
    if any(len(v) != len(expected) or set(v) != expected for v in rows.values()):
        return False
    return diagnostic_requests == 16 and 0 <= retry_requests <= 16 and (
        len(arms)*len(expected)+diagnostic_requests+retry_requests <= c["effective_request_ceiling"]
    )


def c04_decision(comparisons, controls_matched, complete, guards, hint_equivalent_lower_cost, hint_resolved):
    if not (complete and controls_matched and hint_resolved):
        return "HOLD"
    if set(comparisons) != set(C["C04"]["required_comparators"]):
        return "HOLD"
    for fresh, retention in comparisons.values():
        if len(fresh) != 2 or len(retention) != 2 or not all(math.isfinite(v) for v in (*fresh,*retention)):
            return "HOLD"
    if not guards or hint_equivalent_lower_cost:
        return "NO_GO"
    for fresh, retention in comparisons.values():
        if min(fresh) < 0 or max(fresh) < 1 or min(retention) < 0:
            return "NO_GO"
    return "POSITIVE"


def asset_disposition(base, extras, projected_saving, credible, research_useful):
    # X01 projection is never counted as actual qualified savings.
    if min(base, extras, projected_saving) < 0:
        raise ValueError("invalid bytes")
    if credible and base + extras - projected_saving <= DELTA["p2_01"]["fusion_asset_bytes"]:
        return "PROJECTED_FEASIBLE_NOT_QUALIFIED"
    return "QUALITY_ONLY_RESEARCH" if research_useful else "NO_GO"


def adaptive_pass(calls, baseline_calls, tg, pp, quality, guards, formal_resources):
    return (calls < baseline_calls and quality and guards and formal_resources and
            ((tg >= 1.05 and pp <= 1) or (pp <= .95 and tg >= 1)))


def qualification_route(f01, q01=None):
    if f01 in ("PARTIAL_RESEARCH", "NO_GO"):
        return "NOT_RUN", "NOT_RUN"
    if f01 != "FULL_TARGET":
        return "BLOCKED_NONTERMINAL", "BLOCKED_NONTERMINAL"
    if q01 in ("NOT_RUN", "NO_GO", "FAIL"):
        return q01, "NOT_RUN"
    if q01 == "POSITIVE":
        return "POSITIVE", "ELIGIBLE_IF_SEPARATE_AUTHORITY"
    if q01 == "HOLD":
        return "HOLD", "BLOCKED_NONTERMINAL"
    return "ELIGIBLE_IF_ALL_GATES", "BLOCKED_NONTERMINAL"


class FocusedDelta(unittest.TestCase):
    def test_inherited_scope(self):
        self.assertEqual(DAG["totals"], {
            "nodes":23, "edges":53, "optimizer_steps_ceiling":19400,
            "new_free_generation_requests_ceiling":9358,
        })
        old = json.loads(subprocess.check_output(["git","show",DAG["targeted_review_delta"]["previous_head"]+":docs/research/r38-r2/task-dag.json"], cwd=ROOT))
        for a,b in zip(old["tasks"],DAG["tasks"]):
            self.assertEqual(a["id"],b["id"])
            for key in ("dependencies","write_set","review","priority","resource","branch","phase"):
                self.assertEqual(a[key],b[key],(a["id"],key))
            for key in ("optimizer_steps_all_arms","new_free_generation_requests"):
                self.assertEqual(a["cap"][key],b["cap"][key])
            if a["id"] not in ("C02","C04"):
                self.assertEqual(a["cap"]["candidate_arms"],b["cap"]["candidate_arms"])
        for p in ("product-scope.md","evidence-register.json"):
            self.assertEqual((D/p).read_bytes(),subprocess.check_output(["git","show",DAG["targeted_review_delta"]["previous_head"]+":docs/research/r38-r2/"+p],cwd=ROOT))

    def test_local_provisional_not_native(self):
        for case in [
            ("HOLD","POSITIVE","POSITIVE",True,True),
            ("POSITIVE","POSITIVE","HOLD",True,True),
            ("POSITIVE","HOLD","POSITIVE",True,True),
            ("POSITIVE","POSITIVE","POSITIVE",False,True),
            ("POSITIVE","POSITIVE","POSITIVE",True,False),
        ]:
            self.assertFalse(native_admission(*case))
        self.assertTrue(native_admission("POSITIVE","POSITIVE","POSITIVE",True,True))
        self.assertEqual(DELTA["p1_01"]["whole_native_before_c01"],"NOT_ESTABLISHED_OR_HOLD")
        for k in ("N04","N05"):
            self.assertIn("PROVISIONAL_LOCAL_PACKED_RESEARCH",TASKS[k]["acceptance"])
            self.assertIn("NOT_ESTABLISHED/HOLD",TASKS[k]["acceptance"])

    def test_explicit_configuration_arithmetic(self):
        c2,c3,c4=(C[k] for k in ("C02","C03","C04"))
        self.assertEqual(len(set(c2["recipe_preflight"]+c2["fit_interventions"]+c2["pilot_arms"])),12)
        self.assertEqual(TASKS["C02"]["cap"]["candidate_arms"],12)
        self.assertEqual(c2["pilot_main_requests"],4*2*8)
        self.assertLessEqual(c2["pilot_main_requests"]+c2["diagnostic_fit_requests_max"],256)
        self.assertEqual(len(c3["trained_arms"]),6)
        self.assertEqual(set(c3["trained_arms"]),set(C["recipe_matrix"]))
        self.assertEqual(c3["optimizer_steps_ceiling"],6*1000)
        self.assertEqual(c3["new_free_generation_requests"],0)
        self.assertEqual(set(c4["required_r1_arms"]),{"B","H","F00","F10","F01","F11"})
        self.assertEqual(set(c4["matched_controls"]),{"MC","LC"})
        self.assertEqual(set(c4["arms"]),set(c4["required_r1_arms"])|set(c4["matched_controls"]))
        self.assertEqual(len(set(c4["arms"]+c4["diagnostic_configurations"])),11)
        self.assertEqual(TASKS["C04"]["cap"]["candidate_arms"],11)
        self.assertEqual(c4["main_requests"],8*2*(32+16))
        self.assertEqual(c4["effective_request_ceiling"],768+32)
        self.assertLessEqual(c4["effective_request_ceiling"],TASKS["C04"]["cap"]["new_free_generation_requests"])
        self.assertNotIn("K128",c4["arms"])
        self.assertEqual(TASKS["Q01"]["cap"]["new_free_generation_requests"],606+3*400)

    def test_missing_replaced_or_incomplete_controls(self):
        arms=C["C04"]["arms"];diag=C["C04"]["diagnostic_configurations"]
        panel=[(d,s,i) for d in DIRECTIONS for s,n in (("fresh",32),("retention",16)) for i in range(n)]
        rows={k:list(panel) for k in arms}
        self.assertTrue(panel_complete(arms,diag,rows,16,16))
        for missing in ("H","MC","LC","F00"):
            alt=[k for k in arms if k!=missing]
            self.assertFalse(panel_complete(alt,diag,{k:rows[k] for k in alt},16,0))
        self.assertFalse(panel_complete(["K128" if k=="H" else k for k in arms],diag,rows,16,0))
        self.assertFalse(panel_complete(arms,diag[:-1],rows,16,0))
        self.assertFalse(panel_complete(arms,diag,{**rows,"MC":panel[:-1]},16,0))
        self.assertFalse(panel_complete(arms,diag,{**rows,"MC":panel[:-1]+[panel[0]]},16,0))
        self.assertFalse(panel_complete(arms,diag,rows,16,17))

    def test_genuine_matching(self):
        p={k:100 for k in C["C03"]["trained_arms"]}
        a={k:{(d,s):100 for d in DIRECTIONS for s in PHASES} for k in ("F11","LC")}
        self.assertTrue(match_controls(p,a,True,True))
        self.assertFalse(match_controls({**p,"MC":99},a,True,True))
        self.assertFalse(match_controls({**p,"LC":101},a,True,True))
        self.assertFalse(match_controls(p,{},True,True))
        self.assertFalse(match_controls(p,a,False,True))
        self.assertFalse(match_controls(p,a,True,False))
        a["LC"][("my-zh","tg")]=105
        self.assertTrue(match_controls(p,a,True,True))
        a["LC"][("my-zh","tg")]=106
        self.assertFalse(match_controls(p,a,True,True))

    def test_c04_pairwise_and_hint(self):
        c={k:((1,0),(0,0)) for k in C["C04"]["required_comparators"]}
        self.assertEqual(c04_decision(c,True,True,True,False,True),"POSITIVE")
        self.assertEqual(c04_decision(c,False,True,True,False,True),"HOLD")
        self.assertEqual(c04_decision(c,True,False,True,False,True),"HOLD")
        self.assertEqual(c04_decision(c,True,True,True,False,False),"HOLD")
        self.assertEqual(c04_decision(c,True,True,True,True,True),"NO_GO")
        self.assertEqual(c04_decision(c,True,True,False,False,True),"NO_GO")
        self.assertEqual(c04_decision({**c,"MC":((.9,0),(0,0))},True,True,True,False,True),"NO_GO")
        self.assertEqual(c04_decision({**c,"F00":((2,-.01),(0,0))},True,True,True,False,True),"NO_GO")
        self.assertEqual(c04_decision({**c,"LC":((1,1),(0,-.01))},True,True,True,False,True),"NO_GO")
        self.assertEqual(c04_decision({k:v for k,v in c.items() if k!="MC"},True,True,True,False,True),"HOLD")

    def test_capacity_not_qualified(self):
        b=DELTA["p2_01"]["fusion_asset_bytes"];m=2**20
        self.assertEqual(DELTA["p2_01"]["x01_projected_saving_bytes"],45*m)
        self.assertEqual(DELTA["p2_01"]["x01_qualified_saving_bytes"],0)
        self.assertEqual(asset_disposition(b,32*m,45*m,True,True),"PROJECTED_FEASIBLE_NOT_QUALIFIED")
        self.assertEqual(asset_disposition(b,32*m+14*m,45*m,True,True),"QUALITY_ONLY_RESEARCH")
        self.assertEqual(asset_disposition(b,128*m,45*m,True,True),"QUALITY_ONLY_RESEARCH")
        self.assertEqual(asset_disposition(b,32*m,45*m,False,True),"QUALITY_ONLY_RESEARCH")
        self.assertEqual(asset_disposition(b,256*m,45*m,True,False),"NO_GO")

    def test_adaptive_measured_gain(self):
        self.assertTrue(adaptive_pass(9,10,1.05,1,True,True,True))
        self.assertTrue(adaptive_pass(9,10,1,.95,True,True,True))
        for x in [
            (10,10,1.1,.9,True,True,True),
            (9,10,1.049,.951,True,True,True),
            (9,10,1.1,1.001,True,True,True),
            (9,10,.999,.9,True,True,True),
            (9,10,1.1,.9,False,True,True),
            (9,10,1.1,.9,True,False,True),
            (9,10,1.1,.9,True,True,False),
        ]:
            self.assertFalse(adaptive_pass(*x))

    def test_terminal_routes(self):
        self.assertEqual(qualification_route("PARTIAL_RESEARCH"),("NOT_RUN","NOT_RUN"))
        self.assertEqual(qualification_route("NO_GO"),("NOT_RUN","NOT_RUN"))
        self.assertEqual(qualification_route("HOLD"),("BLOCKED_NONTERMINAL","BLOCKED_NONTERMINAL"))
        self.assertEqual(qualification_route("FULL_TARGET","NO_GO"),("NO_GO","NOT_RUN"))
        self.assertEqual(qualification_route("FULL_TARGET","HOLD"),("HOLD","BLOCKED_NONTERMINAL"))
        self.assertEqual(qualification_route("FULL_TARGET","POSITIVE"),("POSITIVE","ELIGIBLE_IF_SEPARATE_AUTHORITY"))
        self.assertTrue(all(d["mode"]=="TERMINAL_ONLY" for d in TASKS["Z01"]["dependencies"]))


if __name__ == "__main__":
    unittest.main()
