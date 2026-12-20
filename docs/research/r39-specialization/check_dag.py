import json
from graphlib import TopologicalSorter
from pathlib import Path

plan = json.loads(Path(__file__).with_name("task-dag.json").read_text(encoding="utf-8"))
by_id = {n["id"]: n for n in plan["nodes"]}
graph = {k: n["after_terminal"] for k, n in by_id.items()}
assert len(by_id) == len(plan["nodes"]) == plan["node_count"] == 19
assert sum(map(len, graph.values())) == plan["edge_count"] == 33
assert all(set(v) <= set(graph) and len(v) == len(set(v)) for v in graph.values())
assert all(n["run_if"] in plan["conditions"] for n in by_id.values())
assert set(graph) - {x for v in graph.values() for x in v} == {"Z01"}
order = tuple(TopologicalSorter(graph).static_order())
terminal = {"PASS", "COMPLETE_NEGATIVE", "BLOCKED", "FAILED_TECHNICAL", "SKIPPED_CONDITION"}


def route(n, s, f):
    deps = n["after_terminal"]
    if not all(s.get(d) in terminal for d in deps):
        return "WAIT"
    p = lambda k: s.get(k) == "PASS"
    ok = {
        "always": True,
        "all_pass": all(p(k) for k in deps),
        "data": f["qualified_data"] and any(p(k) for k in ("D01", "D02")),
        "model18": p("P02") and f["model18_ready"],
        "model7": p("P02") and f["model7_ready"],
        "teacher": p("D03") and p("P01") and f["teacher_available"],
        "kd18": p("K01") and f["usable18"],
        "kd7": p("K01") and f["usable7"],
        "engram": p("E01") and f["usable18"],
        "loop": p("D03") and f["usable18"] and f["paired_fit"],
        "loop_train": p("L01"),
        "select": f["new_candidate"] and any(p(k) for k in ("F01", "F02", "K02", "K03", "E02", "L02")),
    }
    return "RUN" if ok[n["run_if"]] else "SKIPPED_CONDITION"


def simulate(overrides=None, **facts):
    overrides = overrides or {}
    f = dict.fromkeys(("qualified_data", "model18_ready", "model7_ready",
                       "teacher_available", "usable18", "usable7",
                       "paired_fit", "new_candidate"), True)
    f.update(facts)
    s = {}
    for k in order:
        r = route(by_id[k], s, f)
        assert r != "WAIT"
        s[k] = overrides.get(k, "PASS") if r == "RUN" else r
    assert s["Z01"] == "PASS"
    return s


assert set(simulate().values()) == {"PASS"}
assert simulate({"D02": "BLOCKED"})["D03"] == "PASS"
s = simulate(model7_ready=False, usable7=False)
assert s["F02"] == "SKIPPED_CONDITION" and s["F01"] == s["K02"] == "PASS"
s = simulate(teacher_available=False)
assert s["K02"] == "SKIPPED_CONDITION" and s["L02"] == "PASS"
s = simulate({"F01": "COMPLETE_NEGATIVE", "F02": "COMPLETE_NEGATIVE",
              "E01": "COMPLETE_NEGATIVE", "L02": "COMPLETE_NEGATIVE"}, new_candidate=False)
assert s["X01"] == s["Q01"] == "SKIPPED_CONDITION"
s = simulate({"D01": "BLOCKED", "D02": "BLOCKED"}, qualified_data=False,
             usable18=False, usable7=False)
assert s["D03"] == "SKIPPED_CONDITION" and s["P01"] == "PASS"
assert simulate({"Q01": "BLOCKED"})["Q02"] == "SKIPPED_CONDITION"
assert route(by_id["Q01"], {}, {}) == "WAIT"
print("PASS 19 nodes, 33 dependencies, 8 routing checks (planning only)")
