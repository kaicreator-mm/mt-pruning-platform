"""Offline plan validation and routing examples. No jobs, leases or network."""
import json
from graphlib import TopologicalSorter
from pathlib import Path

PLAN = Path(__file__).with_name("task-dag.json")
TERMINAL = {"PASS", "COMPLETE_NEGATIVE", "SKIPPED_CONDITION", "BLOCKED", "FAILED_TECHNICAL"}


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def validate(plan):
    nodes = plan["nodes"]
    index = {n["id"]: n for n in nodes}
    need(len(nodes) == len(index) == 20, "missing or duplicate id")
    need(len({n["artifact"] for n in nodes}) == len(nodes), "duplicate artifact")
    graph = {k: n["after_terminal"] for k, n in index.items()}
    for k, n in index.items():
        deps = graph[k]
        need(len(set(deps)) == len(deps) and set(deps) <= index.keys(), k + " dependencies")
        need(n["run_if"] in {"always", "all_pass", "any_pass", "expert", "loop"}, k + " condition")
        need(all(n[f] for f in ("title", "resource", "work", "acceptance", "artifact", "write_scope", "review")), k)
    need(sum(map(len, graph.values())) == 34, "edge count")
    order = tuple(TopologicalSorter(graph).static_order())
    need([k for k in order if not graph[k]] == ["R00"], "unexpected root")
    need(set(graph) - {x for v in graph.values() for x in v} == {"Z01"}, "unjoined branch")
    need(set(graph["X01"]) == {"D04", "L01", "L02", "N02"}, "selection")
    need(set(graph["D04"]) == {"D01", "D02", "D03", "B02", "A03"}, "expert")
    need(set(graph["L02"]) == {"L01", "B02"}, "loop")
    return index, order


def route(n, states, facts):
    deps = n["after_terminal"]
    if not all(states.get(k) in TERMINAL for k in deps):
        return "WAIT"
    passed = {k for k in deps if states[k] == "PASS"}
    rule = n["run_if"]
    if rule == "always":
        return "RUN"
    if rule == "all_pass":
        ok = len(passed) == len(deps)
    elif rule == "any_pass":
        ok = bool(passed)
    elif rule == "expert":
        ok = {"B02", "A03"} <= passed and bool(passed.intersection(
            {"D01", "D02", "D03"}, facts.get("compatible_expert_arms", [])))
    elif rule == "loop":
        ok = ("B02" in passed and states["L01"] in {"PASS", "COMPLETE_NEGATIVE"}
              and facts.get("loop_signal_and_alignment") is True)
    else:
        raise ValueError(rule)
    return "RUN" if ok else "SKIPPED_CONDITION"


def main():
    index, order = validate(json.loads(PLAN.read_text(encoding="utf-8")))

    def simulate(overrides, **facts):
        out = {}
        for k in order:
            state = route(index[k], out, facts)
            need(state != "WAIT", k)
            out[k] = overrides.get(k, "PASS") if state == "RUN" else state
        need(out["Z01"] == "PASS", "closeout unreachable")
        return out

    neg = "COMPLETE_NEGATIVE"
    skip = "SKIPPED_CONDITION"
    full = simulate({}, compatible_expert_arms=["D03"], loop_signal_and_alignment=True)
    need(set(full.values()) == {"PASS"}, "positive")
    none = simulate(dict(D01=neg, D02=neg, D03=neg, N01=neg, L01=neg))
    need(all(none[k] == skip for k in ("D04", "N02", "L02", "X01", "Q01", "Q02")), "negative")
    one = simulate(dict(D01=neg, D02=neg, N02=neg, L01=neg), compatible_expert_arms=["D03"])
    need(one["D04"] == one["X01"] == one["Q01"] == "PASS", "single")
    fallback = simulate(dict(P01="FAILED_TECHNICAL", A01="BLOCKED", L01=neg))
    need(fallback["D04"] == fallback["Q02"] == skip and fallback["Q01"] == "PASS", "fallback")
    blocked = simulate(dict(Q01="BLOCKED"))
    need(blocked["Q02"] == skip, "no independent set")
    need(route(index["D04"], {}, {}) == "WAIT", "early start")
    need(simulate(dict(L01=neg), loop_signal_and_alignment=True)["L02"] == "PASS", "loop")
    need(simulate(dict(R00="BLOCKED"))["X01"] == skip, "baseline blocked")
    print("OK 20 nodes, 34 edges, 8 routing checks. Plan only.")
    print("One valid order:", *order)


if __name__ == "__main__":
    main()
