"""The registered increments of the frozen Task DAG (docs/research/r39-specialization/task-dag-increments.json).

  python -I -B docs/research/r39-specialization/check_dag_increment.py

check_dag.py stays the check of version 1.0 and is not touched. Here: the frozen plan is the blob of the
planning commit; every registered increment is the file its registration hashed; it names no node twice,
counts its nodes and dependencies as registered, depends on nodes the plan holds, routes on conditions the
plan states; and the merged graph routes as the increment means it to. Planning only.
"""
import subprocess
import sys
from pathlib import Path

DOCS = Path(__file__).resolve().parent
REPO = DOCS.parents[2]
sys.path.insert(0, str(REPO / 'scripts' / 'r39_specialization'))
import common  # noqa: E402

PLANNING = '6df1fa212649d793ca30db6ca56ddadeb218a556'
frozen = subprocess.run(['git', '-C', str(REPO), 'cat-file', 'blob',
                         PLANNING + ':docs/research/r39-specialization/task-dag.json'],
                        capture_output=True, check=True).stdout
assert common.code_sha(common.PLAN) == common.sha(frozen), 'the plan of version 1.0 is not the frozen one'

checks = 0
for step in common.registered_increments():
    plan = common.load_plan()
    assert plan['increments_read'][-1] == step['id']                        # the hash and the counts were checked on the way in
    base = {n['id'] for n in common.read_json(common.PLAN)['nodes']}
    delta = common.read_json(DOCS / step['file'])
    added = [n['id'] for n in delta['nodes']]
    assert added and not base & set(added) and len(set(added)) == len(added)
    assert set(delta.get('extra_edges', {})) <= base                         # an increment may only add edges to version 1.0
    for name in added:
        node = common.node(name, plan)
        assert set(node['after_terminal']) <= base | set(added)
        assert node['run_if'] in plan['conditions'] and node['acceptance'] and node['work'] and node['artifact']
    assert subprocess.run(['git', '-C', str(REPO), 'cat-file', '-e', delta['instruction']['accepted_head'] + '^{commit}'],
                          capture_output=True).returncode == 0, 'the accepted head is not a commit of this repository'

simulate = common.simulate
plan = common.load_plan()
order = common.order(plan)
base_order = common.order(common.read_json(common.PLAN))
assert [k for k in order if k in base] == base_order, 'the order of version 1.0 moved'
assert set(simulate(plan, {}).values()) == {'PASS'}
checks += 1
s = simulate(plan, {}, teacher_source_reviewed=False)
assert s['K01A'] == s['K01C'] == s['K02D'] == s['K02B'] == 'SKIPPED_CONDITION'      # no pack: no 30B teacher, no reference arm
assert s['K01B'] == s['K01D'] == s['K01E'] == s['K02A'] == 'PASS'                   # the import, the control and the comparison need none
checks += 1
s = simulate(plan, {}, teacher30b_ready=False)
assert s['K01C'] == s['K02B'] == 'SKIPPED_CONDITION' and s['K01E'] == s['K02A'] == s['K02C'] == s['K02E'] == 'PASS'
checks += 1
s = simulate(plan, {}, multi_teacher_rule=False)
assert s['K02C'] == 'SKIPPED_CONDITION' and s['K02A'] == s['K02B'] == 'PASS'
checks += 1
s = simulate(plan, {'K01B': 'BLOCKED', 'K01C': 'BLOCKED', 'K01D': 'BLOCKED'})
assert s['K01E'] == s['K02A'] == s['K02B'] == s['K02C'] == s['K02E'] == 'SKIPPED_CONDITION' and s['K02D'] == 'PASS'
checks += 1
s = simulate(plan, {'K01': 'COMPLETE_NEGATIVE'})
assert s['K02'] == s['K03'] == 'SKIPPED_CONDITION'            # the 7B teacher of version 1.0 closes its own route only
assert s['K01A'] == s['K02D'] == s['L02B'] == 'PASS'
checks += 1
s = simulate(plan, {'L02': 'COMPLETE_NEGATIVE', 'F01': 'COMPLETE_NEGATIVE', 'F02': 'COMPLETE_NEGATIVE', 'E02': 'COMPLETE_NEGATIVE'},
             new_candidate=False)
assert s['L02B'] == 'SKIPPED_CONDITION' and s['X01'] == 'SKIPPED_CONDITION'
checks += 1
s = simulate(plan, {'F01': 'COMPLETE_NEGATIVE', 'F02': 'COMPLETE_NEGATIVE', 'E02': 'COMPLETE_NEGATIVE', 'L02': 'COMPLETE_NEGATIVE',
                    'K02': 'COMPLETE_NEGATIVE', 'K03': 'COMPLETE_NEGATIVE', 'K02B': 'COMPLETE_NEGATIVE', 'L02B': 'COMPLETE_NEGATIVE'},
             new_candidate=True)
assert s['X01'] == 'PASS', 'a candidate of an increment opens the selection'
checks += 1
node = common.node('K02A', plan)
assert common.route(node, {'F01': 'PASS', 'K01E': 'COMPLETE_NEGATIVE'},
                    dict.fromkeys(common.FACT_KEYS, True)) == 'SKIPPED_CONDITION'
assert common.route(node, {'F01': 'PASS'}, dict.fromkeys(common.FACT_KEYS, True)) == 'WAIT'
checks += 1
print('PASS increment %s: %d nodes, %d dependencies, %d routing checks (planning only)'
      % (step['id'], step['node_count'], step['edge_count'], checks))
