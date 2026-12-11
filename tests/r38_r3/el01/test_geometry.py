import unittest,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'scripts/r38_r3/el01'))
from geometry import *
class Geometry(unittest.TestCase):
    def test_actual_source(self):
        s=(ROOT/'scripts/r32-recovery/i61_gguf_model.py').read_text()
        self.assertTrue(verify_runtime(s))
        with self.assertRaises(ValueError):verify_runtime(s.replace('topk(8','topk(7'))
    def test_actual_aggregate(self):
        s=(ROOT/'scripts/r32-recovery/i61_gguf_model.py').read_text()
        a=json.loads((ROOT/'docs/research/r38-r2/a01/final-fit110-layer-map.json').read_text())
        r=make_report(s,a)
        self.assertEqual(r['coverage']['cells'],192)
        self.assertEqual([x['window'] for x in r['window_hypotheses']],[[3,3],[15,18]])
        self.assertTrue(all(x['causal_language_function']=='UNKNOWN' for x in r['layers']))
        self.assertEqual(r['layers'][0]['tensor_count'],11)
        self.assertEqual(sum(x['tensor_count'] for x in r['layers'])+3,766)
        a['layers'][3]['causal_language_function']='ASSERTED'
        with self.assertRaises(ValueError):make_report(s,a)
    def test_payload(self):
        d=budget((3,3))
        a=d['added_tensor_payload_bytes']
        self.assertEqual(a['expert_and_shared_ffn_tied_full_nonexpert_copy'],38290688)
        self.assertEqual(a['routed_experts_only_tied_full_nonrouted_copy'],47727872)
        self.assertEqual(a['router_lora_fp32'],33792)
        self.assertEqual(a['attention_lora_fp32'],278528)
        self.assertEqual(a['both_lora_plus_norm_fp32'],329728)
        self.assertEqual(d['fp16_compact_extra_kv_bytes'],4194304)
        self.assertEqual(d['extra_routed_visits'],8)
        e=budget((15,18))
        self.assertEqual(e['fp16_compact_extra_kv_bytes'],16777216)
        self.assertEqual(e['extra_routed_visits'],32)
        self.assertEqual(e['added_tensor_payload_bytes']['both_lora_plus_norm_fp32'],4*329728)
        self.assertGreater(a['independent_upcycling_q4k_lower'],a['routed_experts_only_tied_full_nonrouted_copy'])
        self.assertGreater(a['independent_upcycling_q6k_upper'],a['independent_upcycling_q4k_lower'])
        with self.assertRaises(ValueError):budget((30,33))
    def test_fixed_dag_scope(self):
        j=json.loads((ROOT/'docs/research/r38-r3/task-dag.json').read_text())
        t=next(x for x in j['tasks'] if x['id']=='EL01')
        self.assertEqual(t['cap']['candidate_arms'],0)
        self.assertEqual(t['cap']['optimizer_steps_all_arms'],0)
        self.assertEqual(t['cap']['new_free_generation_requests'],0)
