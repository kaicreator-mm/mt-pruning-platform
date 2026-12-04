import collections as C,hashlib,json,pathlib as P,tempfile,unittest
from prepare_scale import Guard,split_source,sha,save,EOS
from assemble_approved import valid_tokens,validate_rights
from train_scale import batch_plan,microbatches,response_counts,latest_checkpoint,load_gate,self_test,hash_obj
class TestScale(unittest.TestCase):
    def test_split(self):
        a=[{"id":d+str(i),"group_id":d+str(i),"direction":d,"domain":"daily"} for d in ("zh-my","my-zh") for i in range(2000)]
        x=split_source(a);self.assertEqual(len(x),600);self.assertEqual(x,split_source(list(reversed(a))))
        self.assertEqual(sum(i.startswith("zh-my") for i in x),300)
    def test_guard(self):
        x="abcdefghijklmnopqrstuvwxyz0123456789"
        g=Guard([x]);self.assertEqual(g.check(x),"exact_overlap");self.assertEqual(g.check(x[:-1]+"a"),"near_overlap");self.assertIsNone(g.check("different"))
    def test_rights_hold(self):
        with self.assertRaises(ValueError):validate_rights({"status":"HOLD","candidate_source_sha256":"x"},"k128","x")
        with self.assertRaises(ValueError):validate_rights({"status":"CLEARED_FOR_MODEL_TRAINING","candidate_source_sha256":"x","permissions":{"source":{"allowed":True,"evidence":"fixture only"}}},"k128","x")
    def test_tokens(self):
        x={"id":"fixture","response_start":2,"input_ids":[1,2,3,4,5,6,EOS]};valid_tokens(x,320)
        with self.assertRaises(ValueError):valid_tokens({**x,"input_ids":[1,2,3,EOS,5,6,EOS]},320)
    def test_gate_denies_unreviewed(self):
        with tempfile.TemporaryDirectory() as d:
            p=P.Path(d);save(p/"plan.json",{});save(p/"ad.json",{"verdict":"HOLD"})
            with self.assertRaisesRegex(ValueError,"admission"):load_gate(p/"plan.json",sha(p/"plan.json"),p/"ad.json",sha(p/"ad.json"),p)
    def test_checkpoint_receipt(self):
        with tempfile.TemporaryDirectory() as d:
            p=P.Path(d);ck=p/"step-000050.pt";ck.write_bytes(b"fixture")
            with self.assertRaisesRegex(ValueError,"without receipt"):latest_checkpoint(p,"x","y")
            save(ck.with_suffix(".json"),{"step":50,"sha256":sha(ck),"plan_sha256":"x","schedule_sha256":"y"})
            self.assertEqual(latest_checkpoint(p,"x","y"),ck);ck.write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError,"checkpoint receipt"):latest_checkpoint(p,"x","y")
    def test_schedule_and_weights(self):
        self_test()
        a=[{"id":d+str(i),"direction":d,"input_ids":list(range(20+i*(100 if d=="zh-my" else 5))),"response_start":3} for d in ("zh-my","my-zh") for i in range(12)]
        q=batch_plan(a,127,1);ids=[r["id"] for b in q for r in b]
        self.assertEqual(len(ids),len(set(ids)));self.assertEqual(set(ids),{r["id"] for r in a})
        self.assertEqual(q,batch_plan(a,127,1))
        for b in q:
            self.assertEqual(response_counts(b),{d:sum(response_counts(m)[d] for m in microbatches(b)) for d in ("zh-my","my-zh")})
            # Unequal target-token lengths must not change the directional coefficients.
            self.assertAlmostEqual(sum(.5*response_counts(m)["zh-my"]/response_counts(b)["zh-my"] for m in microbatches(b)),.5)
            self.assertAlmostEqual(sum(.5*response_counts(m)["my-zh"]/response_counts(b)["my-zh"] for m in microbatches(b)),.5)
if __name__=="__main__":unittest.main(verbosity=2)
