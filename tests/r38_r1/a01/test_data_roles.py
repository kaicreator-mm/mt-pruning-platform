import copy,hashlib,importlib.util,json,pathlib,unittest
ROOT=pathlib.Path(__file__).resolve().parents[3]
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,ROOT/path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
d=module("roles","mtpruning/r38_r1/contracts/data_roles.py")
p=module("pool","scripts/r38_r1/a01/prepare_candidate_pool.py")
s=module("host","scripts/r38_r1/a01/verify_public_source_host.py")
def h(x):return hashlib.sha256(x.encode()).hexdigest()
def fixture():
    rows=[]
    for direction in ("zh-my","my-zh"):
        for role,n in [("fit",32),("pilot",8),("fresh",32),("retention",16),("calibration",8),("selection",8)]:
            for i in range(n):
                k=direction+role+str(i)
                r=dict(status="ADMITTED_RESEARCH",phase="core",role=role,direction=direction,group=k,source_id=k,protected=False,train_allowed=role=="fit")
                for field in ("source_sha256","reference_sha256","source_normalized_sha256","reference_normalized_sha256"):r[field]=h(k+field)
                if role=="fit":
                    r["target_sha256"]=h(k+"t");r["target_normalized_sha256"]=h(k+"tn")
                r.update({field:"synthetic fixture ref" for field in d.RECEIPTS})
                rows.append(r)
    return rows
class Contract(unittest.TestCase):
    def setUp(self):self.rows=fixture()
    def rejects(self,fn):
        with self.assertRaises(d.ContractError):fn()
    def test_fixture(self):self.assertEqual(d.validate_frozen_roles(self.rows)["groups"],208)
    def test_duplicate_group(self):
        self.rows[-1]["group"]=self.rows[0]["group"];self.rejects(lambda:d.validate_frozen_roles(self.rows))
    def test_reverse_source_reference(self):
        self.rows[-1]["reference_sha256"]=self.rows[0]["source_sha256"];self.rejects(lambda:d.validate_frozen_roles(self.rows))
    def test_normalized_overlap(self):
        self.rows[-1]["reference_normalized_sha256"]=self.rows[0]["target_normalized_sha256"];self.rejects(lambda:d.validate_frozen_roles(self.rows))
    def test_candidate_rejected(self):
        self.rows[0]["status"]="CANDIDATE_ONLY";self.rejects(lambda:d.validate_frozen_roles(self.rows))
    def test_unknown_custody(self):
        self.rows[0]["protected"]=None;self.rejects(lambda:d.validate_frozen_roles(self.rows))
    def test_missing_receipt(self):
        self.rows[0]["custody_exclusion_ref"]="";self.rejects(lambda:d.validate_frozen_roles(self.rows))
    def test_eval_cannot_train(self):
        self.rows[-1]["train_allowed"]=True;self.rejects(lambda:d.validate_frozen_roles(self.rows))
    def test_fit_requires_permission(self):
        self.rows[0]["train_allowed"]=False;self.rejects(lambda:d.validate_frozen_roles(self.rows))
    def test_missing_row(self):
        self.rows.pop(next(i for i,r in enumerate(self.rows) if r["role"]=="fresh"));self.rejects(lambda:d.validate_frozen_roles(self.rows))
    def test_optional_unfrozen(self):
        self.rows[-1]["phase"]="J01";self.rejects(lambda:d.validate_frozen_roles(self.rows))
    def test_actual_candidate_manifest(self):
        x=json.loads((ROOT/"docs/research/r38-r1/a01/public-candidate-pool.json").read_text())
        self.assertEqual(d.validate_public_reservation(x),{"candidate_groups":980,"assigned":528,"reserve":452,"admitted":0})
    def test_candidate_group_reuse(self):
        x=json.loads((ROOT/"docs/research/r38-r1/a01/public-candidate-pool.json").read_text())
        x["reserve"][0]["group"]=x["candidates"][0]["group"]
        self.rejects(lambda:d.validate_public_reservation(x))
    def test_cluster_transitive_both_languages(self):
        rows=[{"my":"မြန်မာစာ","zh":"甲乙丙丁戊"},{"my":"မြန်မာစာ","zh":"星期一出门"},{"my":"ရန်ကုန်","zh":"星期一出门"}]
        comps,_=p.cluster(rows);self.assertEqual(comps,[[0,1,2]])
    def test_host_overlap_exact_and_reverse_roles(self):
        c=[("a","今天去商店。"),("b","明天上学")]
        hist=[("FIT_TARGET:1","今天 去商店"),("ALT_TRAIN:2","另一回事")]
        result,_=s.overlap(c,hist);self.assertEqual([x["public_group"] for x in result],["a"]);self.assertTrue(result[0]["exact_normalized"])
    def test_host_group_any_member_collision(self):
        result,_=s.overlap([("g","不存在这个"),("g","今天去商店")],[("H","今天去商店。")]);self.assertEqual(len(result),1);self.assertEqual(result[0]["public_group"],"g")
if __name__=="__main__":unittest.main()
