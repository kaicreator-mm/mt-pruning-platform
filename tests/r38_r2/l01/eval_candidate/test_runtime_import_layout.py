import sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/'scripts/r38_r2/l01/eval_candidate'))
from runtime_identity import import_layout
class TestRuntimeLayout(unittest.TestCase):
    def test_effective_base_site_and_path(self):
        with tempfile.TemporaryDirectory() as t:
            r=Path(t);base=r/'base';std=base/'lib/python3.10';v=r/'venv/lib/python3.10/site-packages';b=std/'site-packages';s=r/'candidate'
            for d in (v,b,s):d.mkdir(parents=True)
            path=[s,std.parent/'python310.zip',std,std/'lib-dynload',v,b]
            roots,actual=import_layout(std,v,base,s,path,[v,b])
            self.assertEqual(roots,[v,b]);self.assertEqual(actual,path[1:])
            for entries,declared in [(path[:-1],[v]),(path+[r/'extra'],[v,b]),(path,[b,v])]:
                with self.assertRaises(ValueError):import_layout(std,v,base,s,entries,declared)
