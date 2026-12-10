import sys,unittest,tempfile,hashlib
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/'scripts/r38_r2/l01/reference_eval'))
from reference_adapter import callbacks,final_checkpoint_pins
from request_registry import ARMS
class TestAdapter(unittest.TestCase):
    def test_exact_original_callback_and_scoring(self):
        seen=[]
        class Original:
            def greedy(self,*args):seen.append(args);return [4],'EOS',5
        class Tok:
            def decode(self,ids,**kwargs):seen.append((ids,kwargs));return 'fixture'
        def metric(hyp,ref):seen.append((hyp,ref));return {'chrf2pp':44}
        greedy,dec,score=callbacks(Original(),'m','decode','adapter','arm',Tok(),'reference',metric)
        self.assertEqual(greedy([1,2],16,120025),([4],'EOS',5))
        self.assertEqual(score(dec([4])),44)
        self.assertEqual(seen,[('m','decode','adapter','arm',[1,2],16,120025),([4],{'skip_special_tokens':True,'clean_up_tokenization_spaces':False}),('fixture','reference')])
    def test_all_five_final_checkpoint_gate(self):
        with tempfile.TemporaryDirectory() as t:
            s=Path(t);p={'arms':[dict(id=k,updates=22 if k!='FUSION_OFF' else 0) for k in ARMS]}
            pins={}
            for k in ARMS[:-1]:
                d=s/'runs'/k;d.mkdir(parents=True);(d/'22.pt').write_bytes(k.encode());pins[k]=hashlib.sha256(k.encode()).hexdigest()
            def contiguous(d,a):return [{'checkpoint_sha256':pins[a['id']]}]*22
            self.assertEqual(final_checkpoint_pins(s,p,contiguous),pins)
            with self.assertRaises(ValueError):final_checkpoint_pins(s,p,lambda *_:[])
            (s/'runs'/ARMS[0]/'22.pt').write_bytes(b'edited')
            with self.assertRaises(ValueError):final_checkpoint_pins(s,p,contiguous)
