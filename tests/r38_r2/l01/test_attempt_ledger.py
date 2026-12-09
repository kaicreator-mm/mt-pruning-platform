import hashlib,sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'scripts/r38_r2/l01'))
from run_packed import hash_file,durable_json,durable_checkpoint,contiguous_receipts,PLAN
class TestLedger(unittest.TestCase):
 def test_stream_hash(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp)/'bytes';b=b'abc'*3000000;p.write_bytes(b)
   self.assertEqual(hash_file(p),hashlib.sha256(b).hexdigest())
 def test_incomplete_consumed_attempt(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp);arm={'id':'A','updates':22}
   self.assertEqual(contiguous_receipts(p,arm),[])
   durable_json(p/'01.attempt.json',{'update':1})
   with self.assertRaises(AssertionError):contiguous_receipts(p,arm)
   with self.assertRaises(FileExistsError):durable_json(p/'01.attempt.json',{'update':1})
   durable_checkpoint(p/'01.pt',{'a':1})
   durable_json(p/'01.result.json',{'update':1,'arm':'A','plan_sha256':PLAN,'checkpoint_sha256':hash_file(p/'01.pt')})
   self.assertEqual(len(contiguous_receipts(p,arm)),1)
   (p/'01.pt').write_bytes(b'drift')
   with self.assertRaises(AssertionError):contiguous_receipts(p,arm)
if __name__=='__main__':unittest.main()
