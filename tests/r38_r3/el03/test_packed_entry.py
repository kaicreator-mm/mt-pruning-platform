import hashlib,tempfile,time,unittest
from pathlib import Path
from packed_entry import load_packed,pin_file,verify_parser,ResourceGuard

class FakeCuda:
    def __init__(self):self.r=12000;self.a=11000;self.calls=0
    def synchronize(self):self.calls+=1
    def max_memory_reserved(self):return self.r*2**20
    def max_memory_allocated(self):return self.a*2**20

class Tests(unittest.TestCase):
    def test_denied_before_assets_or_cuda(self):
        with self.assertRaisesRegex(ValueError,'admission missing'):
            load_packed(None,authenticate=lambda:False,lease_check=lambda:self.fail('lease'),reserved_limit_mib=15000,deadline_monotonic=time.monotonic()+1)
        with self.assertRaisesRegex(ValueError,'live lease missing'):
            load_packed(None,authenticate=lambda:True,lease_check=lambda:False,reserved_limit_mib=15000,deadline_monotonic=time.monotonic()+1)
    def test_file_and_parser_pins(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'gguf';p.mkdir();f=p/'__init__.py';f.write_bytes(b'# fixture')
            h=hashlib.sha256(f.read_bytes()).hexdigest()
            self.assertEqual(pin_file(f,h,size=9),f.resolve())
            self.assertEqual(verify_parser(d,{'gguf/__init__.py':h}),Path(d).resolve())
            with self.assertRaisesRegex(ValueError,'byte count'):pin_file(f,h,size=1)
            with self.assertRaisesRegex(ValueError,'hash'):pin_file(f,'0'*64)
            (p/'extra.py').touch()
            with self.assertRaisesRegex(ValueError,'coverage'):verify_parser(d,{'gguf/__init__.py':h})
    def test_resource_bounds_and_lease(self):
        c=FakeCuda();live=[True]
        g=ResourceGuard(c,lambda:live[0],reserved_limit_mib=15000,deadline_monotonic=time.monotonic()+20)
        self.assertEqual(g()['peak_reserved_mib'],12000)
        c.r=15001
        with self.assertRaisesRegex(ValueError,'peak memory'):g()
        n=c.calls;live[0]=False
        with self.assertRaisesRegex(ValueError,'lease lost'):g()
        self.assertEqual(c.calls,n)
    def test_deadline_and_invalid_cap(self):
        c=FakeCuda()
        with self.assertRaisesRegex(ValueError,'reserved limit'):ResourceGuard(c,lambda:True,reserved_limit_mib=15001,deadline_monotonic=time.monotonic()+1)
        g=ResourceGuard(c,lambda:True,reserved_limit_mib=15000,deadline_monotonic=time.monotonic()-1)
        with self.assertRaisesRegex(ValueError,'deadline'):g()
        self.assertEqual(c.calls,0)
