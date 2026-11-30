"""Preparation-only streaming byte transformation, synthetic selftests; not a real launcher."""
import hashlib,io,struct,math
def need(x,m):
 if not x:raise ValueError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def patch_stream(src,dst,regions,expected_size,chunk=4<<20):
 """Copy exact input with fixed-size replacements. Hash input, expected output.
 Caller must independently validate header, mask, source identity, locks and storage."""
 need(expected_size>0 and chunk>0,"bounds")
 hs=hashlib.sha256();ho=hashlib.sha256();position=0
 def copy(n):
  nonlocal position
  while n:
   b=src.read(min(n,chunk));need(bool(b),"short input");dst.write(b);hs.update(b);ho.update(b);position+=len(b);n-=len(b)
 for offset,before,after in regions:
  need(type(offset)==int and position<=offset and len(before)==len(after)>0 and offset+len(before)<=expected_size,"invalid region")
  copy(offset-position);b=src.read(len(before));need(b==before,"source region mismatch")
  hs.update(b);ho.update(after);dst.write(after);position+=len(b)
 copy(expected_size-position);need(src.read(1)==b"","extra source bytes")
 return hs.hexdigest(),ho.hexdigest()
def selftest():
 b=b"header"+struct.pack("<4f",.1,.2,.3,.4)+b"tail";old=b[6:22];a=bytearray(old);struct.pack_into("<f",a,4,-math.inf)
 dst=io.BytesIO();h,o=patch_stream(io.BytesIO(b),dst,[(6,old,bytes(a))],len(b),3)
 assert h==sha(b) and o==sha(b[:6]+a+b[22:]) and dst.getvalue()==b[:6]+a+b[22:]
 d=io.BytesIO();assert patch_stream(io.BytesIO(b),d,[],len(b))==(sha(b),sha(b)) and d.getvalue()==b
 for regions,size in (([(6,b"bad",b"new")],len(b)), ([(6,old,bytes(a)),(7,b"x",b"y")],len(b)), ([],len(b)-1),([],len(b)+1), ([(6,old,b"x")],len(b))):
  try:patch_stream(io.BytesIO(b),io.BytesIO(),regions,size,3)
  except ValueError:pass
  else:raise AssertionError("negative accepted")
 print("PASS streaming patch/no-op and 5 negative cases; no real files or models opened")
if __name__=="__main__":selftest()
