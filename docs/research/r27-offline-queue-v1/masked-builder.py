"""R27 preparation: exact streaming masked artifact builder, synthetic CLI only."""
import hashlib, pathlib, json, struct, os, math, shutil, tempfile, importlib.util, sys
P=pathlib.Path
sp=importlib.util.spec_from_file_location("stream_patch",P(__file__).with_name("stream-patch.py"));stream=importlib.util.module_from_spec(sp);sp.loader.exec_module(stream)
def need(v,m):
 if not v:raise ValueError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(4<<20),b""):h.update(b)
 return h.hexdigest()
def canon(o):return json.dumps(o,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def write_new(p,b):
 with p.open("xb") as f:f.write(b);f.flush();os.fsync(f.fileno())
def syncdir(p):
 fd=os.open(p,os.O_RDONLY|os.O_DIRECTORY);os.fsync(fd);os.close(fd)
def atomic_receipt(p,o):
 t=p.with_suffix(".pending");write_new(t,canon(o)+b"\n");os.link(t,p);t.unlink();syncdir(p.parent)
def identity(p):
 s=p.stat();return s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns
def regions(src,compact,slicer,mask,plan,profile):
 """Verify exact parsed headers, mapping, and planned bias bytes."""
 layers,hidden,width=profile;full=slicer.parse(src);small=slicer.parse(compact)
 slicer.profile(full,128,layers,hidden,width,8);slicer.profile(small,96,layers,hidden,width,8)
 need(sha(full["raw"])==plan["source_header_sha256"] and sha(small["raw"])==plan["compact_header_sha256"],"header identity")
 need(full["size"]==plan["source_bytes"] and small["size"]==plan["compact_bytes"],"size")
 need(set(mask)==set(map(str,range(1,layers))) and len(plan["layers"])==layers-1,"layer coverage")
 a={t["name"]:t for t in full["tensors"]};b={t["name"]:t for t in small["tensors"]}
 out=[]
 with src.open("rb") as f,compact.open("rb") as g:
  for l,rec in enumerate(plan["layers"],1):
   k=mask[str(l)];need(len(k)==96 and k==sorted(set(k)) and all(type(i)==int and 0<=i<128 for i in k),"mask")
   n=f"blk.{l}.exp_probs_b";x,y=a[n],b[n];pos=full["start"]+x["off"]
   need(rec["layer"]==l and rec["source_offset"]==pos and rec["removed_count"]==32,"planned offset")
   f.seek(pos);raw=f.read(512);g.seek(small["start"]+y["off"]);kept=g.read(384)
   need(len(raw)==512 and len(kept)==384 and sha(raw)==rec["source_bias_sha256"] and sha(kept)==rec["compact_bias_sha256"],"bias identity")
   need(all(math.isfinite(v) for v in struct.unpack("<128f",raw)) and b"".join(raw[i*4:i*4+4] for i in k)==kept,"retained bytes")
   after=bytearray(raw)
   for i in set(range(128))-set(k):struct.pack_into("<f",after,i*4,-math.inf)
   need(sha(after)==rec["proposed_bias_sha256"],"proposed bytes")
   out.append((pos,raw,bytes(after)))
 return sorted(out)
def build(src,dst_dir,patches,source_sha,source_size,reserve):
 """Caller MUST hold reviewed canonical locks and resource admission.
 Exclusive fresh directory; retain failed staging. Never overwrites source.
 Returns receipt only after full reread, source stability, exact patch values."""
 need(src==src.resolve() and src.is_file() and not src.is_symlink(),"source path")
 need(dst_dir==dst_dir.resolve() and not dst_dir.exists(),"fresh destination")
 need(src.stat().st_size==source_size and shutil.disk_usage(dst_dir.parent).free>=source_size+reserve,"size/reserve")
 original=identity(src);dst_dir.mkdir(mode=0o700);out=dst_dir/"masked.pending";published=dst_dir/"masked.gguf"
 try:
  with src.open("rb") as f,out.open("xb") as g:
   hs,expected=stream.patch_stream(f,g,patches,source_size);g.flush();os.fsync(g.fileno())
  need(hs==source_sha and identity(src)==original,"source changed/digest")
  need(out.stat().st_size==source_size and digest(out)==expected,"output reread")
  with out.open("rb") as f:
   for offset,before,after in patches:f.seek(offset);need(f.read(len(after))==after,"patch reread")
  need(identity(src)==original,"source stability")
  os.link(out,published);out.unlink();syncdir(dst_dir)
  rec=dict(status="BYTE_TRANSFORM_VERIFIED_NOT_FORWARD_EQUIVALENCE",source_sha256=hs,output_sha256=expected,bytes=source_size,regions=len(patches),untouched_bytes_verified=True)
  atomic_receipt(dst_dir/"receipt.json",rec);return rec
 except BaseException as e:
  atomic_receipt(dst_dir/"failure.json",dict(status="FAILED_PRESERVED_NOT_ADMITTED",error=type(e).__name__+": "+str(e)));raise
def selftest():
 with tempfile.TemporaryDirectory() as d:
  p=P(d).resolve();src=p/"source";raw=b"hdr"+struct.pack("<4f",1,2,3,4)+b"tail";src.write_bytes(raw);before=raw[3:19];after=bytearray(before);struct.pack_into("<f",after,4,-math.inf);patch=[(3,before,bytes(after))]
  a=build(src,p/"good",patch,sha(raw),len(raw),0);assert a["output_sha256"]==sha(raw[:3]+after+raw[19:]) and src.read_bytes()==raw
  a=build(src,p/"noop",[],sha(raw),len(raw),0);assert a["source_sha256"]==a["output_sha256"]
  cases=[(p/"good",patch,sha(raw),len(raw),0),(p/"bad-hash",patch,"0"*64,len(raw),0),(p/"bad-region",[(3,b"xxx",b"yyy")],sha(raw),len(raw),0),(p/"bad-size",patch,sha(raw),len(raw)+1,0),(p/"bad-reserve",patch,sha(raw),len(raw),1<<60)]
  for args in cases:
   try:build(src,*args)
   except ValueError:pass
   else:raise AssertionError("negative accepted")
  assert (p/"bad-hash/masked.pending").exists() and (p/"bad-hash/failure.json").exists() and not (p/"bad-hash/receipt.json").exists()
 print("PASS synthetic streaming builder, no-op byte identity, five negatives; no real construction")
if __name__=="__main__":
 need(sys.argv[1:]==["--selftest"],"REAL CLI DISABLED");selftest()
