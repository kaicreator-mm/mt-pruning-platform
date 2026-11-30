"""Compare exact native trace format; independent of capture implementation.
Preparation: selftest only in current task, no real inference.
"""
import argparse, pathlib, struct, json, numpy as np
P=pathlib.Path
def need(v,msg):
 if not v:raise ValueError(msg)
def read(p):
 with p.open("rb") as f:
  def take(n):
   b=f.read(n);need(len(b)==n,"truncated");return b
  def unpack(fmt):return struct.unpack("<"+fmt,take(struct.calcsize("<"+fmt)))
  magic,pos,n,nv,c=unpack("Iiiii");need(magic==0x52323731 and 0<=pos<520 and 1<=n<=64 and 1<=nv<=200000 and c in (0,330),"header")
  logits=np.frombuffer(take(n*nv*4),dtype="<f4").reshape(n,nv);need(np.isfinite(logits).all(),"logits finite")
  trace={};total=0
  for _ in range(c):
   l,=unpack("I");need(1<=l<=128,"name")
   name=take(l).decode("ascii");need(name not in trace,"duplicate")
   typ,*shape=unpack("iqqqq");size,=unpack("Q");total+=size
   need(all(1<=x<=2048 for x in shape) and size==int(np.prod(shape,dtype=np.int64)) and size<=2*1024*1024 and total<=24*1024*1024,"shape/cap")
   a=np.frombuffer(take(size*8),dtype="<f8");trace[name]=(typ,shape,a)
  need(f.read(1)==b"","trailing bytes")
 return pos,n,logits,trace
def error(a,b):
 need(a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all(),"finite same shape")
 d=a.astype("float64")-b.astype("float64")
 # per-token full-vocabulary normalized squared error; zero reference norm rejected unless exact.
 num=np.sum(d*d,axis=-1);den=np.sum(a.astype("float64")**2,axis=-1)
 need(np.all((den>0)|(num==0)),"zero reference norm")
 ratio=np.divide(num,den,out=np.zeros_like(num),where=den>0)
 return dict(max_abs=float(np.max(np.abs(d))),max_nmse=float(np.max(ratio)),argmax_mismatch=int(np.sum(a.argmax(-1)!=b.argmax(-1))),bitwise_equal=a.tobytes()==b.tobytes())
def aligned(a,b,wa,wb,orig_a,orig_b):
 a=np.asarray(a);b=np.asarray(b);wa=np.asarray(wa);wb=np.asarray(wb)
 need(a.shape==b.shape==wa.shape==wb.shape and a.ndim==2 and a.shape[1]==8,"route shape")
 need(np.isfinite(a).all() and np.isfinite(b).all() and np.isfinite(wa).all() and np.isfinite(wb).all(),"route finite")
 need(np.all((a==a.astype(int))&(a>=0)&(a<len(orig_a))) and np.all((b==b.astype(int))&(b>=0)&(b<len(orig_b))),"route range")
 need(np.all(wa>=0) and np.all(wb>=0) and np.all(np.abs(wa.sum(1)-2.826)<=1e-5) and np.all(np.abs(wb.sum(1)-2.826)<=1e-5),"weight sums")
 a=np.asarray(orig_a)[a.astype(int)];b=np.asarray(orig_b)[b.astype(int)]
 oa=np.argsort(a,axis=1);ob=np.argsort(b,axis=1)
 sa=np.take_along_axis(a,oa,axis=1);sb=np.take_along_axis(b,ob,axis=1)
 need(np.all(np.diff(sa,axis=1)>0) and np.all(np.diff(sb,axis=1)>0),"duplicate route")
 same=np.all(sa==sb,axis=1)
 w=np.abs(np.take_along_axis(wa,oa,axis=1)-np.take_along_axis(wb,ob,axis=1))
 return dict(set_mismatches=int(np.sum(~same)),order_mismatches=int(np.sum(np.any(a!=b,axis=1))),id_aligned_max_abs=float(np.max(w[same])) if np.any(same) else None,comparable_rows=int(np.sum(same)))
def compare_step(a,b,mask,width_a,width_b,*,observer_control=False):
 p,n,x,ta=a;q,m,y,tb=b;need((p,n)==(q,m),"positions")
 result=dict(position=p,tokens=n,logits=error(x,y))
 if observer_control:
  need(bool(ta)!=bool(tb),"one observer only");result["pass"]=result["logits"]["bitwise_equal"];return result
 need(len(ta)==len(tb)==330,"both traces")
 result["routes"]=[]
 for l in range(1,48):
  tag=lambda z,name:z[f"{name}-{l}"][2].reshape(n,8)
  oa=list(range(128)) if width_a==128 else mask[str(l)]
  ob=list(range(128)) if width_b==128 else mask[str(l)]
  r=aligned(tag(ta,"ffn_moe_topk"),tag(tb,"ffn_moe_topk"),tag(ta,"ffn_moe_weights_scaled"),tag(tb,"ffn_moe_weights_scaled"),oa,ob)
  result["routes"].append(dict(layer=l,**r))
 result["pass"]=result["logits"]["max_abs"]<=.001 and result["logits"]["max_nmse"]<=1e-6 and not result["logits"]["argmax_mismatch"] and all(r["set_mismatches"]==0 and r["order_mismatches"]==0 and r["id_aligned_max_abs"] is not None and r["id_aligned_max_abs"]<=1e-6 for r in result["routes"])
 return result
def selftest():
 import tempfile
 x=np.array([[0,2,3]],dtype="float32")
 assert error(x,x)["bitwise_equal"]
 assert error(x,x+.01)["max_abs"]>.001
 orig=list(range(128));compact=list(range(0,128,2))+list(range(1,64,2));compact=sorted(compact);assert len(compact)==96
 a=np.array([compact[:8]]);b=np.array([list(range(8))]);w=np.ones((1,8))*2.826/8
 assert aligned(a,b,w,w,orig,compact)["set_mismatches"]==0
 assert aligned(a,b[:,::-1],w,w,orig,compact)["order_mismatches"]==1
 with tempfile.TemporaryDirectory() as d:
  p=P(d)/"step.bin";p.write_bytes(struct.pack("<Iiiii",0x52323731,0,1,3,0)+x.tobytes());assert read(p)[0:2]==(0,1)
  p.write_bytes(p.read_bytes()+b"x")
  try:read(p)
  except ValueError:pass
  else:raise AssertionError("trailing bytes")
 for bad in (np.array([[0]*8]),np.array([[100]*8])):
  try:aligned(a,bad,w,w,orig,compact)
  except ValueError:pass
  else:raise AssertionError("invalid ID")
 print("PASS_SYNTHETIC_TRACE_PARSER_AND_ID_ALIGNED_COMPARATOR; no model equivalence claim")
if __name__=="__main__":selftest()
