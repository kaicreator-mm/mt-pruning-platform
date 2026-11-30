"""Adaptive active count, on previously captured routing states only."""
import gzip,hashlib,json,math,statistics,collections,sys,pathlib
p=pathlib.Path(sys.argv[1]);b=p.read_bytes()
assert hashlib.sha256(b).hexdigest()=="37d17e0f0ed5c8b89324bf6796cdbee9c07e6b4d029bf9722a0751e60ba14dae"
a=json.loads(gzip.decompress(b));assert len(a)==564
out={}
for model in ("full128","compact96"):
 out[model]={}
 for t in (.8,.85,.9,.92,.95,.97):
  rows=[]
  for rid,l,h,ids,s,p,w in a:
   if not rid.startswith(model+"/"):continue
   idx=sorted(range(8),key=lambda i:(-s[i],ids[i]));p=[p[i] for i in idx];total=math.fsum(p)
   k=next(k for k in range(4,9) if math.fsum(p[:k])/total>=t-1e-12)
   rows.append((rid.split("/")[1],k,math.fsum(p[:k])/total))
  assert len(rows)==282
  mean=statistics.mean(x[1] for x in rows)
  out[model][str(t)]=dict(mean_k=mean,expert_call_reduction=1-mean/8,counts=dict(sorted(collections.Counter(x[1] for x in rows).items())),mean_retained_mass=statistics.mean(x[2] for x in rows),by_direction_mean_k={d:statistics.mean(x[1] for x in rows if x[0]==d) for d in sorted({x[0] for x in rows})})
print(json.dumps(dict(status="STATIC_ROUTING_STATE_SIMULATION_NOT_RUNTIME_OR_QUALITY",source_sha256=hashlib.sha256(b).hexdigest(),min_k=4,max_k=8,models=out,limitations="564 exposed final-decode routing states, 282 per model; no K64 trace, no adaptive forward, no actual speed measured. Expert call reduction does not equal total inference speedup."),sort_keys=True,indent=2))
