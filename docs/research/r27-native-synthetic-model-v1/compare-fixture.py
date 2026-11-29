"""Compare original-ID-aligned synthetic real GGUF forward traces, no model inference."""
import pathlib,json,hashlib,math,sys
import numpy as np
P=pathlib.Path;d=P(sys.argv[1]);fixture=json.loads((d/"fixture.json").read_bytes());mask={int(k):v for k,v in fixture["mask"].items()}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def need(v,m):
 if not v:raise ValueError(m)
need(sha(d/"full.gguf")==fixture["full_sha256"] and sha(d/"masked.gguf")==fixture["masked_sha256"] and sha(d/"compact.gguf")==fixture["compact"]["sha256"],"artifact identities")
def read(name,backend):
 p=d/(name+"-"+backend+".jsonl");rows=[json.loads(l) for l in p.read_text().splitlines()]
 summary=rows.pop();need(summary["rows"]==12 and summary["steps"]==9 and summary["trace_tensors"]==135 and summary["logit_max_abs"]==0 and summary["argmax_equal"],"observer no drift")
 out={}
 for x in rows:
  k=(x["step"],x["name"]);need(k not in out and math.prod(x["shape"])==len(x["values"]),"capture identity")
  out[k]=np.asarray([float(v) for v in x["values"]],dtype=np.float64).reshape(x["shape"][::-1])
 need(len(out)==135,"coverage")
 lp=d/(name+".gguf."+backend+".logits.bin");z=np.fromfile(lp,dtype="<f4");need(z.size==12*120832 and np.isfinite(z).all(),"logits")
 return out,z.reshape(12,120832).astype(np.float64),{"trace":sha(p),"logits":sha(lp),"observer":summary}
result={}
for backend in ("cpu","gpu"):
 f,lf,fr=read("full",backend);a,la,ar=read("masked",backend);b,lb,br=read("compact",backend)
 need(set(a)==set(b)==set(f),"trace keys")
 count=sets=orders=maskviol=changed=ties=0;wd=0.;detail=[];worst={}
 for step in range(9):
  for layer in (1,2):
   k=lambda n:(step,n+"-"+str(layer))
   ai=a[k("ffn_moe_topk")].reshape(-1,8).astype(int);bi=b[k("ffn_moe_topk")].reshape(-1,8).astype(int);fi=f[k("ffn_moe_topk")].reshape(-1,8).astype(int)
   need(ai.shape==bi.shape==fi.shape,"route shape");bi=np.asarray(mask[layer])[bi]
   aw=a[k("ffn_moe_weights_scaled")].reshape(-1,8);bw=b[k("ffn_moe_weights_scaled")].reshape(-1,8)
   sel=a[k("ffn_moe_probs_biased")].reshape(-1,128);csel=b[k("ffn_moe_probs_biased")].reshape(-1,96)
   excluded=sorted(set(range(128))-set(mask[layer]))
   need(np.isneginf(sel[:,excluded]).all() and np.isfinite(sel[:,mask[layer]]).all() and np.isfinite(csel).all(),"selection bias")
   for n in ("ffn_norm","ffn_moe_logits","ffn_moe_probs","ffn_moe_probs_biased","ffn_moe_out"):
    aa=a[k(n)];bb=b[k(n)]
    if n in ("ffn_moe_logits","ffn_moe_probs","ffn_moe_probs_biased"):aa=aa[...,mask[layer]]
    need(aa.shape==bb.shape and np.isfinite(aa).all() and np.isfinite(bb).all(),"aligned tensor")
    v=float(np.max(np.abs(aa-bb)));worst[n]=max(worst.get(n,0),v)
   for j,(x,y,z) in enumerate(zip(ai,bi,fi)):
    count+=1;X=set(x);Y=set(y);Z=set(z)
    maskviol+=len(X-set(mask[layer]));changed+=X!=Z;sets+=X!=Y;orders+=not np.array_equal(x,y)
    xw=dict(zip(x,aw[j]));yw=dict(zip(y,bw[j]));wd=max(wd,max((abs(xw[e]-yw[e]) for e in X&Y),default=0))
    ranked=np.sort(sel[j,mask[layer]])[::-1];tie=ranked[7]==ranked[8];ties+=tie
    if X!=Y:detail.append(dict(step=step,layer=layer,token=j,mask_ids=x.tolist(),compact_ids=y.tolist(),masked_boundary_tie=bool(tie)))
 need(count==24 and maskviol==0 and changed>0,"nonvacuous coverage")
 delta=la-lb;row_nmse=np.sum(delta**2,axis=1)/np.sum(la**2,axis=1);argmax=int(np.sum(la.argmax(1)!=lb.argmax(1)))
 result[backend]=dict(positions=12,route_rows=count,full_vs_mask_changed_sets=int(changed),masked_removed_selection=int(maskviol),masked_vs_compact_set_mismatches=int(sets),order_mismatches=int(orders),boundary_ties=int(ties),id_aligned_common_weight_max_abs=float(wd),layer_tensor_max_abs=worst,logit_max_abs=float(np.abs(delta).max()),max_row_nmse=float(row_nmse.max()),argmax_mismatches=argmax,mechanism_proposed_threshold_pass=bool(sets==0 and wd<=1e-6 and np.abs(delta).max()<=1e-3 and row_nmse.max()<=1e-6 and argmax==0),mismatches=detail,evidence={"full":fr,"masked":ar,"compact":br})
report=dict(status="SYNTHETIC_FULL_MODEL_MECHANISM_DIAGNOSTIC_ONLY",fixture_sha256=sha(d/"fixture.json"),runs=result,limits="Three-layer random-weight HY-V3, 12 artificial token IDs, GPU fusion disabled; not real checkpoint A4. Observer drift checked logits for each path, no native default dispatch proof. Threshold as proposed, not independently accepted. No production claim.")
with (d/"comparison.json").open("x") as p:json.dump(report,p,sort_keys=True,indent=2);p.write("\n")
print(json.dumps({k:{m:v for m,v in x.items() if m not in ("mismatches","evidence")} for k,x in result.items()},indent=2))
print("REPORT_SHA256",sha(d/"comparison.json"))
