"""R27 prospective intervention bridge: fixed prefix, shared controls, real logits.
No model loading, protected panel selection, review issuance, or final mask selection.
The existing reviewed-decisions/mask-proposals consume the later admitted receipts.
"""
import hashlib,json,math,struct,pathlib,sys
P=pathlib.Path
ATTR="3427813e4e44137375b68b8e00edbd38e601083468efb3793fed9ff6a144f609"
FIT="5ddf4c1090e02417b805dccf63175f1b38ac824c0bea83a9aad37e9514703ef0"
VOCAB=120832; EOS=120025; BUDGET=72
def need(v,m):
 if not v:raise ValueError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def canon(x):return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def dig(x):return sha(canon(x))
def prior(attr_bytes,fit_bytes):
 need(sha(attr_bytes)==ATTR and sha(fit_bytes)==FIT,"exact exposed research")
 a=json.loads(attr_bytes);h=json.loads(fit_bytes)
 need(a["route_rows"]==41595 and a["changed_routes"]==30740 and h["candidates"]==91 and h["receipts"]==910,"actual coverage")
 # Preserve original ordering; at most one distinct layer per hypothesis so
 # the first wave measures separate interventions instead of compound swaps.
 seen=set();options=[]
 for x in a["top_restore_priority"]:
  l=x["layer"]
  if l in seen:continue
  seen.add(l);p=x["low_observed_demand_pool"][0]
  options.append(dict(layer=l,remove=p["expert"],add=x["restore"],priority_lost_mass=x["priority_lost_mass"],max_observed_removed_mass=p["max_observed_mass"],mean_replacement_mass=p["mean_replacement_mass"]))
  if len(options)==4:break
 need(len(options)==4,"four descriptive hypotheses")
 return dict(status="EXPOSED_HYPOTHESES_NOT_MASKS_OR_ADMISSION",attribution_sha256=ATTR,historical_fit_sha256=FIT,options=options,
  historical=dict(candidates=91,receipts=910,zh_my_decode_nmse_failures=h["decode_nmse_failures"],max_influence_row=max(h["row_stats_among_decode_nmse_failures"],key=lambda k:h["row_stats_among_decode_nmse_failures"][k]["mean_gap"])),
  limits="One exposed row per direction. Hypotheses are priors only; no held-out or protected data. Future independently reviewed main-panel loss/protection groups and prospective control/intervention evidence required.")
def count(loss,protection=4,diagnostic_limit=None):
 need(3<=loss<=8 and protection==4,"frozen diagnostic scope")
 n=loss+protection
 # Reuse the accepted decision-policy per-panel cap (6*n), not just global72.
 limit=min(BUDGET,6*n,diagnostic_limit if diagnostic_limit is not None else 6*n)
 k=min(4,limit//(2*n)-1)
 need(k>=1,"intervention capacity")
 return dict(loss=loss,protection=protection,groups=n,interventions=k,shared_controls=2*n,intervention_trajectories=2*n*k,total=2*n*(1+k),remaining=BUDGET-2*n*(1+k),effective_limit=limit)
def divergence(prompt,teacher,candidate):
 """Common-prefix next-token divergence of verified native generated IDs.
 Preserve EOS as a possible target/control, but do not decode it as prefix.
 Identical sequences need independently frozen protection competitor instead.
 """
 need(prompt and all(type(x) is int and 0<=x<VOCAB for x in prompt+teacher+candidate),"token IDs")
 for i,(a,b) in enumerate(zip(teacher,candidate)):
  if a!=b:
   prefix=prompt+teacher[:i];need(len(prefix)<=2048,"context")
   return dict(prefix=prefix,prefix_sha256=dig(prefix),target_token=a,competing_token=b,divergence_index=i)
 return None
def schedule(diagnostics,rows,original,ranked,driver_sha):
 """Pure preparation from already frozen main diagnostic row IDs.
 rows maps unique aligned group to its pre-frozen row/target/competitor/prefix.
 No real invocation and no change to accepted proposal policy.
 """
 need(diagnostics["status"]=="DIAGNOSTIC_PROPOSAL_ONLY","reviewed diagnostics required")
 loss=diagnostics["loss_ids"];prot=diagnostics["protection_ids"];cap=count(len(loss),len(prot),diagnostics["maximum_intervention_trajectories"])
 byid={x["row_id"]:g for g,x in rows.items()}
 need(len(byid)==len(rows)==cap["groups"] and set(byid)==set(loss+prot),"exact row coverage")
 need(set(original)==set(map(str,range(1,48))) and all(len(v)==96 and v==sorted(set(v)) for v in original.values()),"original96")
 for x in rows.values():
  need(type(x["target_token"]) is int and type(x["competing_token"]) is int and 0<=x["target_token"]<VOCAB and 0<=x["competing_token"]<VOCAB and x["target_token"]!=x["competing_token"] and len(x["prefix_sha256"])==64,"frozen score pair")
 options={}
 for x in ranked:
  l,r,a=(x[k] for k in ("layer","remove","add"))
  need(r in original[str(l)] and a not in original[str(l)] and 0<=a<128,"original ID swap")
  key=f"l{l}-remove{r}-add{a}"
  if key not in options:options[key]=dict(layer=l,remove=r,add=a)
  if len(options)==cap["interventions"]:break
 need(options,"no hypothesis")
 reg=dict(diagnostics_sha256=dig(diagnostics),driver_sha256=driver_sha,original_sha256=dig(original),loss_groups=[byid[k] for k in loss],protection_groups=[byid[k] for k in prot],rows=rows,interventions=options)
 jobs=[]
 # Controls reused across all interventions within the same row/backend.
 for g in reg["loss_groups"]+reg["protection_groups"]:
  for backend in ("cpu","native"):
   for option in (None,*options):
    jobs.append(dict(group=g,backend=backend,phase="control" if option is None else "intervention",intervention_id=option,row=rows[g],trajectory_id=f"{g}/{backend}/{option or 'control'}"))
 need(len(jobs)==2*len(rows)*(1+len(options))<=cap["effective_limit"],"finite budget")
 return dict(status="PROSPECTIVE_NOT_ADMITTED",registry=reg,jobs=jobs,trajectory_count=len(jobs),shared_controls=2*len(rows))
def margin(raw,expected_sha,prefix_len,target,competing):
 """Replay actual F32 next-token logits at last common-prefix position.
 Input must come from the independently bound process/trace manifest. No
 backend equivalence claim: caller must verify process, mask and prefix identity.
 """
 need(sha(raw)==expected_sha,"trace file hash")
 magic,pos,n,nv,c=struct.unpack_from("<Iiiii",raw)
 need(magic==0x52323731 and nv==VOCAB and 1<=n<=64 and pos>=0 and c in (0,330),"native trace header")
 need(pos<=prefix_len-1<pos+n and 0<=target<VOCAB and 0<=competing<VOCAB and target!=competing and len(raw)>=20+4*n*nv,"prefix/token coverage")
 offset=20+4*(prefix_len-1-pos)*nv
 a=struct.unpack_from("<f",raw,offset+4*target)[0];b=struct.unpack_from("<f",raw,offset+4*competing)[0]
 need(math.isfinite(a) and math.isfinite(b),"finite logits")
 return dict(target=a,competing=b,margin=a-b,trace_sha256=expected_sha,position=prefix_len-1)
def receipt(job,driver_sha,raw,expected_sha,prefix):
 """Produce raw value fields consumed by existing reviewed-decisions.proposals.
 This does not mark backend pair VERIFIED or create independent review.
 """
 row=job["row"];need(dig(prefix)==row["prefix_sha256"],"exact frozen prefix")
 values=margin(raw,expected_sha,len(prefix),row["target_token"],row["competing_token"])
 return dict(driver_sha256=driver_sha,row=row,group=job["group"],backend=job["backend"],phase=job["phase"],intervention_id=job["intervention_id"],trajectory_id=job["trajectory_id"],**values)
def selftest():
 # Normal multi-chunk prefix and actual native binary format, no huge tensors.
 orig={str(i):list(range(96)) for i in range(1,48)}
 ranked=[dict(layer=i,remove=i,add=96+i) for i in range(1,5)]
 for n in range(3,9):
  ids=[f"row-{i}" for i in range(n+4)]
  d=dict(status="DIAGNOSTIC_PROPOSAL_ONLY",loss_ids=ids[:n],protection_ids=ids[n:],maximum_intervention_trajectories=6*(n+4))
  rows={f"g{i}":dict(row_id=x,target_token=5,competing_token=7,prefix_sha256=dig([1]*130)) for i,x in enumerate(ids)}
  plan=schedule(d,rows,orig,ranked,"a"*64);assert len(plan["jobs"])==count(n)["total"] and len({j["trajectory_id"] for j in plan["jobs"]})==len(plan["jobs"])
  assert sum(j["phase"]=="control" for j in plan["jobs"])==2*(n+4)
 x=divergence([1,2],[4,5,EOS],[4,7,EOS]);assert x["prefix"]==[1,2,4] and x["target_token"]==5 and x["competing_token"]==7
 raw=bytearray(struct.pack("<Iiiii",0x52323731,128,2,VOCAB,0)+bytes(8*VOCAB))
 struct.pack_into("<f",raw,20+4*VOCAB+20,3.5);struct.pack_into("<f",raw,20+4*VOCAB+28,1.25)
 b=bytes(raw);v=receipt(plan["jobs"][0],"a"*64,b,sha(b),[1]*130)
 assert v["target"]==3.5 and v["competing"]==1.25 and v["margin"]==2.25 and v["position"]==129
 print("PASS six normal budget sizes, reused controls, first divergent prefix and actual-format multi-chunk F32 margin; no model run")
if __name__=="__main__":
 if sys.argv[1:]==["--selftest"]:selftest()
 elif sys.argv[1:]==["--prior"]:print(json.dumps(dict(prior=prior(P("attribution.json").read_bytes(),P("fit.json").read_bytes()),budget=[count(n) for n in range(3,9)]),sort_keys=True,indent=2))
 else:raise SystemExit("offline preparation only")
