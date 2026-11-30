"""Bounded Original96 swap proposal policy. Synthetic evidence only at this stage."""
import json,hashlib,math,sys,copy
def need(v,m):
 if not v:raise ValueError(m)
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
def maskcheck(mask):
 need(set(mask)==set(map(str,range(1,48))),"layer inventory")
 need(all(len(v)==96 and v==sorted(set(v)) and all(type(i) is int and 0<=i<128 for i in v) for v in mask.values()),"expert budget and ID")
def propose(original,loss,protection,interventions):
 """Evidence comes from a pre-frozen intervention registry, not optimizer-chosen rows after observation.
 All margin differences defined as candidate-control change in target-vs-competing token margin."""
 maskcheck(original);need(3<=len(loss)<=8 and len(protection)==4 and not(set(loss)&set(protection)),"diagnostic groups")
 need(len(set(loss))==len(loss) and len(set(protection))==4,"unique groups")
 need(0<len(interventions)<=4,"global intervention identities")
 accepted=[];seen=set()
 for e in interventions:
  layer=e["layer"];remove=e["remove"];add=e["add"];key=(layer,remove,add)
  need(type(layer) is int and 1<=layer<=47 and type(remove) is int and type(add) is int and remove in original[str(layer)] and 0<=add<128 and add not in original[str(layer)] and key not in seen,"swap identity")
  seen.add(key)
  # Each registered intervention has complete loss/protection observations, no row omission.
  r=e["rows"];need(set(r)==set(loss)|set(protection),"evidence coverage")
  need(all(type(x["same_backend_pair_verified"]) is bool and all(math.isfinite(x[k]) for k in ("cpu_margin_delta","native_margin_delta")) for x in r.values()),"paired evidence")
  consistent=all(x["same_backend_pair_verified"] and ((x["cpu_margin_delta"]>0)==(x["native_margin_delta"]>0)) and ((x["cpu_margin_delta"]<0)==(x["native_margin_delta"]<0)) for x in r.values())
  positive=[g for g in loss if r[g]["cpu_margin_delta"]>0 and r[g]["native_margin_delta"]>0]
  worst=min(min(r[g]["cpu_margin_delta"],r[g]["native_margin_delta"]) for g in protection)
  if consistent and len(positive)>=3 and worst>=-.25:
   accepted.append(dict(layer=layer,remove=remove,add=add,support=len(positive),min_protection=worst,mean_loss_gain=math.fsum(min(r[g]["cpu_margin_delta"],r[g]["native_margin_delta"]) for g in loss)/len(loss)))
 accepted.sort(key=lambda e:(-e["support"],-e["min_protection"],-e["mean_loss_gain"],e["layer"],e["remove"],e["add"]))
 # Single swaps only in this proposal: do not assume independently beneficial swaps compose.
 masks=[]
 for e in accepted[:2]:
  m=copy.deepcopy(original);k=m[str(e["layer"])];k.remove(e["remove"]);k.append(e["add"]);k.sort();maskcheck(m)
  masks.append(dict(mask=m,mask_sha256=digest(m),intervention=e,status="PROPOSED_REQUIRES_MECHANISM_AND_NATIVE_RANKING"))
 return dict(status="PROPOSED_MASKS_ONLY" if masks else "STOP_NO_SUPPORTED_INTERVENTION",base_sha256=digest(original),masks=masks,limits="At most two unique single-swap candidates frozen together, no repeated proposals/reselection; complete evidence and independent admission required. No claim of quality improvement.")
def selftest():
 base={str(l):list(range(96)) for l in range(1,48)};loss=["a","b","c"];protection=["d","e","f","g"]
 def e(layer,add,bad=False):
  return dict(layer=layer,remove=0,add=add,rows={g:dict(cpu_margin_delta=1. if g in loss else -.1,native_margin_delta=1. if g in loss else (-.3 if bad else -.1),same_backend_pair_verified=True) for g in loss+protection})
 a=propose(base,loss,protection,[e(1,96),e(2,97),e(3,98,True)])
 assert len(a["masks"])==2 and a["masks"][0]["mask"]["1"]==list(range(1,97)) and base["1"]==list(range(96))
 assert propose(base,loss,protection,[e(3,98,True)])["status"].startswith("STOP")
 for items in ([e(1,96),e(1,96)],[e(1,5)],[dict(e(1,96),rows={})]):
  try:propose(base,loss,protection,items)
  except ValueError:pass
  else:raise AssertionError("bad intervention accepted")
 print("PASS bounded single-swap candidate generation, protection and evidence negatives; no real mask proposed")
if __name__=="__main__":
 need(sys.argv[1:]==["--selftest"],"REAL CLI DISABLED");selftest()
