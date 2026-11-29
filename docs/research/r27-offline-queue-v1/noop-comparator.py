"""Proposed exact no-op forward comparison. Synthetic CLI only."""
import pathlib,sys,importlib.util,math,array
P=pathlib.Path
sp=importlib.util.spec_from_file_location("trajectory",P(__file__).with_name("trajectory.py"));t=importlib.util.module_from_spec(sp);sp.loader.exec_module(t)
def exact(a,b,observed):
 t.need(a[0]==b[0] and a[1].tobytes()==b[1].tobytes(),"no-op logits drift")
 t.need(set(a[2])==set(b[2]) and bool(a[2])==observed,"no-op inventory")
 for k in a[2]:t.need(a[2][k].tobytes()==b[2][k].tobytes(),"no-op tensor drift "+k)
def compare(root,q,mask):
 t.need(q["trajectories"]==48 and q["observer_pairs"]==24,"queue scope")
 runs={r["run_id"]:r for r in q["runs"]};dirs=("zh-my","my-zh","zh-en","en-zh","en-my","my-en")
 manifests={}
 for d in dirs:
  for p in ("full128","noop128"):
   for m in ("off","on"):
    k=f"{p}/{d}/{m}";manifests[k]=t.inventory(root/k,runs[k])
 positions=steps=0
 for d in dirs:
  for step in runs[f"full128/{d}/on"]["steps"]:
   results={}
   for p in ("full128","noop128"):
    for m in ("off","on"):
     k=f"{p}/{d}/{m}";name=f"step-{step['step']}.bin";file=root/k/name
     t.need(t.sha(file)==manifests[k][name],"file changed")
     # Noop is unrestricted full128, not masked.
     results[p,m]=t.read(file,step,m=="on",128,mask,"full128")
    a,b=results[p,"off"],results[p,"on"]
    t.need(a[0]==b[0] and a[1].tobytes()==b[1].tobytes(),"observer drift")
   for m in ("off","on"):exact(results["full128",m],results["noop128",m],m=="on")
   positions+=step["tokens"];steps+=1
 t.need(positions==885 and steps==64,"no-op coverage")
 return dict(status="EXACT_FORWARD_NOOP_COMPARISON_NOT_INDEPENDENT_ACCEPTANCE",positions=positions,steps=steps,route_rows=positions*47,manifest=manifests)
def selftest():
 x=array.array("f",[1,2,3]);a=(3,x,{"route":array.array("d",[1,2])})
 exact(a,a,True);exact((3,x,{}),(3,x,{}),False)
 for b in ((3,array.array("f",[1,2,4]),a[2]),(3,x,{}),(3,x,{"route":array.array("d",[2,1])})):
  try:exact(a,b,True)
  except ValueError:pass
  else:raise AssertionError("no-op difference accepted")
 print("PASS exact no-op synthetic comparison +3 negatives; full 885 positions NOT_RUN")
if __name__=="__main__":
 t.need(sys.argv[1:]==["--selftest"],"REAL CLI DISABLED");selftest()
