"""Summarize actual named CUDA kernel activity from a profiler SQLite export.
No profiler invocation. No kernel identity inferred from module/address or env.
Use on a separately admitted normal (observer off) graph-enabled trace.
"""
import collections,hashlib,json,pathlib,sqlite3,sys,tempfile
P=pathlib.Path
def need(v,m):
 if not v:raise ValueError(m)
def read(p):
 need(p.is_file(),"profiler export missing")
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(4<<20),b""):h.update(b)
 with sqlite3.connect(p.resolve().as_uri()+"?mode=ro&immutable=1",uri=True) as c:
  tables={r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")}
  table=next((n for n in ("CUPTI_ACTIVITY_KIND_KERNEL","CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL") if n in tables),None)
  need(table is not None and "StringIds" in tables,"unsupported export schema; inspect actual profiler output")
  cols={r[1] for r in c.execute(f"PRAGMA table_info({table})")}
  need({"start","end","demangledName"}<=cols,"actual kernel timing/name columns required")
  select="k.start,k.end,s.value"+(",k.graphNodeId" if "graphNodeId" in cols else ",NULL")
  rows=c.execute(f"SELECT {select} FROM {table} k LEFT JOIN StringIds s ON s.id=k.demangledName")
  kernels=collections.defaultdict(lambda:dict(count=0,total_duration_ns=0,graph_node_count=0))
  for start,end,name,graph in rows:
   need(name and end>=start,"named measured kernel activity")
   r=kernels[name];r["count"]+=1;r["total_duration_ns"]+=end-start;r["graph_node_count"]+=bool(graph)
  need(kernels,"no actual CUDA kernel activities")
  # Evidence is exact names and activity counts, not a guessed fusion label.
  return dict(status="ACTUAL_NAMED_KERNEL_ACTIVITY_NOT_FUSION_ACCEPTANCE",profiler_export_sha256=h.hexdigest(),table=table,graph_node_column="graphNodeId" in cols,total_kernel_activities=sum(r["count"] for r in kernels.values()),kernel_names=[dict(name=n,**r) for n,r in sorted(kernels.items(),key=lambda x:(-x[1]["count"],x[0]))],limitations="Match exact reported kernel names against pinned vendor implementation in the subsequent review. A graph node column/count is not proof of all graph replay behavior. Duration sums are not wall-clock latency.")
def selftest():
 with tempfile.TemporaryDirectory() as d:
  p=P(d)/"trace.sqlite"
  with sqlite3.connect(p) as c:
   c.executescript("CREATE TABLE StringIds(id INTEGER,value TEXT); CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start INTEGER,end INTEGER,demangledName INTEGER,graphNodeId INTEGER); INSERT INTO StringIds VALUES(1,'example_kernel'),(2,'example_graph_kernel'); INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(1,5,1,0),(6,9,1,0),(10,17,2,4);")
  r=read(p);assert r["total_kernel_activities"]==3 and r["kernel_names"][0]["count"]==2 and r["kernel_names"][1]["graph_node_count"]==1
  print("PASS named CUDA activity and graph node summary on illustrative profiler schema; no actual profiling")
if __name__=="__main__":
 if sys.argv[1:]==["--selftest"]:selftest()
 elif len(sys.argv)==2:print(json.dumps(read(P(sys.argv[1])),sort_keys=True,indent=2))
 else:raise SystemExit("read-only profiler export summary")
