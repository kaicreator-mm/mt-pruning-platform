"""Prospective native driver integration (offline fixture tests; no real CLI).
Never calls legacy driver.inputs()/plan(), which load historical validation.
Actual external budget authority, protected confirmation custodian and native
runtime qualification are separate prerequisites."""
import hashlib,json,pathlib,importlib.util,sys,re,tempfile,types,contextlib
P=pathlib.Path
DRIVER="5239d0e66e31d188a063ac036f3e3a8d03cd1cbd0d407b83827ae8f4fb0f9c24"
PROTOCOL="f1e766db6df1335185ea37f531f4d0fc1f22fca8069d0faa60d32a3a6be383b4"
DIRS=("zh-my","my-zh","zh-en","en-zh","en-my","my-en")
def need(v,m):
 if not v:raise ValueError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def canon(x):return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False,ensure_ascii=False).encode()
def hex64(x):return isinstance(x,str) and re.fullmatch(r"[0-9a-f]{64}",x) is not None
def load(name,filename,alias,digest):
 p=P(__file__).resolve().parents[1]/filename
 if not p.is_file():p=P(__file__).with_name(alias)
 need(sha(p.read_bytes())==digest,"exact driver/protocol")
 s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def modules():
 d=load("r21driver","r21-native-greedy-driver.py","native-driver-pinned.py",DRIVER)
 p=load("r21protocol","r21-native-greedy-completion.py","native-protocol-pinned.py",PROTOCOL)
 need(p.VOCAB==120832 and p.EOS==120025,"token ABI");return d,p
def rows_for(panel,phase,proto):
 n=32 if phase=="main" else 16 if phase=="confirm" else 0
 need(n>0 and panel["phase"]==phase,"phase")
 rows=panel["rows"];groups=panel["groups"]
 need(len(groups)==len(set(groups))==n and len(rows)==n*6 and len({r["id"] for r in rows})==n*6,"complete group matrix")
 need({(r["group"],r["direction"]) for r in rows}=={(g,d) for g in groups for d in DIRS},"aligned groups")
 need(all(r["split"]=="calibration" and r["flores_split"]=="dev" for r in rows),"dev-only scope")
 for r in rows:proto.body(r["prompt_ids"])
 return rows+[next(r for r in rows if r["direction"]==d) for d in DIRS]
def bind_plan(plan,event,panel_bytes,proto):
 need(event["type"]=="start" and event["driver_sha256"]==DRIVER and event["plan_sha256"]==sha(canon(plan)) and event["input_sha256"]==sha(panel_bytes),"budget binding")
 phase=event["wave"].split("/",1)[0];rows=rows_for(json.loads(panel_bytes),phase,proto)
 need(plan["protocol_sha256"]==PROTOCOL and plan["expected_model_sha256"]==event["model_sha256"] and plan["wave"]==event["wave"] and plan["attempt_sha256"]==event["attempt_sha256"],"exact model/wave")
 need(len(rows)==event["reserved"]==plan["requests"] and plan["sample_ids"]==[r["id"] for r in rows],"request order")
 return rows
class CountedTransport:
 def __init__(self,transport,rows,proto):
  self.transport=transport;self.rows=rows;self.proto=proto;self.sent=0
 def body(self,ids):return self.proto.body(ids)
 def request_once(self,port,q,log,timeout,capture_dir):
  need(self.sent<len(self.rows) and q==self.proto.body(self.rows[self.sent]["prompt_ids"]) and capture_dir.name==f"request-{self.sent:03d}","exact request/order/budget")
  self.sent+=1
  return self.transport.request_once(port,q,log,timeout,capture_dir)
def reserve_and_execute(authority,event,review,review_pin,previous,plan,panel_bytes,driver,proto,transport,*,guard,mechanism_bytes=None):
 # Real caller must provide fixed independently admitted driver and guard under
 # canonical locks, not use this as a standalone CLI. No automatic finish/retry.
 rows=bind_plan(plan,event,panel_bytes,proto);guard()
 reservation=authority.append(event,review,review_pin,previous,mechanism_bytes=mechanism_bytes)
 need(reservation["reserved_durably"] is True and reservation["state"]["active"]==event["wave"],"durable reservation")
 counted=CountedTransport(transport,rows,proto);guard()
 driver.execute(plan,rows,counted,sha(canon(event)))
 need(counted.sent==event["reserved"],"incomplete request wave")
 return verify_native_wave(P(plan["destination"]),plan,event,panel_bytes,proto)
def expected_command(plan,port):
 need(type(port) is int and 1<=port<=65535,"server port")
 return [plan["server_binary"],"--model",plan["model"],"--n-gpu-layers","99","--n-cpu-moe","40","--ctx-size","2048","--batch-size","512","--threads","16","--parallel","1","--cache-type-k","f16","--cache-type-v","f16","--no-warmup","--host","127.0.0.1","--port",str(port),"--log-verbosity","2147483647","--temp","0","--top-k","1","--top-p","1","--seed","0","--n-predict","640"]
def verify_native_wave(dest,plan,event,panel_bytes,proto):
 rows=bind_plan(plan,event,panel_bytes,proto)
 need(dest==P(plan["destination"]) and dest==dest.resolve(),"wave path")
 need({p.name for p in dest.iterdir()}=={"run-plan.json","props.json","server.log","runs.jsonl","complete.json"}|{f"request-{i:03d}" for i in range(len(rows))} and all(not p.is_symlink() for p in dest.iterdir()),"exact wave inventory")
 need(hex64(plan["runtime_inventory_sha256"]) and hex64(plan["task_sha256"]) and event["runtime_inventory_sha256"]==plan["runtime_inventory_sha256"] and event["task_sha256"]==plan["task_sha256"],"runtime/task identity")
 raw=(dest/"runs.jsonl").read_bytes();journal=[json.loads(x) for x in raw.splitlines()];need(len(journal)==len(rows),"journal coverage")
 comp=json.loads((dest/"complete.json").read_bytes());need(comp["status"]=="NATIVE_GREEDY_RECORDS_COMPLETE_NOT_QUALITY" and comp["requests"]==len(rows) and comp["journal_sha256"]==sha(raw),"complete receipt")
 rp=json.loads((dest/"run-plan.json").read_bytes());need(all(rp[k]==v for k,v in plan.items()) and rp["actual_model_sha256"]==plan["expected_model_sha256"] and rp["model_full_hash_rechecked"] is True,"driver plan receipt")
 need(rp["admission_sha256"]==sha(canon(event)),"actual reservation")
 cmd=rp["server_command"];need(isinstance(cmd,list) and cmd.count("--port")==1,"server command")
 port=cmd[cmd.index("--port")+1];need(isinstance(port,str) and port.isdecimal() and cmd==expected_command(plan,int(port)),"exact server command")
 props=json.loads((dest/"props.json").read_bytes());need(props["model_path"]==plan["model"],"loaded model path")
 seen={};records=[]
 for idx,(j,row) in enumerate(zip(journal,rows)):
  name=f"request-{idx:03d}";p=dest/name
  need(j["id"]==row["id"] and j["direction"]==row["direction"] and j["request_directory"]==name and j["model_sha256"]==plan["expected_model_sha256"] and j["repeat"]==(row["id"] in seen),"row identity")
  need({f.name for f in p.iterdir()}=={"request.json","response.json","server.log"},"raw capture inventory")
  b={f:(p/f).read_bytes() for f in ("request.json","response.json","server.log")}
  need(all(sha(b[f])==j[k] for f,k in (("request.json","request_sha256"),("response.json","response_sha256"),("server.log","server_log_sha256"))),"raw digest")
  q=json.loads(b["request.json"]);need(q==proto.body(row["prompt_ids"]),"actual sampling request")
  response=json.loads(b["response.json"]);need(response["model"]==plan["model"] or isinstance(props.get("model_alias"),str) and response["model"]==props["model_alias"],"response model identity")
  v=proto.validate(q,response,b["server.log"].decode("utf-8",errors="strict"))
  need(all(j[k]==v[k] for k in ("text","raw_tokens","tokens","finish","timings","task","slot")),"journal vs independent replay")
  if row["id"] in seen:need(seen[row["id"]]==(v["raw_tokens"],v["text"]),"repeat")
  else:seen[row["id"]]=(v["raw_tokens"],v["text"])
  records.append(dict(row_id=row["id"],group=row["group"],direction=row["direction"],repeat=j["repeat"],native_record_sha256=sha(canon(j)),native_record=j))
 need(comp["unique_ids"]==len(seen),"unique IDs")
 return dict(status="NATIVE_WAVE_RECORDS_REPLAYED_NOT_QUALITY",requests=len(rows),journal_sha256=sha(raw),plan_sha256=sha((dest/"run-plan.json").read_bytes()),props_sha256=sha((dest/"props.json").read_bytes()),complete_sha256=sha((dest/"complete.json").read_bytes()),reservation_sha256=sha(canon(event)),records=records)
def synthetic_test():
 driver,proto=modules()
 # Run actual historical execute() control flow with synthetic fixture and fake
 # socket/server/HTTP. No subprocess or network calls to real services.
 with tempfile.TemporaryDirectory() as d:
  p=P(d);model=p/"synthetic.gguf";model.write_bytes(b"not-a-model")
  group=[f"g{i}" for i in range(32)];rows=[dict(id=g+"/"+v,group=g,direction=v,split="calibration",flores_split="dev",prompt_ids=[120000,1,2]) for g in group for v in DIRS]
  panel=canon(dict(phase="main",groups=group,rows=rows));attempt="a"*64
  dest=p/"runs";plan=dict(wave="main/teacher",attempt_sha256=attempt,protocol_sha256=PROTOCOL,server_binary=str(driver.R20/"build/bin/llama-server"),runtime_inventory_sha256="c"*64,task_sha256="b"*64,model=str(model),expected_model_sha256=sha(model.read_bytes()),destination=str(dest),requests=198,sample_ids=[x["id"] for x in rows]+[next(x["id"] for x in rows if x["direction"]==v) for v in DIRS])
  ev=dict(type="start",wave=plan["wave"],driver_sha256=DRIVER,plan_sha256=sha(canon(plan)),input_sha256=sha(panel),model_sha256=plan["expected_model_sha256"],attempt_sha256=attempt,reserved=198,runtime_inventory_sha256="c"*64,task_sha256="b"*64)
  want=bind_plan(plan,ev,panel,proto)
  class Sock:
   def __enter__(self):return self
   def __exit__(self,*a):pass
   def bind(self,a):pass
   def getsockname(self):return ("127.0.0.1",12345)
  class Child:
   def poll(self):return None
   def terminate(self):pass
   def wait(self,timeout):return 0
  class Response:
   status=200
   def __init__(self,path):self.path=path
   def __enter__(self):return self
   def __exit__(self,*a):pass
   def read(self):return json.dumps(dict(model_path=str(model),model_alias="synthetic")).encode()
  driver.socket=types.SimpleNamespace(socket=Sock);driver.subprocess=types.SimpleNamespace(Popen=lambda *a,**k:Child(),STDOUT=-2)
  driver.urlopen=lambda path,timeout:Response(path);driver.resources=lambda:{"blockers":[]}
  class Transport:
   body=staticmethod(proto.body)
   @staticmethod
   def request_once(port,q,log,timeout,capture_dir):
    t=dict(prompt_n=len(q["prompt"]),cache_n=0,predicted_n=2,prompt_ms=1.,predicted_ms=1.)
    settings={k:q[k] for k in ("temperature","top_k","top_p","min_p","seed","n_predict","stream","stop","ignore_eos","repeat_last_n","repeat_penalty","frequency_penalty","presence_penalty","dynatemp_range","dry_multiplier","mirostat","xtc_probability")}
    result=dict(stop=True,truncated=False,generation_settings=settings,timings=t,tokens=[12,120025],tokens_predicted=2,tokens_evaluated=len(q["prompt"]),stop_type="eos",content="synthetic",stopping_word="",model=str(model))
    rawlog="sampler params: \na\nb\n top_k = 1, top_p = 1.000, temp = 0.000\nslot process_toke: id 0 | task 1 | n_gen = 1, next token: 12\nslot process_toke: id 0 | task 1 | n_gen = 2, next token: 120025\nslot release: id 0 | task 1 | stop processing: n_tokens = 2, truncated = 0\n"
    b=[canon(q),canon(result),rawlog.encode()];capture_dir.mkdir()
    for n,raw in zip(("request.json","response.json","server.log"),b):(capture_dir/n).write_bytes(raw)
    return dict(response=result,verified=proto.validate(q,result,rawlog),request_sha256=sha(b[0]),response_sha256=sha(b[1]),server_log_sha256=sha(b[2]),wall_seconds=1.)
  sp=importlib.util.spec_from_file_location("budget",P(__file__).with_name("persistent-budget.py"));pb=importlib.util.module_from_spec(sp);sp.loader.exec_module(pb)
  db=p/"registry.sqlite";anchor=dict(registry_path=str(db),scope="R27_NATIVE_CALIBRATION_SINGLE_BUDGET",task_sha256="b"*64)
  authority=pb.Authority(db,anchor);ev["retry"]=False
  review={k:ev[k] for k in ("driver_sha256","plan_sha256","input_sha256","model_sha256","attempt_sha256")}
  review.update(event_sha256=pb.dig(ev),task_sha256=anchor["task_sha256"],independent=True,verdict="ACCEPT_EXACT_EVENT")
  with (p/"synthetic-driver.log").open("w") as f,contextlib.redirect_stdout(f):
   rr=reserve_and_execute(authority,ev,review,pb.dig(review),None,plan,panel,driver,proto,Transport(),guard=lambda:None)
  assert rr["requests"]==198 and len(rr["records"])==198
  try:reserve_and_execute(authority,ev,review,pb.dig(review),None,plan,panel,driver,proto,Transport(),guard=lambda:None)
  except ValueError:pass
  else:raise AssertionError("duplicate wave")
  authority.close()
  # Validate confirmation size separately, with the exact 16 frozen groups.
  cp=dict(phase="confirm",groups=group[:16],rows=[r for r in rows if r["group"] in group[:16]])
  assert len(rows_for(cp,"confirm",proto))==102
  rp=dest/"run-plan.json";original=rp.read_bytes()
  for changes in (dict(admission_sha256="0"*64),dict(server_command=["wrong"])):
   rp.write_bytes(canon(dict(json.loads(original),**changes)))
   try:verify_native_wave(dest,plan,ev,panel,proto)
   except ValueError:pass
   else:raise AssertionError("altered admission/command")
  rp.write_bytes(original)
  b=dest/"request-000/request.json";b.write_bytes(b.read_bytes()+b" ")
  try:verify_native_wave(dest,plan,ev,panel,proto)
  except ValueError:pass
  else:raise AssertionError("raw tamper accepted")
 print("PASS actual pinned driver execute control flow with fake server/HTTP, 198 request raw protocol replays, durable reservation/replay rejection, 102 confirmation shape and tamper rejection; no real requests")
if __name__=="__main__":need(sys.argv[1:]==["--selftest"],"REAL CLI DISABLED");synthetic_test()
