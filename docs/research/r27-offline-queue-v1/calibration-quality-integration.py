"""Synthetic captures only. Exercises actual pinned driver's execute control flow."""
import pathlib,types,contextlib,json,hashlib,tempfile,sys,importlib.util
P=pathlib.Path
def mod(n,f):
 s=importlib.util.spec_from_file_location(n,P(__file__).with_name(f));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
c=mod("c","calibration-wave.py");q=mod("q","quality-bridge.py");d=mod("d","reviewed-decisions.py");pb=mod("pb","persistent-budget.py")
canon=c.canon;sha=c.sha
def fixture_driver(model):
 driver,proto=c.modules()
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
   result=dict(stop=True,truncated=False,generation_settings=settings,timings=t,tokens=[12,120025],tokens_predicted=2,tokens_evaluated=len(q["prompt"]),stop_type="eos",content="合成မြန်မာ",stopping_word="",model=str(model))
   rawlog="sampler params: \na\nb\n top_k = 1, top_p = 1.000, temp = 0.000\nslot process_toke: id 0 | task 1 | n_gen = 1, next token: 12\nslot process_toke: id 0 | task 1 | n_gen = 2, next token: 120025\nslot release: id 0 | task 1 | stop processing: n_tokens = 2, truncated = 0\n"
   b=[canon(q),canon(result),rawlog.encode()];capture_dir.mkdir()
   for n,raw in zip(("request.json","response.json","server.log"),b):(capture_dir/n).write_bytes(raw)
   return dict(response=result,verified=proto.validate(q,result,rawlog),request_sha256=sha(b[0]),response_sha256=sha(b[1]),server_log_sha256=sha(b[2]),wall_seconds=1.)
 return driver,proto,Transport()
def selftest():
 with tempfile.TemporaryDirectory() as tmp:
  p=P(tmp).resolve();h="b"*64
  authority=pb.Authority(p/"budget.sqlite",dict(registry_path=str(p/"budget.sqlite"),scope="R27_NATIVE_CALIBRATION_SINGLE_BUDGET",task_sha256=h))
  prev=None;models={n:p/(n+".gguf") for n in ("teacher","original96")}
  for n,f in models.items():f.write_bytes(n.encode())
  identities={n:sha(f.read_bytes()) for n,f in models.items()}
  def add(ev,extra=None,replay=None,evidence=None,**kwargs):
   nonlocal prev
   r=dict(event_sha256=pb.dig(ev),task_sha256=h,independent=True,verdict="ACCEPT_EXACT_EVENT",**(extra or {}))
   result=authority.append(ev,r,pb.dig(r),prev,replay_bytes=replay,evidence_bytes=evidence,**kwargs);prev=result["event_sha256"];return result
  for phase,count in (("main",32),("confirm",16)):
   groups=[f"{phase}-g{i}" for i in range(count)]
   rows=[dict(id=g+"/"+v,group=g,direction=v,split="calibration",flores_split="dev",prompt_ids=[120000,1,2],source="synthetic",reference="合成မြန်မာ") for g in groups for v in c.DIRS]
   panel=canon(dict(phase=phase,groups=groups,rows=rows));waves={};replays={}
   for name,model in models.items():
    driver,proto,transport=fixture_driver(model);dest=p/(phase+"-"+name);attempt=sha((phase+name).encode())
    plan=dict(wave=phase+"/"+name,attempt_sha256=attempt,protocol_sha256=c.PROTOCOL,server_binary=str(driver.R20/"build/bin/llama-server"),runtime_inventory_sha256="c"*64,task_sha256=h,model=str(model),expected_model_sha256=identities[name],destination=str(dest),requests=count*6+6,sample_ids=[r["id"] for r in c.rows_for(json.loads(panel),phase,proto)])
    ev=dict(type="start",wave=plan["wave"],retry=False,driver_sha256=c.DRIVER,plan_sha256=sha(canon(plan)),input_sha256=sha(panel),model_sha256=identities[name],attempt_sha256=attempt,reserved=plan["requests"],runtime_inventory_sha256="c"*64,task_sha256=h)
    mechanism=canon(dict(verdict="ACCEPT_SCOPED_REAL_MASK_EQUIVALENCE",model_sha256=identities[name],independent=True,mask_sha256=pb.ORIG,model_bytes=model.stat().st_size)) if name!="teacher" else None
    if mechanism is not None:ev["mechanism_receipt_sha256"]=sha(mechanism)
    review={k:ev[k] for k in ("driver_sha256","plan_sha256","input_sha256","model_sha256","attempt_sha256")}
    review.update(event_sha256=pb.dig(ev),task_sha256=h,independent=True,verdict="ACCEPT_EXACT_EVENT",mechanism_verdict="ACCEPT_SCOPED_REAL_MASK_EQUIVALENCE",mechanism_receipt_sha256=sha(mechanism) if mechanism else None)
    with (p/"mock-driver.log").open("a") as f,contextlib.redirect_stdout(f):
     replay=c.reserve_and_execute(authority,ev,review,pb.dig(review),prev,plan,panel,driver,proto,transport,guard=lambda:None,mechanism_bytes=mechanism)
    prev=pb.dig(ev);rb=canon(replay)
    end=dict(type="finish",wave=ev["wave"],status="PASS",requests=ev["reserved"],receipt_sha256=replay["journal_sha256"],attempt_sha256=attempt,replay_sha256=sha(rb))
    if phase=="main" and name=="teacher":
     altered=dict(replay,records=replay["records"][:-1]+[replay["records"][0]]);bad=canon(altered);fake=dict(end,replay_sha256=sha(bad))
     try:add(fake,dict(attempt_sha256=attempt,journal_sha256=replay["journal_sha256"],actual_requests=ev["reserved"],replay_sha256=sha(bad)),bad,wave_inputs=dict(plan=plan,panel_bytes=panel))
     except ValueError:pass
     else:raise AssertionError("duplicate raw replay accepted")
    add(end,dict(attempt_sha256=attempt,journal_sha256=replay["journal_sha256"],actual_requests=ev["reserved"],replay_sha256=sha(rb)),rb,wave_inputs=dict(plan=plan,panel_bytes=panel))
    assert authority.receipt(sha(rb))==rb
    waves[name]=dict(event=ev,plan=plan);replays[name]=replay
   freeze=dict(phase="main" if phase=="main" else "confirmation",groups=groups,rows={r["id"]:r["id"] for r in rows},models=identities,freeze_receipt_sha256="e"*64)
   if phase=="main":freeze["frozen_candidates"]=[]
   else:freeze.update(winner="original96",winner_review_sha256="f"*64)
   rosters={v:{k:f"{v}-{k}" for k in ("A","B","C")} for v in c.DIRS};quals={};qp={}
   for v,roles in rosters.items():
    for k,u in roles.items():
     b=canon(dict(status="QUALIFIED",reviewer=u,direction=v,role=k,control_seal_sha256="a"*64));key=sha(b);quals[key]=b;qp[v,k]=key
   judges={}
   lookup={r["id"]:r for r in rows}
   for name,replay in replays.items():
    for r in replay["records"]:
     if r["repeat"]:continue
     v=r["direction"];row=lookup[r["row_id"]];binding=dict(phase=phase,model_sha256=identities[name],row_id=row["id"],direction=v,group=row["group"],native_record_sha256=r["native_record_sha256"],source_reference_sha256=q.dig([row["source"],row["reference"]]))
     for role in ("A","B"):
      judges[name+"/"+row["id"]+"/"+role]=canon(dict(binding=binding,role=role,reviewer=rosters[v][role],qualification_sha256=qp[v,role],category=None,severity="none",justification="synthetic fixture"))
   auth=dict(freeze_sha256=q.dig(freeze),panel_sha256=sha(panel),wave_pins={n:q.dig(x) for n,x in replays.items()},judgment_pins={k:sha(v) for k,v in judges.items()},qualification_pins=sorted(quals),rosters=rosters)
   args=dict(panel_bytes=panel,waves=waves,adjudications=judges,qualifications=quals,authority=auth)
   derived=q.derive(freeze,**args)
   pins={k:d.digest(v) for k,v in (("freeze",freeze),("stats",derived["stats"]),("judgments",derived["judgments"]))}
   review=dict(verdict="ACCEPT_SCORING_INPUTS",independent=True,freeze_sha256=pins["freeze"],stats_sha256=pins["stats"],judgments_sha256=pins["judgments"],raw_journal_sha256=sha(derived["journal_bytes"]),model_inventory_sha256=d.digest(identities),freeze_receipt_sha256=freeze["freeze_receipt_sha256"],bridge_authority_sha256=d.digest(auth))
   if phase=="confirm":review["winner_review_sha256"]=freeze["winner_review_sha256"]
   pins["review"]=d.digest(review)
   qi=dict(freeze=freeze,stats=derived["stats"],judgments=derived["judgments"],review=review,pins=pins,journal_bytes=derived["journal_bytes"],bridge_inputs=args)
   result=d.quality(**qi)
   assert result["gates"]["original96"]["quality_pass"]
   key=next(iter(judges));bad=dict(judges);bad.pop(key)
   try:q.derive(freeze,**dict(args,adjudications=bad))
   except ValueError:pass
   else:raise AssertionError("missing judgment")
   # Re-pin a deliberately reused judgment under synthetic authority; semantic
   # binding still must reject it, independent of the changed digest.
   keys=list(judges);bad=dict(judges);bad[keys[1]]=bad[keys[0]]
   bad_auth=dict(auth,judgment_pins={k:sha(v) for k,v in bad.items()})
   try:q.derive(freeze,**dict(args,adjudications=bad,authority=bad_auth))
   except ValueError:pass
   else:raise AssertionError("reused judgment accepted")
   if phase=="main":
    eb=canon(dict(masks=[],quality_receipt_sha256=q.dig(result)))
    ev=dict(type="freeze_masks",masks=[],evidence_sha256=sha(eb),review_sha256="2"*64);add(ev,{k:ev[k] for k in ("evidence_sha256","review_sha256")} | {"quality_receipt_sha256":q.dig(result)},evidence=eb,quality_inputs=qi,quality_bytes=pb.canon(result))
    ranking=d.s.rank([dict(mask_sha256=pb.ORIG,delta=result["statistics"]["models"]["original96"]["delta"],hard_pass=result["gates"]["original96"]["pass_gate"],bytes=models["original96"].stat().st_size,mechanism_accepted=True)])
    rb=canon(dict(freeze_candidate="original96",ranking=ranking,quality_receipt_sha256=q.dig(result)))
    bad=canon(dict(freeze_candidate="original96",ranking=dict(ranking,ranked=[]),quality_receipt_sha256=q.dig(result)))
    wrong=dict(type="freeze_winner",winner="original96",main_pass=True,ranking_sha256=sha(bad),review_sha256="4"*64)
    try:add(wrong,{k:wrong[k] for k in ("ranking_sha256","review_sha256")} | {"quality_receipt_sha256":q.dig(result)},evidence=bad,quality_inputs=qi,quality_bytes=pb.canon(result))
    except ValueError:pass
    else:raise AssertionError("false ranking accepted")
    ev=dict(type="freeze_winner",winner="original96",main_pass=True,ranking_sha256=sha(rb),review_sha256="4"*64);add(ev,{k:ev[k] for k in ("ranking_sha256","review_sha256")} | {"quality_receipt_sha256":q.dig(result)},evidence=rb,quality_inputs=qi,quality_bytes=pb.canon(result))
   print("PASS",phase,2*(count*6+6),"synthetic raw requests through replay, pinned score/flags, bound judgments, 10000 bootstrap, durable finish",flush=True)
  authority.close()
if __name__=="__main__":
 assert sys.argv[1:]==["--selftest"];selftest()
