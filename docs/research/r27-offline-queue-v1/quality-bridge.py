"""R27 raw capture -> pinned metric -> independently bound judgments.
No real data access in tests; role qualification and authority deployment separate."""
import ast,hashlib,json,pathlib,importlib.util,sys,re,unicodedata
P=pathlib.Path
def mod(n,f):
 s=importlib.util.spec_from_file_location(n,P(__file__).with_name(f));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
c=mod("calibration","calibration-wave.py")
def need(v,m):
 if not v:raise ValueError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def dig(x):return sha(c.canon(x))
METRIC="336ae4477161d99d9be701a63d71f630ec4bcfba641152aa97c14f1f87009d32"
def scorer():
 import numpy as np,sacrebleu
 from sacrebleu.metrics import CHRF
 p=P(__file__).with_name("metric-pinned.py");b=p.read_bytes()
 need(sha(b)==METRIC and sacrebleu.__version__=="2.6.0" and np.__version__=="2.5.5","exact scorer/runtime")
 names={"digit_runs","script_share","failure_flags","chrf_pp","segment_stats","score_from_stats","paired_bootstrap"}
 nodes=[n for n in ast.parse(b).body if isinstance(n,ast.FunctionDef) and n.name in names or isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="_DIGITS" for t in n.targets)]
 need(len(nodes)==8,"metric closure")
 e=dict(re=re,unicodedata=unicodedata,np=np,CHRF=CHRF);exec(compile(ast.Module(body=nodes,type_ignores=[]),"pinned-metric","exec"),e);return e
CATS={None,"meaning_reversal","omission","addition","number_entity","wrong_language","semantic_repetition","truncation","other"}
def annotation(raw,expected,quals,roster,role):
 x=json.loads(raw);need(x["binding"]==expected and x["role"]==role and x["reviewer"]==roster[role],"judgment identity")
 q=quals[x["qualification_sha256"]];need(sha(q)==x["qualification_sha256"],"qualification bytes")
 z=json.loads(q);need(z["status"]=="QUALIFIED" and z["reviewer"]==x["reviewer"] and z["direction"]==expected["direction"] and z["role"]==role and c.hex64(z["control_seal_sha256"]),"qualification scope")
 need(x["severity"] in ("none","minor","major","critical") and x["category"] in CATS and (x["category"] is None)==(x["severity"]=="none") and isinstance(x["justification"],str) and bool(x["justification"].strip()),"judgment label/evidence")
 return x["category"],x["severity"]
def derive(freeze,panel_bytes,waves,adjudications,qualifications,authority):
 # authority is an externally reviewed pin set; never minted by production code.
 need(authority["freeze_sha256"]==dig(freeze) and authority["panel_sha256"]==sha(panel_bytes),"frozen panel")
 need(set(waves)==set(freeze["models"])==set(authority["wave_pins"]),"wave inventory")
 need(set(adjudications)==set(authority["judgment_pins"]) and all(sha(raw)==authority["judgment_pins"][k] for k,raw in adjudications.items()),"adjudication bytes")
 need(set(qualifications)==set(authority["qualification_pins"]) and all(sha(raw)==k for k,raw in qualifications.items()),"qualification bytes")
 phase="main" if freeze["phase"]=="main" else "confirm";panel=json.loads(panel_bytes)
 driver,proto=c.modules();rows=c.rows_for(panel,phase,proto)
 expected={r["group"]+"/"+r["direction"]:r for r in panel["rows"]};need(freeze["groups"]==panel["groups"] and freeze["rows"]=={k:r["id"] for k,r in expected.items()},"exact frozen rows")
 e=scorer();metric=e["chrf_pp"]();stats={};judgments={};normalized={};seen=set();used=set()
 for name,w in waves.items():
  event,plan=w["event"],w["plan"];need(event["wave"]==phase+"/"+name and event["model_sha256"]==freeze["models"][name],"model/phase")
  replay=c.verify_native_wave(P(plan["destination"]),plan,event,panel_bytes,proto)
  need(dig(replay)==authority["wave_pins"][name],"independently pinned raw replay")
  stats[name]={d:{} for d in c.DIRS};judgments[name]={};normalized[name]={}
  for r in replay["records"]:
   if r["repeat"]:continue
   k=r["group"]+"/"+r["direction"];p=expected[k];j=r["native_record"];h=r["native_record_sha256"]
   need(k not in normalized[name] and h not in seen and r["row_id"]==p["id"] and h==dig(j),"unique native row")
   seen.add(h)
   values=list(map(int,e["segment_stats"](metric,[j["text"]],[p["reference"]])[0]));flags=e["failure_flags"](p["source"],p["reference"],j["text"],p["direction"].split("-")[1],j["finish"],j["tokens"])
   f=dict(empty="empty" in flags,truncated="truncated" in flags,digit="digits_differ_from_reference" in flags)
   binding=dict(phase=phase,model_sha256=event["model_sha256"],row_id=p["id"],direction=p["direction"],group=p["group"],native_record_sha256=h,source_reference_sha256=dig([p["source"],p["reference"]]))
   roster=authority["rosters"][p["direction"]];need(set(roster)=={"A","B","C"} and len(set(roster.values()))==3,"distinct roles")
   labels=[];hs=[]
   for role in ("A","B","C"):
    key=name+"/"+k+"/"+role
    if role=="C" and labels[0]==labels[1]:continue
    need(key in adjudications and key not in used,"missing/reused judgment")
    raw=adjudications[key];used.add(key);hs.append(sha(raw));labels.append(annotation(raw,binding,qualifications,roster,role))
   cat,sev=labels[-1]
   ah=dig(hs);stats[name][p["direction"]][p["group"]]=values
   judgments[name][k]=dict(row_id=p["id"],adjudication_status="FINAL",severity=sev,category=cat,raw_flags=f,native_record_sha256=h,adjudication_receipt_sha256=ah)
   normalized[name][k]=dict(row_id=p["id"],model_sha256=event["model_sha256"],stats=values,raw_flags=f,native_record_sha256=h)
  need(set(normalized[name])==set(expected),"nonrepeat coverage")
 need(used==set(adjudications),"extra judgments")
 raw=c.canon(dict(phase=freeze["phase"],models=normalized));h=sha(raw)
 return dict(journal_bytes=raw,stats=dict(signature=str(metric.get_signature()),group_order=panel["groups"],models=stats,raw_journal_sha256=h),judgments=dict(models=judgments,raw_journal_sha256=h))
def selftest():
 e=scorer();m=e["chrf_pp"]();assert e["segment_stats"](m,["abc"],["abc"])
 # Full raw capture bridge is tested by calibration-quality-integration.py.
 print("PASS exact historical scorer AST and dependency identity")
if __name__=="__main__":need(sys.argv[1:]==["--selftest"],"REAL CLI DISABLED");selftest()
