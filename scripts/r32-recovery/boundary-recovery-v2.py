"""R32 T06 wave2: screen actual rollout and prepare pre-error teacher continuation.
Source review is builder-scoped; neither full teacher output nor prefix is automatically a training label.
"""
import pathlib as P,json,hashlib,sys
from tokenizers import Tokenizer
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";W=D/"boundary-candidates-v2";O=D/"boundary-recovery-v2";E=R/"r32-boundary-rollout-v2";N=R/"r32-boundary-recovery-v2"
H=R/"hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06/tokenizer.json"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def save(p,x):
 with p.open("x") as f:json.dump(x,f,ensure_ascii=False,sort_keys=True,allow_nan=False,indent=2)
 return sha(p)
def prep():
 assert sha(W/"plan.json")=="781d68b0eea48d36906f56f5519f31b0120f631186823e95d8fdd7f1d2785f74"
 assert sha(W/"panel.json")==read(W/"plan.json")["panel_sha256"]
 j=E/"base/runs.jsonl";assert sha(j)=="95ab7399c36c7246e63e486285a12382a863588194db623cd10e415cbe98d78b"
 assert sha(E/"result.json")=="6e8663dd1eecf81c6b510a6d741207859d3882e8f1db731e4b0f17cb35dbcbcd"
 t=R/"r30-teacher-alt480-v1/K128q4/runs.jsonl";assert sha(t)=="7b18c9c7c971e5a25bf636b18fb8642095f4b0f3cb71d9843c7367b39c26f238"
 by={r["id"]:r for r in read(W/"panel.json")["rows"]};s={r["id"]:r for r in map(json.loads,j.open()) if not r["repeat"]};teacher={r["id"]:r for r in map(json.loads,t.open()) if not r["repeat"]}
 # All 24 rows explicitly screened against actual source. HOLD on ambiguous target or prefix.
 decisions={
 "111913.12221":("HOLD","student softens explicit sexual-content concept; teacher also broad"),
 "12212.17628":("BOUNDARY","date and quantity mistranslated; date first"),
 "82106.8945":("BOUNDARY","October 6 Saturday became Friday/first day"),
 "50503.6712":("HOLD","mixed script/replacement character; byte decoding investigation needed"),
 "78929.17693":("BOUNDARY","lead metal became steel"),
 "119746.17652":("HOLD","personal name transliteration uncertain"),
 "86310.2326":("NO_CLEAR_TARGET_ERROR","negation and subject retained"),
 "158756.12491":("HOLD","crying versus grief phrasing"),
 "289318.549":("HOLD","laptop wording garbled; meaning partially retained"),
 "39517.3025":("NO_CLEAR_TARGET_ERROR","authorization and negation retained"),
 "119167.17620":("NO_CLEAR_TARGET_ERROR","attribution and negative target assertion retained"),
 "54466.12756":("CLEAN_PROMPT_CONTROL","actual length termination and repeated phrase; earliest prefix already garbled"),
 "441735.5181":("BOUNDARY","source number mistranslated"),
 "202041.12825":("BOUNDARY","66 years became six"),
 "47532.12549":("BOUNDARY","17 employees became 11"),
 "198363.8997":("NO_CLEAR_TARGET_ERROR","two remaining games and qualifying requirement retained"),
 "47309.3853":("HOLD","numeric mismatch, teacher and student both render mostly as usually"),
 "21414.17184":("HOLD","ranking mismatch; source ranking interpretation awkward"),
 "102748.11303":("NO_CLEAR_TARGET_ERROR","left side goal retained"),
 "107331.17461":("NO_CLEAR_TARGET_ERROR","arrest, prison, glad retained"),
 "143769.11512":("HOLD","both may carry awkward source location wording"),
 "110977.18691-1":("HOLD","name/attack wording uncertain"),
 "129665.9608":("HOLD","injury and name rendering uncertain"),
 "110197.3051":("BOUNDARY","chain and post became rope and unspecified place")}
 assert set(by)=={"t:SNT."+i for i in decisions}==set(s)
 markers={"12212.17628":"ဇူးဘူးနှစ်ရက်နေ့","82106.8945":"နှစ်လယ်ပိုင်း","78929.17693":"သံမဏိ","441735.5181":"1人","202041.12825":"六岁","47532.12549":"11名员工","110197.3051":"绳子"}
 tok=Tokenizer.from_file(str(H));out=[];rev=[];plans=[]
 for k,(verdict,note) in decisions.items():
  i="t:SNT."+k;r=by[i];v=s[i];t=teacher[i]
  rev.append(dict(id=i,direction=r["direction"],verdict=verdict,note=note,source_sha256=hashlib.sha256(r["source"].encode()).hexdigest(),student_sha256=hashlib.sha256(v["text"].encode()).hexdigest(),teacher_sha256=hashlib.sha256(t["text"].encode()).hexdigest()))
  if verdict not in ("BOUNDARY","CLEAN_PROMPT_CONTROL"):continue
  raw=v["raw_tokens"];a=raw[:-1] if raw[-1]==120025 else raw
  full=tok.decode(a)
  if verdict=="BOUNDARY":
   assert full==v["text"] and full.count(markers[k])==1,(i,full==v["text"])
   before=full[:full.index(markers[k])]
   b=max(j for j in range(len(a)+1) if "�" not in tok.decode(a[:j]) and before.startswith(tok.decode(a[:j])) and full.startswith(tok.decode(a[:j])))
  else:b=0
  prefix=a[:b];txt=tok.decode(prefix);ident=i+":before"
  out.append(dict(id=ident,direction=r["direction"],prompt_ids=r["prompt_ids"]+prefix,source=r["source"],reference="",split="diagnostic"))
  plans.append(dict(id=ident,source_id=i,direction=r["direction"],prefix_tokens=prefix,prefix_text=txt,source=r["source"],historical_teacher=t["text"],student_full=v["text"],error_marker=markers.get(k),note=note,kind=verdict))
 assert len(out)==8 and sum(bool(x["prefix_tokens"]) for x in plans)>=5
 O.mkdir(mode=0o700)
 rh=save(O/"source-review.json",{"status":"BUILDER_SCOPED_SOURCE_SCREEN_NOT_GOLD","rows":rev,"rollout_sha256":sha(j),"limits":"All 24 actual rows inspected; semantic/orthographic uncertainty held; NO_CLEAR_TARGET_ERROR not native speaker certification."})
 ph=save(O/"panel.json",{"status":"PRE_ERROR_TEACHER_CONTINUATION_DIAGNOSTIC","rows":out})
 print("PLAN",save(O/"plan.json",{"status":"PRE_ERROR_CONTINUATION_NOT_TRAINING","panel_sha256":ph,"source_review_sha256":rh,"tokenizer_sha256":sha(H),"rows":plans,"limits":"Seven selected errors plus one clean-prompt loop control; prefixes are actual student tokens or empty; full outputs require source review before any training. No claim of independent quality."}),"PANEL",ph,"REVIEW",rh,flush=True)
 for r in plans:print(r["id"],len(r["prefix_tokens"]),r["prefix_text"],flush=True)
def pack():
 p=read(O/"plan.json");assert sha(O/"panel.json")==p["panel_sha256"] and sha(H)==p["tokenizer_sha256"]
 c=read(N/"complete.json");assert c["requests"]==10 and sha(N/"result.json")==c["result_sha256"]
 a=read(N/"admission.json");assert a["panel_sha256"]==p["panel_sha256"] and a["models"][0]["sha256"]=="5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619"
 j=N/"teacher/runs.jsonl";assert sha(j)==read(j.parent/"complete.json")["journal_sha256"]
 rr=list(map(json.loads,j.open()));u={r["id"]:r for r in rr if not r["repeat"]};assert len(rr)==10 and len(u)==8
 tok=Tokenizer.from_file(str(H));out=[]
 for r in p["rows"]:
  v=u[r["id"]];raw=v["raw_tokens"];assert raw
  full=tok.decode(r["prefix_tokens"]+(raw[:-1] if raw[-1]==120025 else raw));assert full.startswith(r["prefix_text"])
  out.append(dict(r,continued_full=full,continuation_tokens=raw,finish=v["finish"],label_status="PENDING_FULL_SOURCE_REVIEW"))
 print("RESULT",save(O/"result.json",{"status":"COMPLETE_PRE_ERROR_CONTINUATION_NOT_TRAINING","plan_sha256":sha(O/"plan.json"),"journal_sha256":sha(j),"rows":out}),flush=True)
 for r in out:print(r["id"],r["finish"],r["continued_full"],flush=True)
if __name__=="__main__":{"prepare":prep,"pack":pack}[sys.argv[1]]()
