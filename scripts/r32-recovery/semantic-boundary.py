"""R32 T06 semantic-boundary continuation test on six prior training-source cases.
Not a training corpus; never treat the frozen erroneous prefix as a correct target.
"""
import pathlib as P,json,hashlib,sys
from tokenizers import Tokenizer
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";O=D/"semantic-boundary-v1";S=D/"student-prefix-v1";E=R/"r32-student-prefix-rollout-v1";N=R/"r32-semantic-boundary-teacher-v1"
H=R/"hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06/tokenizer.json"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def save(p,x):
    with p.open("x") as f:json.dump(x,f,ensure_ascii=False,sort_keys=True,allow_nan=False,indent=2)
    return sha(p)
def prep():
    assert sha(S/"result.json")=="5145a7691c12be92e7388fc5d246683abadeb0e3c21801710bb986b2582612ec"
    j=E/"base/runs.jsonl";assert sha(j)=="8dacd890fd6e43be5361cf984f605e362220456abe0a8f5ca7d46302b2ebffab"
    panel=S/"panel.json";assert sha(panel)=="17f756dafec12d615f7aea9cdabe73c65fe358537d354d324a4200b451f56bb2"
    history=R/"r30-teacher-alt480-v1/K128q4/runs.jsonl";assert sha(history)=="7b18c9c7c971e5a25bf636b18fb8642095f4b0f3cb71d9843c7367b39c26f238"
    by={r["id"]:r for r in read(panel)["rows"]};student={r["id"]:r for r in map(json.loads,j.open()) if not r["repeat"]};teacher={r["id"]:r for r in map(json.loads,history.open()) if not r["repeat"]}
    tok=Tokenizer.from_file(str(H))
    cases=[
      ("t:SNT.52431.7530","တနင်္လာနေ့","星期日 not Monday; later week not month"),
      ("t:SNT.66363.9414","ကျွဲကြီး","rhino not buffalo"),
      ("t:SNT.73440.1405","320","360 degrees not 320"),
      ("t:SNT.103550.11899","六岁","56 years old not six; earlier teacher union error also present"),
      ("t:SNT.9058.8162","19世纪","source explicitly 18th century; ALT reference differs"),
      ("t:SNT.78025.12969","周二","source explicitly Thursday; ALT reference differs; earlier place rendering uncertain")]
    rows=[];manifest=[]
    for ident,marker,note in cases:
        p=by[ident];s=student[ident];t=teacher[ident];a=s["raw_tokens"];assert s["finish"]=="eos" and a[-1]==120025 and t["model_sha256"]=="5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619"
        a=a[:-1];full=tok.decode(a);assert full==s["text"] and full.count(marker)==1
        i=full.index(marker);before=full[:i];through=full[:i+len(marker)]
        # Complete decoded UTF-8 prefixes only; never truncate a byte sequence.
        pref=[(k,tok.decode(a[:k])) for k in range(len(a)+1)]
        b=max(k for k,z in pref if "�" not in z and before.startswith(z) and full.startswith(z))
        e=min(k for k,z in pref if "�" not in z and z.startswith(through) and full.startswith(z))
        assert 0<b<e<len(a)
        for mode,k in (("before",b),("after",e)):
            prefix=a[:k];txt=tok.decode(prefix)
            rows.append(dict(id=ident+":"+mode,direction=p["direction"],prompt_ids=p["prompt_ids"]+prefix,source=p["source"],reference="",split="diagnostic"))
            manifest.append(dict(id=ident+":"+mode,source_id=ident,direction=p["direction"],mode=mode,prefix_tokens=prefix,prefix_text=txt,source=p["source"],error_marker=marker,source_check=note,student_full=s["text"],historical_teacher=t["text"],historical_reference=p["reference"]))
    O.mkdir(mode=0o700)
    print("BOUNDARY_PANEL",save(O/"panel.json",{"status":"T06_SEMANTIC_BOUNDARY_DIAGNOSTIC_NO_REFERENCE_SCORING","rows":rows}),flush=True)
    print("BOUNDARY_PLAN",save(O/"plan.json",{"status":"DIAGNOSTIC_ONLY_NOT_TRAINING","panel_sha256":sha(O/"panel.json"),"tokenizer_sha256":sha(H),"rollout_sha256":sha(j),"historical_teacher_sha256":sha(history),"cases":manifest,"limitations":"Six known training-source errors, source checked directly, not independent test. Historical teacher clean output reused, current teacher continuation follows fixed student prefix, cannot erase already emitted text; compare complete prefix+continuation, not suffix alone. No claim of causal proof or automatic label approval."}),flush=True)
    for r in manifest:print(r["id"],len(r["prefix_tokens"]),r["prefix_text"],flush=True)
def pack():
    p=read(O/"plan.json");assert sha(O/"panel.json")==p["panel_sha256"] and sha(H)==p["tokenizer_sha256"]
    c=read(N/"complete.json");assert c["requests"]==14 and sha(N/"result.json")==c["result_sha256"]
    a=read(N/"admission.json");assert a["panel_sha256"]==p["panel_sha256"] and len(a["models"])==1 and a["models"][0]["sha256"]=="5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619"
    j=N/"teacher/runs.jsonl";assert sha(j)==read(j.parent/"complete.json")["journal_sha256"]
    rr=list(map(json.loads,j.open()));u={r["id"]:r for r in rr if not r["repeat"]};assert len(rr)==14 and len(u)==12
    tok=Tokenizer.from_file(str(H));out=[]
    for r in p["cases"]:
        v=u[r["id"]];raw=v["raw_tokens"];assert v["model_sha256"]==a["models"][0]["sha256"] and raw
        # Decode full token sequence, not independently decoded byte-fragment strings.
        full=tok.decode(r["prefix_tokens"]+(raw[:-1] if raw[-1]==120025 else raw))
        assert full.startswith(r["prefix_text"])
        out.append(dict(r,teacher_continued_full=full,teacher_continuation_tokens=raw,finish=v["finish"],error_marker_still_present=r["error_marker"] in full))
    print("BOUNDARY_COMPLETE",save(O/"result.json",{"status":"COMPLETE_SEMANTIC_BOUNDARY_CONTINUATION_DIAGNOSTIC_NOT_TRAINING","plan_sha256":sha(O/"plan.json"),"journal_sha256":sha(j),"rows":out,"limits":"String marker is descriptive only; actual bilingual interpretation required; an erroneous committed prefix cannot be erased by autoregressive continuation. No new hard/soft training labels approved."}),flush=True)
    for r in out:print(r["id"],r["finish"],r["teacher_continued_full"],flush=True)
if __name__=="__main__":{"prepare":prep,"pack":pack}[sys.argv[1]]()
