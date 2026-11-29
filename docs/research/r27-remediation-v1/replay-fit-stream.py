"""Read each archived Fit member once; compare old metrics and sensitivity, not admission."""
import collections,hashlib,json,math,pathlib,sys,tarfile
P=pathlib.Path;root=P(sys.argv[1]);ref=root/"r26-native-panel-v1/fit-influence.json"
def sha(b):return hashlib.sha256(b).hexdigest()
raw=ref.read_bytes();assert sha(raw)=="5ddf4c1090e02417b805dccf63175f1b38ac824c0bea83a9aad37e9514703ef0"
old=json.loads(raw);total=0;checked=set();errors=collections.Counter();nmse_flips=all_flips=largest747=0
for arc in old["archives"]:
 name=arc["name"];path=root/(name+"-evidence.tar.gz");assert sha(path.read_bytes())==arc["sha256"]
 members={}
 with tarfile.open(path,"r|gz") as t:
  for m in t:
   if m.isdir():continue
   assert m.isfile() and m.name.startswith(name+"/") and m.name not in members
   members[m.name]=t.extractfile(m).read()
 def get(k):return members[name+"/"+k]
 assert sha(get("receipt-manifest.json"))==arc["receipt_manifest_sha256"] and sha(get("report.json"))==arc["report_sha256"]
 manifest=json.loads(get("receipt-manifest.json"));report=json.loads(get("report.json"));plan=json.loads(get("run-plan.json"));masks={r["name"]:r["mask_sha256"] for r in plan["candidates"]}
 groups=collections.defaultdict(list);seen=set()
 for x in manifest["receipts"]:
  k=(x["candidate"],x["id"]);assert k not in seen;seen.add(k)
  b=get(x["path"]);assert sha(b)==x["sha256"];r=json.loads(b)
  assert r["id"]==x["id"] and r["id"].startswith("calibration:") and r["teacher_restored"] is True and r["mask_sha256"]==masks[x["candidate"]]
  groups[x["candidate"]].append(r);total+=1
 assert len(groups)==arc["candidates"] and len(seen)==10*arc["candidates"]
 for n,rows in groups.items():
  m=masks[n];assert m not in checked;checked.add(m)
  assert collections.Counter(r["direction"] for r in rows)=={"zh-my":8,"my-zh":2}
  per={}
  for r in rows:
   a=r["original96"]["logits"];b=r["candidate96"]["logits"]
   assert [x["step"] for x in a]==[x["step"] for x in b]==list(range(9))
   out={}
   for j,(u,v) in enumerate(zip(a,b)):
    for metric,d in (("kl",v["teacher_to_masked_kl"]-u["teacher_to_masked_kl"]),("nmse",v["nmse"]-u["nmse"]),("argmax_mismatch",int(v["teacher_argmax"]!=v["masked_argmax"])-int(u["teacher_argmax"]!=u["masked_argmax"]))):
     key=r["direction"]+"/"+("prefill" if j==0 else "decode")+"/"+metric;assert math.isfinite(d);out.setdefault(key,[]).append(d)
   per[r["id"]]=out
  def calc(exclude=None):
   vals=collections.defaultdict(list)
   for i,x in per.items():
    if i!=exclude:
     for k,v in x.items():vals[k].extend(v)
   return {k:math.fsum(v) if k.endswith("argmax_mismatch") else math.fsum(v)/len(v) for k,v in vals.items()}
  gap=calc();assert set(gap)==set(report["gaps"][n]) and all(abs(v-report["gaps"][n][k])<1e-12 for k,v in gap.items())
  bad={k for k,v in gap.items() if v>1e-12};assert bad==set(report["violations"][n])==set(old["masks"][m]["violations"]);errors.update(bad)
  key="zh-my/decode/nmse";ids=[i for i in per if i.startswith("calibration:zh-my:")];leave=[calc(i) for i in ids]
  if key in bad:
   largest747+=max(ids,key=lambda i:math.fsum(per[i][key])/len(per[i][key]))=="calibration:zh-my:747"
   nmse_flips+=any(x[key]<=1e-12 for x in leave)
  all_flips+=any(max(x.values())<=1e-12 for x in leave)
assert total==910 and len(checked)==91 and largest747==76 and nmse_flips==68 and all_flips==22 and dict(errors)==old["failure_counts"]
print(json.dumps(dict(status="PASS_AUTHOR_STREAMING_RAW_FIT_REPLAY_NOT_INDEPENDENT_ACCEPTANCE",receipts=total,masks=len(checked),failure_counts=dict(errors),largest747=largest747,nmse_flips=nmse_flips,all_flips=all_flips,limits="Retrospective sensitivity only. No gate changes. Separate author code, independent review pending."),sort_keys=True,indent=2))
