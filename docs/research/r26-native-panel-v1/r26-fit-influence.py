"""Historical Fit-only sensitivity. Never changes R25 decisions or admits masks."""
import collections,hashlib,json,math,pathlib,statistics,tarfile
P=pathlib.Path;R=P.home()/".cache/mt-pruning";D=P(__file__).resolve().parent
B=[
("r25-a1-novel-primary-v1","5e340f9d58a187c4844acda5ff6281103216cb4f67db93c475a2bd40b24a09be","4f074568638ac0115f14534600133b52e7a39f90ac3c69096a2fb4cff6d8365b","8ef49bcc83a22859301519e591b47d17caf1092e04fb53897ea8f10418d8b55d",19),
("r25-a3-round1-primary-v1","b05baae385181198f6d380dbedd1aa1b772f68c6f39e7b5b4632c58871260193","b3faf361fd5b82eec8ca01b7e0487427ed13b1f28f2740b12d08896ee0172530","cf0f6df09eb0360d5b3e29a89d7fe9d63ebd7d5a1f4f43d05443df8c9da59f02",24),
("r25-a3-round2-primary-v1","b5c5f814188bdcbf5276f0c9a699666d1620fe439d4cdcd643df8657691e2dee","8b226c153783cd8bdc5f1740ca418c5d0b17d0d5d51821a0c4b75330f193eeab","8856b42281bd2821e5905cb54c98d6ff5fc10c38206399e6588230c66d86467b",24),
("r25-a3-round3-primary-v1","bd61f104c131a62c0b8639fb6d0e873378f17e18f6e4d17a9f0ec3cf73362ed3","a056514fbc6c877a95ea41247142dcfa09ed43ba26f67d8640996192be2250a6",None,24)]
def need(v,m):
 if not v:raise ValueError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def mean(v):return math.fsum(v)/len(v)
def metric(a,b,k):
 if k=="argmax_mismatch":return int(b["teacher_argmax"]!=b["masked_argmax"])-int(a["teacher_argmax"]!=a["masked_argmax"])
 key={"kl":"teacher_to_masked_kl","nmse":"nmse"}[k];return b[key]-a[key]
def group_gaps(rs,excluded=None):
 out={}
 for d in ("zh-my","my-zh"):
  for phase in ("prefill","decode"):
   for k in ("kl","nmse","argmax_mismatch"):
    a=[metric(x,y,k) for r in rs if r["direction"]==d and r["id"]!=excluded for x,y in zip(r["original96"]["logits"],r["candidate96"]["logits"]) if (x["step"]==0)==(phase=="prefill")]
    out[d+"/"+phase+"/"+k]=sum(a) if k=="argmax_mismatch" else mean(a)
 return out
all_masks={};control={};total=0;archive_info=[]
for name,h,rh,mh,n in B:
 p=R/(name+"-evidence.tar.gz");need(sha(p.read_bytes())==h,"archive "+name)
 with tarfile.open(p) as t:
  members=t.getmembers();need(len({m.name for m in members})==len(members) and all(m.isdir() or m.isfile() for m in members),"safe unique members")
  def get(s):
   m=t.getmember(name+"/"+s);need(m.isfile(),"regular member");return t.extractfile(m).read()
  rb=get("report.json");mb=get("receipt-manifest.json")
  need(sha(rb)==rh and (mh is None or sha(mb)==mh),"report/receipt pin")
  report=json.loads(rb);manifest=json.loads(mb);plan=json.loads(get("run-plan.json"))
  pc={x["name"]:x for x in plan["candidates"]};need(len(pc)==n,"candidate count")
  by=collections.defaultdict(list);seen=set()
  for it in manifest["receipts"]:
   key=(it["candidate"],it["id"]);need(key not in seen,"duplicate");seen.add(key)
   b=get(it["path"]);need(sha(b)==it["sha256"],"receipt hash")
   x=json.loads(b);need(x["id"]==it["id"] and x["teacher_restored"] is True and x["direction"] in ("zh-my","my-zh") and x["id"].startswith("calibration:"),"receipt scope")
   need(x["mask_sha256"]==pc[it["candidate"]]["mask_sha256"],"mask")
   need(len(x["original96"]["logits"])==len(x["candidate96"]["logits"])==9,"logits")
   a=x["original96"];key=x["id"]
   if key in control:need(a==control[key],"original control drift")
   else:control[key]=a
   by[it["candidate"]].append(x);total+=1
  need(len(by)==n and len(seen)==n*10,"coverage")
  for cname,rs in by.items():
   need(collections.Counter(x["direction"] for x in rs)=={"zh-my":8,"my-zh":2},"direction coverage")
   mask=rs[0]["mask_sha256"];need(mask not in all_masks,"duplicate mask")
   gap=group_gaps(rs);old=report["gaps"][cname]
   need(set(gap)==set(old) and all(abs(gap[k]-old[k])<1e-12 for k in gap),"aggregate replay")
   bad=[k for k,v in gap.items() if v>1e-12];need(set(bad)==set(report["violations"][cname]),"historical gate")
   per={x["id"]:mean([metric(a,b,"nmse") for a,b in zip(x["original96"]["logits"][1:],x["candidate96"]["logits"][1:])]) for x in rs if x["direction"]=="zh-my"}
   leave={i:group_gaps(rs,i) for i in per}
   all_masks[mask]=dict(name=cname,batch=name,violations=bad,gap=gap,zh_my_decode_nmse_by_row=per,leave_one_zh_my_out={i:{"nmse_gap":v["zh-my/decode/nmse"],"all_gate_diagnostic":not any(z>1e-12 for z in v.values())} for i,v in leave.items()})
  archive_info.append(dict(name=name,sha256=h,report_sha256=rh,receipt_manifest_sha256=sha(mb),candidates=n))
need(total==910 and len(all_masks)==91 and len(control)==10,"final coverage")
key="zh-my/decode/nmse";failed=[m for m in all_masks.values() if key in m["violations"]]
ids=sorted(next(iter(all_masks.values()))["zh_my_decode_nmse_by_row"])
rowstats={}
for i in ids:
 v=[m["zh_my_decode_nmse_by_row"][i] for m in failed]
 rowstats[i]=dict(mean_gap=mean(v),median_gap=statistics.median(v),positive=sum(x>0 for x in v),largest_positive=sum(max(m["zh_my_decode_nmse_by_row"],key=m["zh_my_decode_nmse_by_row"].get)==i for m in failed),nmse_gate_flips=sum(m["leave_one_zh_my_out"][i]["nmse_gap"]<=1e-12 for m in failed),all_gate_flips=sum(m["leave_one_zh_my_out"][i]["all_gate_diagnostic"] for m in all_masks.values()))
r=dict(status="R26_HISTORICAL_FIT_SENSITIVITY_NOT_ADMISSION",archives=archive_info,candidates=len(all_masks),receipts=total,decode_nmse_failures=len(failed),failure_counts=dict(collections.Counter(k for m in all_masks.values() for k in m["violations"])),one_metric_failures=sum(len(m["violations"])==1 for m in all_masks.values()),row_stats_among_decode_nmse_failures=rowstats,any_leave_one_nmse_flip=sum(any(v["nmse_gap"]<=1e-12 for v in m["leave_one_zh_my_out"].values()) for m in failed),any_leave_one_all_gate_flip=sum(any(v["all_gate_diagnostic"] for v in m["leave_one_zh_my_out"].values()) for m in all_masks.values()),masks=all_masks,limits="Historical Fit sensitivity only. Leave-one-out is retrospective, not a changed gate, not independent native quality. No held-out records.")
b=(json.dumps(r,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
with (D/"fit-influence.json").open("xb") as f:f.write(b)
print(json.dumps({**{k:v for k,v in r.items() if k not in ("masks","archives")},"sha256":sha(b)},indent=2))
