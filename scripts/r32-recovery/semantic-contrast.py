"""Source-grounded semantic contrasts on exposed native development cases; no training."""
import pathlib as P,json,hashlib,struct,sys
import numpy as np
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";C=D/"component-intervention-v1";O=D/"semantic-contrast-v1"
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(8<<20),b""):h.update(b)
 return h.hexdigest()
def rd(p,h=None):
 if h:assert sha(p)==h,str(p)
 return json.loads(p.read_text())
def save(p,x):
 with p.open("x") as f:json.dump(x,f,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)
 return sha(p)
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
# Decisions compare AF to anchor, not holistic translation approval.
reviews={
"zh-my:298":("improved_residual","Only AF ends loop and conveys passage; all add yesterday to Monday."),
"zh-my:35":("retained","Four preserve two beams and overnight sky; lexical variation."),
"zh-my:363":("retained","All preserve bulb replacement and caution; AF colloquial register, not semantic degradation."),
"zh-my:378":("mixed","AF fixes year 1600 to 1610; all Mercury not Venus, approximate thousands rather than three thousand; AF telescope wording degrades."),
"zh-my:706":("regression","AF omits steepness (A retains), core background/location retained."),
"zh-my:725":("retained","All preserve square and daytime/night activity; A awkward duplication."),
"zh-my:816":("improved","AF improves sightseeing running operators and dozens; reference 12 conflicts with Chinese source dozens. A also approximates dozens; F around 20."),
"zh-my:901":("retained","All preserve snow warming, snowfall, natural events and human factors; wording awkward."),
"zh-my:922":("retained_residual","All preserve specific countries and special advantage, cheaper rate not explicit."),
"my-zh:102":("mixed","A/AF recover 104500 but change barrels to cubic metres, AF adds water; AF better associates capacity with tanks."),
"my-zh:32":("retained_residual","All literal under safety car, not safety-car period; A/F/AF better term, AF name punctuation."),
"my-zh:347":("improved_residual","AF glass breaks and escape via window, A window opening; anchor/F hole. Name transliteration residual."),
"my-zh:35":("retained_error","All misread searchlights as bonfires; reference temporary wording not explicit in Burmese source."),
"my-zh:363":("improved","A and AF bulb vs anchor/F bullet; caution retained."),
"my-zh:378":("improved_residual","A/F/AF recover 1610 and phases versus 1910/eclipse; abbreviated name and analogy wording residual."),
"my-zh:527":("improved_residual","All June22 instead of June28; A/F/AF governor rather than prime minister. Source says close-range shooting, do not require reference friendly fire."),
"my-zh:661":("improved","A/AF natural popular culture and recurring appearances; F partly improves; anchor awkward famous culture."),
"my-zh:703":("improved","A/AF restore suggestion/imperative and correctly express four to six in Chinese; digit flag false positive."),
"my-zh:793":("retained","All preserve onsite eating and occasional low-price shop; reference merges clauses differently."),
"my-zh:923":("mixed","A/F/AF smoother free phone wording but narrow most phones to mobile phones; anchor preserves phones.")
}
# Full alternate continuations, paired minimal edits; not actual gold full translations.
pairs=[
("my-zh:363","bulb","因此，需要更换灯泡。","因此，需要更换子弹。"),
("my-zh:378","year","约三千年后，也就是在1610年，意大利天文学家伽利略使用望远镜。","约三千年后，也就是在1910年，意大利天文学家伽利略使用望远镜。"),
("my-zh:102","quantity","储罐可容纳104,500桶。","储罐可容纳104,000桶。"),
("my-zh:102","unit","储罐可容纳104,500桶。","储罐可容纳104,500立方米水。"),
("my-zh:35","entity","两盏探照灯整夜指向天空。","两堆篝火整夜指向天空。"),
("my-zh:527","date","6月28日，利比亚总督伊塔洛·巴尔博元帅在托布鲁克遭枪击身亡。","6月22日，利比亚总督伊塔洛·巴尔博元帅在托布鲁克遭枪击身亡。")
]
def prepare():
 from tokenizers import Tokenizer
 risk=rd(C/"factorial-risk-cases.json","af1494b81a90b65ffc8ed08c81506505002f6503185b83af2565ef6393fd893c")
 panel=rd(R/"r31-k64-small-v1/flores-zhmy200.json","2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63");by={r["id"]:r for r in panel["rows"]}
 fact=rd(C/"factorial-native-result.json","c47861421d8685a05742b4514afe9fd7db04da46c16243197fab6ea0e94e6007")
 assert set(reviews)=={r["id"].removeprefix("direct-dev:") for r in risk}
 O.mkdir(mode=0o700)
 review=[dict(id=r["id"],source_sha256=digest(by[r["id"]]["source"]),output_sha256={k:digest(v) for k,v in r["outputs"].items()},verdict=reviews[r["id"].removeprefix("direct-dev:")][0],reason=reviews[r["id"].removeprefix("direct-dev:")][1]) for r in risk]
 print("REVIEW",save(O/"builder-risk-review.json",{"status":"BUILDER_SCOPED_SOURCE_SEMANTIC_REVIEW","rows":review,"limits":"Risk-selected 20 exposed development rows, not representative or independent native review; AF vs anchor, no training."}),flush=True)
 t=R/"hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06/tokenizer.json"; assert sha(t)==panel["tokenizer_files"]["tokenizer.json"]; tok=Tokenizer.from_file(str(t))
 h=rd(D/"anchor-fusion-v1/historical-endpoints.json","295635f5a69a071ca09f3febe23f9ea758b167b8d66afb047f01e78777684c77")["refs"]["s214"]
 base=R/h["root"]/h["name"];assert sha(base/"runs.jsonl")==h["journal_sha256"]
 j={x["id"]:x for x in map(json.loads,(base/"runs.jsonl").read_text().splitlines()) if not x["repeat"]}
 rows=[]
 for id,kind,a,b in pairs:
  k="direct-dev:"+id; q=base/j[k]["request_directory"]/"request.json";req=rd(q,j[k]["request_sha256"]);p=req["prompt"];assert isinstance(p,list) and all(isinstance(i,int) for i in p)
  aa=tok.encode(a,add_special_tokens=False).ids;bb=tok.encode(b,add_special_tokens=False).ids;assert tok.decode(aa)==a and tok.decode(bb)==b,(a,tok.decode(aa),b,tok.decode(bb))
  n=next((i for i,(u,v) in enumerate(zip(aa,bb)) if u!=v),min(len(aa),len(bb)));assert n<min(len(aa),len(bb))
  # Score from identical prefix through explicit EOS, with suffix unchanged at text level.
  for label,txt,ids in (("correct",a,aa),("contrast",b,bb)):
   prefix=p+ids[:n];forced=ids[n:]+[120025];assert len(prefix)+len(forced)<=512
   rows.append(dict(id=k,kind=kind,label=label,text=txt,prompt=prefix,forced=forced,common_answer_tokens=n,source_sha256=digest(by[k]["source"]),request_sha256=j[k]["request_sha256"]))
 for i in range(0,len(rows),2):assert rows[i]["prompt"]==rows[i+1]["prompt"]
 with (O/"inputs.txt").open("x") as f:
  f.write(str(len(rows))+"\n")
  for r in rows:f.write(f'{len(r["prompt"])} {len(r["forced"])}\n'+" ".join(map(str,r["prompt"]+r["forced"]))+"\n")
 print("PLAN",save(O/"plan.json",{"status":"SOURCE_GROUNDED_EXPLICIT_CONTRAST_DIAGNOSTIC_NOT_TRAINING","rows":rows,"input_sha256":sha(O/"inputs.txt"),"factorial_sha256":sha(C/"factorial-native-result.json"),"models":{k:v["model"] for k,v in fact["refs"].items()},"limits":"6 selected contrasts, one canonical tokenization per explicit partial response plus EOS, not total semantic probability. Common source prompt and prefix; partial-offload probe differs from native runtime. Not independent or training."}),"INPUT",sha(O/"inputs.txt"),flush=True)
def analyze():
 p=rd(O/"plan.json");assert sha(O/"inputs.txt")==p["input_sha256"]
 out=[];files={}
 for i,r in enumerate(p["rows"]):
  v={}
  for m in ("0","A","F","AF"):
   f=O/m/f"{i}-0.bin";files[str(f.relative_to(O))]=sha(f);b=f.read_bytes();s=len(r["prompt"]);k=len(r["forced"]);assert struct.unpack_from("<6i",b)==(0x52333231,120832,s,s+k,64,0)
   pos=0;o=24;logps=[];ranks=[]
   while True:
    a,=struct.unpack_from("<i",b,o);o+=4
    if a==-1:break
    n,nt=struct.unpack_from("<2i",b,o);o+=8;assert a==pos and nt==0 and n==(min(32,s-pos) if pos<s else 1);pos+=n
    x=np.frombuffer(b,dtype="<f4",count=120832,offset=o).astype(np.float64);o+=120832*4;assert np.isfinite(x).all()
    if s<=pos<s+k:
     t=r["forced"][pos-s];z=x-x.max();logps.append(float(z[t]-np.log(np.exp(z).sum())));ranks.append(int((x>x[t]).sum())+1)
   assert pos==s+k and o==len(b) and len(logps)==k
   v[m]={"logp":sum(logps),"first_logp":logps[0],"first_rank":ranks[0],"tokens":k}
  out.append(dict(id=r["id"],kind=r["kind"],label=r["label"],scores=v))
 result=[]
 for a,b in zip(out[::2],out[1::2]):
  assert (a["id"],a["kind"],a["label"],b["label"])==(b["id"],b["kind"],"correct","contrast")
  margins={m:a["scores"][m]["logp"]-b["scores"][m]["logp"] for m in a["scores"]}
  result.append(dict(id=a["id"],kind=a["kind"],margin=margins,interaction=margins["AF"]-margins["A"]-margins["F"]+margins["0"]))
 print("RESULT",save(O/"result.json",{"status":"ACTUAL_EXPLICIT_SEMANTIC_CONTRASTS","plan_sha256":sha(O/"plan.json"),"files":files,"paths":out,"margins":result,"limits":p["limits"]}),json.dumps(result),flush=True)
if __name__=="__main__":{"prepare":prepare,"analyze":analyze}[sys.argv[1]]()
