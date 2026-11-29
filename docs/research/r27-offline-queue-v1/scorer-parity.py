"""Pinned SacreBLEU parity with public synthetic multilingual sentences only."""
import importlib.util,pathlib,random,json,hashlib,sys,math,importlib.metadata
import sacrebleu
from sacrebleu.metrics import CHRF
P=pathlib.Path
sp=importlib.util.spec_from_file_location("ranking",P(__file__).with_name("statistical-ranking.py"));r=importlib.util.module_from_spec(sp);sp.loader.exec_module(r)
assert sacrebleu.__version__=="2.6.0"
m=CHRF(word_order=2)
samples={
"zh":["三本书在桌上。","会议明天开始。","请不要开门。","火车八点到站。","甲",""],
"en":["Three books are on the table.","The meeting starts tomorrow.","Please do not open the door.","The train arrives at eight.","a",""],
"my":["စားပွဲပေါ်မှာ စာအုပ်သုံးအုပ် ရှိတယ်။","အစည်းအဝေး မနက်ဖြန် စမယ်။","တံခါး မဖွင့်ပါနဲ့။","ရထား ရှစ်နာရီမှာ ရောက်မယ်။","က",""]}
rng=random.Random(270029);maxerr=0;count=0
def stats(h,ref):return list(map(int,m._extract_corpus_statistics(h,[ref])[0])) if len(h)==1 else [list(map(int,v)) for v in m._extract_corpus_statistics(h,[ref])]
def compare(h,ref):
 global maxerr,count
 st=m._extract_corpus_statistics(h,[ref]);s=[sum(int(x) for x in a) for a in zip(*st)]
 actual=m.corpus_score(h,[ref]).score;other=r.score(s)
 maxerr=max(maxerr,abs(actual-other));count+=1
 assert abs(actual-other)<1e-10,(h,ref,actual,other)
 return actual
for lang,ls in samples.items():
 for a in ls:
  for b in ls:compare([a],[b])
 for _ in range(100):
  h=[rng.choice(ls) for j in range(8)];ref=[rng.choice(ls) for j in range(8)];compare(h,ref)
assert str(m.get_signature())==r.SIGNATURE,str(m.get_signature())
groups=[str(i) for i in range(32)];panel=dict(signature=r.SIGNATURE,groups=groups)
models={"teacher":{},"candidate":{}};texts={}
for d in r.DIRS:
 lang=d.split("-")[1];ls=samples[lang];refs=[ls[i%4] for i in range(32)]
 t=[v if i%7 else ls[(i+1)%4] for i,v in enumerate(refs)]
 c=[v if i%5 else ls[(i+2)%4] for i,v in enumerate(refs)]
 texts[d]=(refs,t,c)
 for name,h in (("teacher",t),("candidate",c)):
  models[name][d]=dict(zip(groups,[list(map(int,x)) for x in m._extract_corpus_statistics(h,[refs])]))
out=r.evaluate(panel,models,replicates=10000)
for d,(refs,t,c) in texts.items():
 assert abs(out["models"]["candidate"]["delta"][d]-(compare(c,refs)-compare(t,refs)))<1e-10
# Independent reference on first 64 shared index draws; verify parity for each direction and model.
rng=random.Random(270029)
for _ in range(64):
 ii=[rng.randrange(32) for _ in groups]
 for d,(refs,t,c) in texts.items():
  for h in (t,c):compare([h[i] for i in ii],[refs[i] for i in ii])
record=dict(status="SYNTHETIC_PINNED_SCORER_PARITY_PASS",version=sacrebleu.__version__,signature=str(m.get_signature()),comparisons=count,max_abs_error=maxerr,bootstrap=out,dependencies={n:importlib.metadata.version(n) for n in ("sacrebleu","numpy","regex","portalocker","lxml","tabulate","colorama")},limits="Synthetic public phrases only; 10k bootstrap executed, 64 shared draws independently compared via pinned scorer; no historical or prospective protected data.")
print(json.dumps(record,indent=2,sort_keys=True))
