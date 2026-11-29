"""Author-side separate implementation of R26 corpus scores, no inference."""
import hashlib,json,pathlib,sys,collections,platform
import sacrebleu,numpy
P=pathlib.Path
root=P(sys.argv[1]);assert sacrebleu.__version__=="2.6.0"
def sha(b):return hashlib.sha256(b).hexdigest()
def read(p,h):
 b=p.read_bytes();assert sha(b)==h,str(p);return json.loads(b)
panel=read(root/"panel.json","7db3f8a5785e89c2c487fda774915aa2496191290e1ee0ab24ea8f64f59d091f")
r1=read(root/"report.json","63a1757109175ff291d08619f3539200c33d2058fd9dc9335ce739ab414611a2")
r2=read(root/"n4-report.json","c74ab67d43c26254708050726e309f03ffbbd5318ca1694a554ba3905cb7e078")
manifest=read(root/"native-evidence-v1-manifest.json","ad12acbbb8799c3d3a7f9fbf7f5dfbb70e30b90298b0702576fc44e29246f5e7")
ids=[r["id"] for r in panel["rows"]]+panel["repeat_ids"];assert len(ids)==68
out={};results={}
for name in ("128","96","guarded96","r25p2","r26e1"):
 p=root/name/"runs.jsonl";b=p.read_bytes();assert sha(b)==manifest["files"][name+"/runs.jsonl"];a=[json.loads(l) for l in b.splitlines()]
 assert [r["id"] for r in a]==ids
 seen={}
 for r in a:
  if r["repeat"]:assert r["raw_tokens"]==seen[r["id"]]["raw_tokens"] and r["text"]==seen[r["id"]]["text"]
  else:assert r["id"] not in seen;seen[r["id"]]=r
 out[name]=seen
for d in ("zh-my","my-zh","zh-en","en-zh","en-my","my-en"):
 rows=[r for r in panel["rows"] if r["direction"]==d];results[d]={}
 for n,a in out.items():
  score=sacrebleu.corpus_chrf([a[r["id"]]["text"] for r in rows],[[r["reference"] for r in rows]],char_order=6,word_order=2,beta=2,remove_whitespace=True).score
  expected=(r2 if n=="r26e1" else r1)["directions"][d]["models"][n]["score"];assert abs(score-expected)<1e-10,(d,n,score,expected)
  results[d][n]=score
print(json.dumps(dict(status="PASS_SEPARATE_AUTHOR_SCORE_RECOMPUTATION_NOT_INDEPENDENT_REVIEW",python=sys.version,numpy=numpy.__version__,sacrebleu=sacrebleu.__version__,platform=platform.platform(),metric="chrF++ char6 word2 beta2 whitespace excluded",scores=results,verified_scores=30,requests=340,limitations="Corpus scores only; not new independent inference, bootstrap, semantic errors or historical Fit replay."),sort_keys=True,indent=2))
