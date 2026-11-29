"""Bind already-exposed calibration prompt/forced token identities. No corpus selection."""
import hashlib,json,pathlib,sys
P=pathlib.Path
PANEL="7db3f8a5785e89c2c487fda774915aa2496191290e1ee0ab24ea8f64f59d091f"
JOURNAL="aa5a820d3b78729a1fa77737735978f870359a8afee896a493e62df187870f3d"
FREEZE="58af612b7bc7ce28018de14b99fb18169efa6e0432fe4f8353e5c94353677d3c"
MASK="23d615b5f6e33af73c008729a34b3a0dbe9713508a5fd299b72ee9559180e8e7"
def need(x,m):
 if not x:raise ValueError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def canon(x):return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def bind_rows(panel,journal,freeze):
 rows=panel["rows"];need(len({r["id"] for r in rows})==len(rows) and all(r["id"].startswith("calibration:") for r in rows),"exposed panel")
 base=[r for r in journal if not r["repeat"]];j={r["id"]:r for r in base};need(len(j)==len(base) and set(j)=={r["id"] for r in rows},"teacher coverage")
 lookup={r["id"]:r for r in rows};out={}
 for f in freeze["rows"]:
  k=f["id"];r=lookup[k];p=r["prompt_ids"];z=j[k]["raw_tokens"];t=z[:8]
  need(r["direction"]==f["direction"] and len(z)>=9 and len(p)==f["prompt_tokens"] and len(t)==f["forced_tokens"]==8,"frozen scope")
  need(all(type(v) is int and 0<=v<200000 for v in p+t) and sha(canon(p))==f["prompt_sha256"] and sha(canon(t))==f["forced_sha256"],"token identity")
  need(f["direction"] not in out,"direction duplicate")
  out[f["direction"]]=dict(id=k,prompt=p,forced=t)
 return out
def real_bind(panel,journal,freeze):
 need(sha(panel)==PANEL and sha(journal)==JOURNAL and sha(freeze)==FREEZE,"pinned exposed evidence")
 p=json.loads(panel);need(len(p["rows"])==62,"panel size")
 out=bind_rows(p,[json.loads(x) for x in journal.splitlines()],json.loads(freeze))
 need(set(out)=={"zh-my","my-zh","zh-en","en-zh","en-my","my-en"},"six directions");return out
def encode(run,inputs,mask):
 need(sha(canon(mask))==MASK,"mask digest");return _encode(run,inputs,mask)
def _encode(run,inputs,mask):
 d=run["row"]["direction"];v=inputs[d];need(v["id"]==run["row"]["id"],"row ID")
 p=v["prompt"];z=v["forced"];need(len(p)==run["row"]["prompt_tokens"] and len(z)==8,"positions")
 need(sha(canon(p))==run["row"]["prompt_sha256"] and sha(canon(z))==run["row"]["forced_sha256"],"frozen token hash")
 need(set(mask)==set(map(str,range(1,48))) and all(len(x)==96 and x==sorted(set(x)) and all(type(i) is int and 0<=i<128 for i in x) for x in mask.values()),"mask schema")
 mode={"full128":"full","noop128":"full","masked128":"masked","compact96":"compact"}[run["path"]];width=96 if mode=="compact" else 128
 need(width==run["width"],"path width")
 fields=[width,len(p)]+p+z+[i for l in range(1,48) for i in mask[str(l)]]
 return mode,(" ".join(map(str,fields))+"\n").encode()
def selftest():
 k="calibration:zh-my:0";p=[1,2,3];z=list(range(10));d="zh-my"
 f=dict(id=k,direction=d,prompt_tokens=3,forced_tokens=8,prompt_sha256=sha(canon(p)),forced_sha256=sha(canon(z[:8])))
 panel=dict(rows=[dict(id=k,direction=d,prompt_ids=p)])
 j=[dict(id=k,repeat=False,raw_tokens=z)];i=bind_rows(panel,j,dict(rows=[f]))
 mask={str(l):list(range(96)) for l in range(1,48)}
 for name in ("full128","noop128","masked128","compact96"):
  run=dict(path=name,width=96 if name=="compact96" else 128,row=f)
  mode,b=_encode(run,i,mask);assert len(b.split())==2+3+8+47*96
 try:bind_rows(panel,j,dict(rows=[dict(f,forced_sha256="0"*64)]))
 except ValueError:pass
 else:raise AssertionError("token tamper accepted")
 print("PASS synthetic exposed-token binding and runner input serialization; exact real token files/EOG NOT_RUN")
if __name__=="__main__":
 need(sys.argv[1:]==["--selftest"],"REAL CLI DISABLED");selftest()
