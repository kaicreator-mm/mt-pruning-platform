"""Frozen synthetic gold vectors from accepted N01 Python implementation."""
import json,random,sys,subprocess
from pathlib import Path
from support_lookup import signature
def run(exe):
 r=random.Random(127);cases=[]
 for n in (2,3):
  keys=[tuple('T:'+str(r.randrange(120832)) for _ in range(n)) for _ in range(256)]
  keys += [tuple(['D: 123','D:၉၉','D:\t456'][:n]),tuple(['D:'+' '*170+'123','T:9','T:10'][:n]),tuple(['D: \"12','D:\\34','T:1'][:n])]
  for k in keys:
   for head,v in enumerate(signature(n,k)):
    cases.append((n,head,k,v))
 p=''.join(' '.join(map(str,[n,h,*[s.encode().hex() for s in k]]))+'\n' for n,h,k,v in cases)
 o=subprocess.check_output([str(exe)],input=p,text=True).splitlines()
 assert len(o)==len(cases)
 assert [int(x) for x in o]==[v for n,h,k,v in cases]
 return {'status':'ACTUAL_CPP_PYTHON_SHARED_HASH_PASS','vectors':len(cases),'all_equal':True,'synthetic_only':True,'native_model_runtime':'NOT_RUN','gold_vectors':[{'order':n,'head':h,'key':k,'row':v} for n,h,k,v in cases[-12:]]}
if __name__=='__main__':print(json.dumps(run(Path(sys.argv[1]).resolve()),indent=2,ensure_ascii=False,sort_keys=True))
