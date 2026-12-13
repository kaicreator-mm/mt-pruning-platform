import ast,pathlib,hashlib,json
from transformers import AutoTokenizer
p=pathlib.Path('/home/cc/.cache/mt-pruning')
f=p/'r38r4-numeric-contrast-20261214-v3/numeric_contrast_successor.py'
t=ast.parse(f.read_text());cases=next(ast.literal_eval(n.value) for n in t.body if isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id=='CASES' for x in n.targets))
tokdir=p/'hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06'
tok=AutoTokenizer.from_pretrained(str(tokdir),local_files_only=True,trust_remote_code=False)
assert tok.eos_token_id==120025
rows=[]
for i,(d,s,good,bad,family) in enumerate(cases):
 a=tok.encode(good,add_special_tokens=False);b=tok.encode(bad,add_special_tokens=False)
 k=0
 for x,y in zip(a,b):
  if x!=y:break
  k+=1
 z=0
 for x,y in zip(a[::-1],b[::-1]):
  if x!=y or z>=min(len(a),len(b))-k:break
  z+=1
 ga=a[k:len(a)-z if z else len(a)];ba=b[k:len(b)-z if z else len(b)]
 rows.append(dict(case=i,direction=d,family=family,good_tokens=len(a),bad_tokens=len(b),shared_prefix=k,shared_suffix=z,good_divergent_ids=ga,bad_divergent_ids=ba,first_good=a[k],first_bad=b[k],good_divergent_text=tok.decode(ga),bad_divergent_text=tok.decode(ba),same_suffix_after_divergence=bool(z)))
assert len(rows)==6 and all(x['shared_prefix']>0 and x['first_good']!=x['first_bad'] for x in rows)
print(json.dumps(dict(scope='CPU_TOKENIZER_GEOMETRY_AUTHORED_NUMERIC_PROBES_ONLY',source_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),tokenizer_sha256=hashlib.sha256((tokdir/'tokenizer.json').read_bytes()).hexdigest(),rows=rows),ensure_ascii=False))
