import json
from transformers import AutoTokenizer
p='/home/cc/.cache/mt-pruning/hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06'
t=AutoTokenizer.from_pretrained(p,local_files_only=True,trust_remote_code=False)
words=['စာအုပ်','တံခါး','ရေ','ဆေး','မြို့','ပစ္စည်း','အချိန်','ကား','ကျောင်း','ဆေးရုံ','စာရွက်','စာအုပ်ဆိုင်']
prefixes=['',' ','ဒီ','ဒီ ','အဲဒီ ','အသစ် ']
rows=[]
for w in words:
 a=[]
 for s in prefixes:
  text=s+w;ids=t.encode(text,add_special_tokens=False)
  a.append(dict(prefix=s,token_suffix=ids[-2:],char_suffix=text[-2:],byte_suffix=text.encode('utf8')[-6:].hex()))
 rows.append(dict(word=w,token_variants=len({tuple(x['token_suffix']) for x in a}),char_variants=len({x['char_suffix'] for x in a}),byte_variants=len({x['byte_suffix'] for x in a}),rows=a))
print(json.dumps(dict(scope='AUTHORED_TOKENIZER_GEOMETRY_NOT_TRAINING',rows=rows),ensure_ascii=False))
