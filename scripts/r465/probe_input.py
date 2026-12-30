"""Run with the R46.5 working directory on PYTHONPATH, CUDA hidden, CPU FP32.
Usage: copy into diag/probe, run from R46.5 with the mt-r39-dense-r1 interpreter.
Only Dev100 my-zh. Each record stores old-only and full-vocabulary reference NLL.
Use a fresh diag directory for an independent replay.
"""
from plan import *
import torch,time,statistics,os
from transformers import AutoTokenizer,AutoModelForCausalLM
from peft import PeftModel
from safetensors.torch import load_file
sys.path.insert(0,str(SRC))
from fresh_dev_eval import hf
base=AutoTokenizer.from_pretrained(M,local_files_only=True)
rows=lines(C/'r45-w25-quick-v1/quick.jsonl')
ps,budget,_=hf.prompts(base,rows,M.name)
assert budget=='973a3ade76a551e4d68e4a4faf41bd472ceb1ebaba0e8d85c1bf699fbf20ba98'
dev=[(a,b) for a,b in zip(rows,ps,strict=True) if a['direction']=='my-zh'];assert len(dev)==50
net=AutoModelForCausalLM.from_pretrained(M,local_files_only=True,dtype=torch.float32).eval()
net.resize_token_embeddings(121842,mean_resizing=False)
for n in ['G01','G05','G03']:
 o=ROOT/n/'pilot/out'
 if n=='G01':model=PeftModel.from_pretrained(net,o/'adapter',adapter_name=n)
 else:
  model.load_adapter(o/'adapter',adapter_name=n)
  net.get_input_embeddings().weight.data[120818:120818+int(read(ROOT/n/'pilot/plan.json')['experiment']['extra'])].copy_(load_file(str(o/'rows.safetensors'))['rows'])
 model.set_adapter(n);model.eval()
 tok=AutoTokenizer.from_pretrained(ROOT/n,local_files_only=True)
 for mode in (['old'] if n=='G01' else ['new','old']):
  stats=[]
  for a,b in dev:
   p=b['prompt_ids'];s=base.decode(p,skip_special_tokens=False,clean_up_tokenization_spaces=False)
   if mode=='new':p=tok.encode(s,add_special_tokens=False)
   y=base.encode(a['reference'],add_special_tokens=False)
   with torch.inference_mode():
    h=net.model(input_ids=torch.tensor([p+y[:-1]]),use_cache=False).last_hidden_state[0,-len(y):]
    z=net.get_output_embeddings()(h)[:,:len(tok)]
    old=torch.nn.functional.cross_entropy(z[:,:120818],torch.tensor(y)).item()
    full=torch.nn.functional.cross_entropy(z,torch.tensor(y)).item()
    stats.append([old,full])
  print(n,mode,statistics.mean(i for i,j in stats),statistics.mean(j-i for i,j in stats),flush=True)
  save(ROOT/'diag'/f'{n}-{mode}.json',stats)
