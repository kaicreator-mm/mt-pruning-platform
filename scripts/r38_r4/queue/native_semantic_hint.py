"""Bounded semantic instruction contrast on already authored development cases on the already executed authored panel.
No fit, new model training, protected panel, or promotion. New prompts, not a replay of the historical panel.
"""
import pathlib,json,hashlib,subprocess,os,datetime,time,sys
R=pathlib.Path('/home/cc/.cache/mt-pruning')
OUT=pathlib.Path(__file__).resolve().parent
RUN='r38r4-native-semantic-hint-20261214-v1'
HOLDER='mt-r38r4-native-semantic-hint'
UNIT='el03-r38-r4-native-k96-capacity-v1.service'
LEASE=pathlib.Path('/home/cc/audio-kg-full-two-r10/operator/research-r9/lease/v100_lease.sh')
LD=pathlib.Path('/home/cc/.cache/v100-shared-lease')
EPY=pathlib.Path('/home/cc/miniconda3/envs/mt-pruning/bin/python')
V=R/'r30-k64-distill-v2'
PINS={LEASE:'94d860a07defdbc509018b231def86be58ec115deacfda0503ec7d4bf59442e3',V/'make-eval-plan.py':'565ed5a4377e1c9d5595e04485fd9810d050e9ac8668bde3ad9808c798ee20af',V/'evaluate-models.py':'e4f88f6fbf4f50cb7077b31c841dd58e38fdb468ce5e6304d2425e0632e24522',R/'r29-alt-pilot-v1/delivery/native156-plan.json':'67a5e17f30858d609ff579b28d8ad86449acdac6f466dd70cd75718d9801c792'}
TOK=R/'hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06'
PINS[TOK/'tokenizer.json']='ad96ef9f641b79bb63807bea87cecf1dd0534325b463dad44cccbb3d0c571db7'
MODELS={'K96_SWAP8_Q4':(R/'r28-candidates/swap8-96-q4_k_m.gguf',13933995680),'K64_R37_DIRECT':(R/'r37-d03-donor-migration-v1/direct/k64-r37.gguf',11294002976)}
EXPECTED={'K96_SWAP8_Q4':'adfbede85ca07d13646a5abd835c8974e73a12e23ad07287bec3d3bcc053290d','K64_R37_DIRECT':'69df1efda44a1d0197b6f2791b860c0874060c278fdbdfe4381a9989db5efe44'}
CASES=[["zh-time-words","zh-my","请在下午五点前提交报告，不要等到六点。","ညနေ ၅ နာရီမတိုင်မီ အစီရင်ခံစာကို တင်ပေးပါ။ ၆ နာရီအထိ မစောင့်ပါနှင့်။"],["zh-time-digits","zh-my","请在下午5点前提交报告，不要等到6点。","ညနေ ၅ နာရီမတိုင်မီ အစီရင်ခံစာကို တင်ပေးပါ။ ၆ နာရီအထိ မစောင့်ပါနှင့်။"],["zh-count-words","zh-my","先送三十六箱水，不是六十三箱；剩下的明天再送。","ရေ ၃၆ ပုံးကို အရင်ပို့ပါ။ ၆၃ ပုံး မဟုတ်ပါ။ ကျန်တာကို မနက်ဖြန်မှ ပို့ပါ။"],["zh-count-digits","zh-my","先送36箱水，不是63箱；剩下的明天再送。","ရေ ၃၆ ပုံးကို အရင်ပို့ပါ။ ၆၃ ပုံး မဟုတ်ပါ။ ကျန်တာကို မနက်ဖြန်မှ ပို့ပါ။"],["my-time-words","my-zh","ညနေ ငါးနာရီမတိုင်မီ အစီရင်ခံစာကို တင်ပေးပါ။ ခြောက်နာရီအထိ မစောင့်ပါနှင့်။","请在下午五点前提交报告，不要等到六点。"],["my-time-digits","my-zh","ညနေ ၅ နာရီမတိုင်မီ အစီရင်ခံစာကို တင်ပေးပါ။ ၆ နာရီအထိ မစောင့်ပါနှင့်။","请在下午五点前提交报告，不要等到六点。"],["my-count-words","my-zh","ရေ သုံးဆယ့်ခြောက်ပုံးကို အရင်ပို့ပါ။ ခြောက်ဆယ့်သုံးပုံး မဟုတ်ပါ။ ကျန်တာကို မနက်ဖြန်မှ ပို့ပါ။","先送三十六箱水，不是六十三箱；剩下的明天再送。"],["my-count-digits","my-zh","ရေ ၃၆ ပုံးကို အရင်ပို့ပါ။ ၆၃ ပုံး မဟုတ်ပါ။ ကျန်တာကို မနက်ဖြန်မှ ပို့ပါ။","先送三十六箱水，不是六十三箱；剩下的明天再送。"]]
def need(x,m):
 if not x:raise RuntimeError(m)
def read(p):return json.loads(p.read_text())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def dump(p,x):
 with p.open('x') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
def check():
 for p,h in PINS.items():need(sha(p)==h,'asset drift '+str(p))
 for p,n in MODELS.values():need(p.stat().st_size==n,'model size')
def build_panel():
 from transformers import AutoTokenizer
 tok=AutoTokenizer.from_pretrained(str(TOK),local_files_only=True,trust_remote_code=False)
 need(tok.eos_token_id==120025,'EOS')
 rows=[]
 for ident,d,s,ref in CASES:
  prompt=('将以下文本翻译为 \x60缅甸语\x60，注意**只需要输出翻译后的结果，不要额外解释**：\n\n\x60'+s+'\x60') if d=='zh-my' else ('Translate the following text into \x60Chinese\x60. Note that you should **only output the translated result without any additional explanation**:\n\n\x60'+s+'\x60')
  # General translation constraints, not instance-specific answers, reference, or number values.
  hint='严格保留数量、计量单位、时间、否定范围和指令语气；不要把指令改成承诺。' if d=='zh-my' else 'Preserve quantities, measurement units, time, scope of negation, and directive force. Do not turn instructions into promises.'
  prompt=hint+'\n\n'+prompt
  ids=tok.apply_chat_template([{'role':'user','content':prompt}],add_generation_prompt=True,tokenize=True,return_dict=True)['input_ids']
  if ids and isinstance(ids[0],list):ids=ids[0]
  need(ids and all(type(i)==int and 0<=i<120818 for i in ids),'prompt ID')
  rows.append(dict(id=ident,direction=d,source=s,reference=ref,prompt_ids=ids))
 dump(OUT/'panel.json',dict(scope='AUTHORED_DEVELOPMENT_GENERIC_SEMANTIC_HINT_NOT_FIT',rows=rows))
def stage():
 check()
 subprocess.run([str(R/'r29-k64-qlora-feas-v1/venv/bin/python'),'-B',str(pathlib.Path(__file__).resolve()),'build_panel'],check=True,env={**os.environ,'CUDA_VISIBLE_DEVICES':''})
 rows=read(OUT/'panel.json')['rows'];need(len(rows)==8,'panel count')
 args=[str(EPY),'-I','-B',str(V/'make-eval-plan.py'),str(OUT/'plan.json'),RUN,str(OUT/'panel.json'),'--note','R38-R4 generic source-independent semantic preservation instruction versus existing exact baseline on eight exposed development prompts; two candidate artifacts, no reference injection, no fit or promotion.']
 for k,(p,n) in MODELS.items():args+=['--model',f'{k}={p},n_cpu_moe=14']
 subprocess.run(args,check=True)
 p=read(OUT/'plan.json');need(p['rows']==8 and p['max_requests']==20 and p['panel_sha256']==sha(OUT/'panel.json'),'plan')
 for m in p['models']:
  path,n=MODELS[m['name']];need(m['path']==str(path) and m['bytes']==n and m['n_cpu_moe']==14 and m['ctx']==2048 and m['sha256']==EXPECTED[m['name']],'model plan')
 dump(OUT/'preflight.json',dict(status='CPU_PREFLIGHT_PASS',panel_sha256=sha(OUT/'panel.json'),plan_sha256=sha(OUT/'plan.json'),requests=20,models=p['models'],prompt_lengths=[len(x['prompt_ids']) for x in rows]))
 print((OUT/'preflight.json').read_text(),flush=True)
def worker():
 check();r=read(OUT/'preflight.json');need(sha(OUT/'plan.json')==r['plan_sha256'] and sha(OUT/'panel.json')==r['panel_sha256'],'plan drift')
 lease=read(LD/'lease.json');need(lease['holder']==HOLDER and lease['batch']==RUN and lease['unit']==RUN,'lease')
 subprocess.run([str(EPY),'-I','-B',str(V/'evaluate-models.py'),str(OUT/'plan.json'),r['plan_sha256']],check=True)
 done=read(R/RUN/'complete.json');need(done['requests']==20 and done['result_sha256']==sha(R/RUN/'result.json'),'result')
def status():return json.loads(subprocess.check_output([str(LEASE),'status'],text=True,timeout=15))
def ready(s):return s['lease'] is None and s['locks_all_free']==1 and s['gpu_used_mib']==0 and s['gpu_compute_apps']==0 and s['mt_procs']==0 and s['mt_active_units']=='' and s['free_bytes']>=12<<30 and s['load1']<6
def controller():
 check();need(not (R/RUN).exists() and RUN not in (LD/'history.ndjson').read_text(),'prior attempt')
 dump(OUT/'controller.json',dict(status='WAITING_RESOURCE',batch=RUN))
 end=time.monotonic()+36000
 while time.monotonic()<end:
  try:
   if ready(status()):break
  except (ValueError,KeyError,TypeError,subprocess.SubprocessError):pass
  time.sleep(20)
 else:
  dump(OUT/'terminal.json',dict(status='RESOURCE_DEFERRED_NO_WORKER'));return 0
 need(RUN not in (LD/'history.ndjson').read_text(),'prior batch')
 rc=subprocess.call([str(LEASE),'run','--holder',HOLDER,'--project','mt-pruning-platform','--batch',RUN,'--kind','gpu','--unit',RUN,'--max-minutes','60','--hold-akg-lock','--',str(EPY),'-B',str(pathlib.Path(__file__).resolve()),'worker'])
 ev=[json.loads(x) for x in (LD/'history.ndjson').read_text().splitlines() if RUN in x]
 a=[x for x in ev if x.get('event')=='acquire' and x.get('batch')==RUN and x.get('holder')==HOLDER];r=[x for x in ev if x.get('event')=='release' and x.get('batch')==RUN and x.get('holder')==HOLDER]
 ok=rc==0 and len(a)==len(r)==1 and r[0]['tree_terminated'] is True and r[0]['rc']==0 and (R/RUN/'complete.json').exists()
 dump(OUT/'terminal.json',dict(status='DEVELOPMENT_DIAGNOSTIC_TERMINAL' if ok else 'HOLD_NO_REPLAY',rc=rc,release=r[-1] if r else None))
 return 0 if ok else 4
if __name__=='__main__':
 os.umask(0o077)
 if sys.argv[1]=='stage':stage()
 elif sys.argv[1]=='build_panel':build_panel()
 elif sys.argv[1]=='worker':worker()
 elif sys.argv[1]=='controller':sys.exit(controller())
 else:raise SystemExit(64)
