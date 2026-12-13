"""Native K128/K64 paired long-text baseline; existing authored development cases only.
Existing evaluator and runtime, no fit loader, training, or candidate promotion."""
import hashlib,json,os,re,subprocess,sys,time
from pathlib import Path
R=Path('/home/cc/.cache/mt-pruning')
OUT=Path(__file__).resolve().parent
RUN='r38r4-native-longtext-20261214-v1'
HOLDER='mt-r38r4-native-longtext'
PY=R/'r29-k64-qlora-feas-v1/venv/bin/python'
EPY=Path('/home/cc/miniconda3/envs/mt-pruning/bin/python')
V=R/'r30-k64-distill-v2'
LEASE=Path('/home/cc/audio-kg-full-two-r10/operator/research-r9/lease/v100_lease.sh')
LD=Path('/home/cc/.cache/v100-shared-lease')
TOK=R/'hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06'
MODELS={'K128_Q4':(R/'r30-fast-teacher-v1/k128-q4_k_m.gguf','5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619',18236702240),'K64_FUSION':(R/'r32-capability-recovery-v2/anchor-fusion-v1/k64-q4mp.gguf','a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170',11294002976)}
PINS={V/'make-eval-plan.py':'565ed5a4377e1c9d5595e04485fd9810d050e9ac8668bde3ad9808c798ee20af',V/'evaluate-models.py':'e4f88f6fbf4f50cb7077b31c841dd58e38fdb468ce5e6304d2425e0632e24522',R/'r29-depth-study-v1/depth-wave.py':'cef83b1265302fe2119b0ac07bf2e6e314ba2a0cf4663bf4609aad63160aaa71',R/'r29-alt-pilot-v1/delivery/native156-plan.json':'67a5e17f30858d609ff579b28d8ad86449acdac6f466dd70cd75718d9801c792',TOK/'tokenizer.json':'ad96ef9f641b79bb63807bea87cecf1dd0534325b463dad44cccbb3d0c571db7'}
ZH1='如果明天上午仓库还没有收到新包装材料，就先不要发货。已经装箱的商品可以留在原来的货架上，但必须把标签有误的两箱单独放好。'
MY1='မနက်ဖြန် မနက်ပိုင်းမှာ ဂိုဒေါင်က ထုပ်ပိုးပစ္စည်းအသစ်တွေ မရသေးရင် ကုန်ပစ္စည်းတွေကို အရင်မပို့ပါနဲ့။ သေတ္တာထဲ ထည့်ပြီးသားပစ္စည်းတွေကို မူလစင်ပေါ်မှာ ထားလို့ရပေမဲ့ တံဆိပ်မှားနေတဲ့ သေတ္တာနှစ်လုံးကို သီးသန့်ထားရပါမယ်။'
ZH3='更新程序之前，请先备份配置文件和数据库，并确认备份可以正常读取。不要删除旧版本，因为新版本可能无法兼容某些设备。如果安装过程中出现错误，应记录错误信息和发生时间，然后恢复原来的配置。'
MY3='ပရိုဂရမ်ကို အပ်ဒိတ်မလုပ်ခင် ဆက်တင်ဖိုင်တွေနဲ့ ဒေတာဘေ့စ်ကို အရင် အရန်ကူးယူပြီး အရန်ကူးထားတာတွေကို ပုံမှန်ဖတ်လို့ရကြောင်း အတည်ပြုပါ။ ဗားရှင်းအသစ်က စက်ပစ္စည်းတချို့နဲ့ ကိုက်ညီမှုမရှိနိုင်လို့ ဗားရှင်းဟောင်းကို မဖျက်ပါနဲ့။ တပ်ဆင်နေစဉ် အမှားဖြစ်ရင် အမှားစာသားနဲ့ ဖြစ်ပွားချိန်ကို မှတ်တမ်းတင်ပြီး မူလဆက်တင်တွေကို ပြန်ထားပါ။'
CASES=[('b01-zh-my','zh-my',ZH1,MY1),('b01-my-zh','my-zh',MY1,ZH1),('b03-zh-my','zh-my',ZH3,MY3),('b03-my-zh','my-zh',MY3,ZH3)]
PREVIOUS=['el03-r38-r4-long-context-v1.service','el03-r38-r4-numeric-contrast-v1.service','el03-r38-r4-loop-semantic-v1.service','el03-r38-r4-native-numeral-v1.service','el03-r38-r4-numeral-route-v1.service','el03-r38-r4-engram-position-v1.service']
LONG=R/'r38r4-long-context-20261213-v1'
NATIVE=R/'r38r4-native-numeral-controller-20261214-v1'
def need(x,msg):
 if not x:raise RuntimeError(msg)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(n,x):
 with (OUT/n).open('x') as f:json.dump(x,f,ensure_ascii=False,allow_nan=False);f.write('\n')
def legacy(s):
 try:return json.loads(s)
 except json.JSONDecodeError:
  s=re.sub(r'("(?:mt_units|mt_active_units)":)""""',r'\1""',s)
  s=re.sub(r'("locks":)""([^"\\\r\n]*)""(?=,)',r'\1"\2"',s)
  return json.loads(s)
def check():
 for p,h in PINS.items():need(sha(p)==h,'pin '+str(p))
 for p,_,n in MODELS.values():need(p.stat().st_size==n,'model size')
 need(PY.is_file() and EPY.is_file(),'python')
def preflight():
 check()
 from transformers import AutoTokenizer
 tok=AutoTokenizer.from_pretrained(str(TOK),local_files_only=True,trust_remote_code=False)
 need(tok.eos_token_id==120025,'EOS')
 rows=[]
 for ident,d,s,ref in CASES:
  prompt=('将以下文本翻译为 \x60缅甸语\x60，注意**只需要输出翻译后的结果，不要额外解释**：\n\n\x60'+s+'\x60') if d=='zh-my' else ('Translate the following text into \x60Chinese\x60. Note that you should **only output the translated result without any additional explanation**:\n\n\x60'+s+'\x60')
  ids=tok.apply_chat_template([{'role':'user','content':prompt}],add_generation_prompt=True,tokenize=True,return_dict=True)['input_ids']
  if ids and isinstance(ids[0],list):ids=ids[0]
  need(ids and all(type(i)==int and 0<=i<120818 for i in ids),'prompt ID')
  rows.append(dict(id=ident,direction=d,source=s,reference=ref,prompt_ids=ids))
 dump('panel.json',dict(scope='REUSED_AUTHORED_LONGTEXT_DEVELOPMENT_NOT_FIT',rows=rows))
 dump('preflight.json',dict(status='CPU_PREFLIGHT_PASS',panel_sha256=sha(OUT/'panel.json'),prompt_lengths=[len(r['prompt_ids']) for r in rows],requests=12,optimizer_updates=0,model_hash_check='worker'))
 print((OUT/'preflight.json').read_text(),flush=True)
def worker():
 check()
 v=legacy((LD/'lease.json').read_text())
 need(v['holder']==HOLDER and v['batch']==RUN and v['unit']==RUN,'lease identity')
 need(sha(OUT/'panel.json')==json.loads((OUT/'preflight.json').read_text())['panel_sha256'],'panel drift')
 args=[str(EPY),'-I','-B',str(V/'make-eval-plan.py'),str(OUT/'plan.json'),RUN,str(OUT/'panel.json'),'--note','R38-R4 K128 Q4 vs K64 Fusion matched native runtime and CPU offload, existing b01/b03 long-text development cases. No KD or fit data. Original reference text retained; evaluate source-grounded facts, not only chrF++.']
 for a,(p,_,_) in MODELS.items():args+=['--model',f'{a}={p},n_cpu_moe=14']
 subprocess.run(args,check=True)
 plan=json.loads((OUT/'plan.json').read_text())
 need(plan['max_requests']==12 and len(plan['models'])==2,'request count')
 for m in plan['models']:
  p,h,n=MODELS[m['name']];need(m['sha256']==h and m['bytes']==n and m['path']==str(p) and m['n_cpu_moe']==14,'model identity')
 subprocess.run([str(EPY),'-I','-B',str(V/'evaluate-models.py'),str(OUT/'plan.json'),sha(OUT/'plan.json')],check=True)
 done=json.loads((R/RUN/'complete.json').read_text())
 need(done['requests']==12 and done['result_sha256']==sha(R/RUN/'result.json'),'terminal result')
def controller():
 check()
 need(not (R/RUN).exists(),'existing run')
 dump('controller.json',dict(status='WAITING_PREVIOUS_AND_RESOURCE',batch=RUN))
 end=time.monotonic()+57600
 while time.monotonic()<end:
  try:
   if any(subprocess.check_output(['systemctl','--user','show',u,'-p','ActiveState','--value'],text=True,timeout=10).strip() in ('active','activating','deactivating','reloading') for u in PREVIOUS):
    time.sleep(30);continue
   s=legacy(subprocess.check_output([str(LEASE),'status'],text=True,timeout=15))
   ready=(s['lease'] is None and s['locks_all_free']==1 and s['gpu_used_mib']==0 and s['gpu_compute_apps']==0 and s['mt_procs']==0 and s['mt_active_units']=='' and s['free_bytes']>=12<<30 and s['load1']<6)
  except (ValueError,KeyError,TypeError,subprocess.SubprocessError):ready=False
  if ready:break
  time.sleep(30)
 else:
  dump('terminal.json',dict(status='RESOURCE_DEFERRED_NO_WORKER'));return 0
 # Do not spend GPU on a baseline unless prerequisite matched results exist.
 if not (NATIVE/'terminal.json').is_file() or json.loads((NATIVE/'terminal.json').read_text()).get('status')!='DEVELOPMENT_DIAGNOSTIC_TERMINAL':
  dump('terminal.json',dict(status='PREREQUISITE_INCOMPLETE_NO_WORKER',reason='native numeral terminal'));return 0
 for n in ('b01','b03'):
  p=LONG/n
  if not (p/'terminal.json').is_file() or not (p/'result.json').is_file() or json.loads((p/'terminal.json').read_text()).get('status')!='DEVELOPMENT_DIAGNOSTIC_TERMINAL':
   dump('terminal.json',dict(status='PREREQUISITE_INCOMPLETE_NO_WORKER',reason=n));return 0
  rr=json.loads((p/'result.json').read_text())['rows']
  need(len(rr)==6,'long-text result shape')
  for ident,d,src,ref in CASES:
   if ident.startswith(n):
    rows=[r for r in rr if r['direction']==d]
    need(len(rows)==3 and all(r['source']==src and r['reference']==ref for r in rows),'exact prior panel mismatch')
 need(RUN not in (LD/'history.ndjson').read_text(),'prior batch')
 rc=subprocess.call([str(LEASE),'run','--holder',HOLDER,'--project','mt-pruning-platform','--batch',RUN,'--kind','gpu','--unit',RUN,'--max-minutes','60','--hold-akg-lock','--',str(PY),'-B',str(Path(__file__).resolve()),'worker'])
 events=[]
 for line in (LD/'history.ndjson').read_text().splitlines():
  if RUN in line:
   try:events.append(legacy(line))
   except ValueError:pass
 rel=[e for e in events if e.get('event')=='release' and e.get('batch')==RUN and e.get('holder')==HOLDER]
 acq=[e for e in events if e.get('event')=='acquire' and e.get('batch')==RUN and e.get('holder')==HOLDER]
 ok=rc==0 and len(rel)==len(acq)==1 and rel[0].get('tree_terminated') is True and rel[0].get('rc')==0 and (R/RUN/'complete.json').is_file()
 dump('terminal.json',dict(status='DEVELOPMENT_DIAGNOSTIC_TERMINAL' if ok else 'HOLD_NO_REPLAY',rc=rc,release=rel[-1] if rel else None))
 return 0 if ok else 4
if __name__=='__main__':
 os.umask(0o077)
 if sys.argv[1]=='preflight':preflight()
 elif sys.argv[1]=='worker':worker()
 elif sys.argv[1]=='controller':sys.exit(controller())
 else:raise SystemExit(64)
