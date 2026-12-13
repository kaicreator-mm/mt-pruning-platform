"""T01 long response EOS boundary diagnosis on existing authored development cases.
No fit loader, protected panel, optimizer, or candidate promotion."""
import datetime,hashlib,json,os,re,struct,subprocess,sys,time
from pathlib import Path
ROOT=Path('/home/cc/.cache/mt-pruning')
BASE=ROOT/'r32-capability-recovery-v2'
MEM=ROOT/'r38-r4-w1-memory-v1'
PRIOR=ROOT/'r38-r4-m02-memory-v1-01/worker'
T01=ROOT/'r38-r4-t01-error-ce-v1-01/worker'
TOK=ROOT/'hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06'
MODEL=BASE/'anchor-fusion-v1/k64-q4mp.gguf'
PY=ROOT/'r29-k64-qlora-feas-v1/venv/bin/python'
LEASE=Path('/home/cc/audio-kg-full-two-r10/operator/research-r9/lease/v100_lease.sh')
LD=Path('/home/cc/.cache/v100-shared-lease')
BATCH='r38r4-long-eos-20261214-v1'
HOLDER='mt-r38r4-long-eos'
OUT=Path(__file__).resolve().parent
PINS={BASE/'i60_gguf_linear.py':'f36d237e38492f80fa64632998bc81aa0582f37cfb9e589c0f55fabfb28ba7c6',
BASE/'i61_gguf_model.py':'a432080fcd56e76435f8d69edf62044aa75e618c39b15a5e42bfd1f83359dd35',
MEM/'memory.py':'e718c14593558dfb145689f4846043111401ffd270263642e572f09f949f3b0a',
MEM/'hierarchical_memory.py':'f094fd3a0e4dd7039cc835f98f28dce080e815bef55d36c89f0f98560a7b97d4',
MEM/'hierarchical_coverage.py':'7e8fb705ccca55b346e6453b4ab9f22e6b2ddc6618f18b7ede37e37da510cea6',
PRIOR/'HIERARCHICAL/12.pt':'d48bd17bb8ecad657922f5c2838aa693c63126ba27e4bab174e4e0ad0f5491b2',
PRIOR/'hierarchical-index.json':'cc1eb078926021fcc2c54b0cd42776af9b982a3d3501a5920813e61fe9414509',
PRIOR/'UNIGRAM/12.pt':'e15cd407b107c3f61aa2ed73baa2c604c048d0e90728459474c1421cdf9fbee7',
PRIOR/'NGRAM/12.pt':'baddfb046226941e19281a12c470803797920c187e7bb61abef251578d784313',
T01/'CE/12.pt':'1c8f7fc11fea64d32dae21515da3f8aa77daa05f24dc7141c3e82d91aed35aca',
T01/'ERROR_CE/12.pt':'d2e84fc1e5965fa5b2a54c6eadd1d6da9772c5b850bbcde2e58bd7fb604ad5b4',
TOK/'tokenizer.json':'ad96ef9f641b79bb63807bea87cecf1dd0534325b463dad44cccbb3d0c571db7'}
MODEL_SHA='a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170'
LONG=ROOT/'r38r4-long-context-20261213-v1'
PREVIOUS=('el03-r38-r4-long-context-v1.service','el03-r38-r4-numeric-contrast-v1.service','el03-r38-r4-loop-semantic-v1.service','el03-r38-r4-native-numeral-v1.service','el03-r38-r4-numeral-route-v1.service','el03-r38-r4-engram-position-v1.service','el03-r38-r4-native-longtext-v1.service')
CASES=[
('zh-my','更新程序之前，请先备份配置文件和数据库，并确认备份可以正常读取。不要删除旧版本，因为新版本可能无法兼容某些设备。如果安装过程中出现错误，应记录错误信息和发生时间，然后恢复原来的配置。','ပရိုဂရမ်ကို အပ်ဒိတ်မလုပ်ခင် ဆက်တင်ဖိုင်တွေနဲ့ ဒေတာဘေ့စ်ကို အရင် အရန်ကူးယူပြီး အရန်ကူးထားတာတွေကို ပုံမှန်ဖတ်လို့ရကြောင်း အတည်ပြုပါ။ ဗားရှင်းအသစ်က စက်ပစ္စည်းတချို့နဲ့ ကိုက်ညီမှုမရှိနိုင်လို့ ဗားရှင်းဟောင်းကို မဖျက်ပါနဲ့။ တပ်ဆင်နေစဉ် အမှားဖြစ်ရင် အမှားစာသားနဲ့ ဖြစ်ပွားချိန်ကို မှတ်တမ်းတင်ပြီး မူလဆက်တင်တွေကို ပြန်ထားပါ။','b03',('BASE','NGRAM','HIERARCHICAL')),
('zh-my','检查分为三个阶段：先核对设备清单，再检查设备运行情况，最后整理问题记录。已经解决的问题只需注明处理结果，不必重复处理。结束后请提交包含未解决事项的完整报告。','စစ်ဆေးမှုကို အဆင့်သုံးဆင့် ခွဲထားပါတယ်။ စက်ပစ္စည်းစာရင်းကို အရင်တိုက်စစ်ပါ၊ ပြီးရင် စက်တွေ အလုပ်လုပ်ပုံကို စစ်ဆေးပြီး နောက်ဆုံးမှာ ပြဿနာမှတ်တမ်းတွေကို စုစည်းပါ။ ဖြေရှင်းပြီးသား ပြဿနာတွေကို ရလဒ်မှတ်သားရုံနဲ့ လုံလောက်ပြီး ထပ်ဖြေရှင်းဖို့ မလိုပါဘူး။ ပြီးဆုံးရင် မဖြေရှင်းရသေးတဲ့ ကိစ္စတွေ ပါဝင်တဲ့ အစီရင်ခံစာအပြည့်အစုံကို တင်ပေးပါ။','b05',('BASE','T01_CE','T01_ERROR_CE'))]
ARMS=('BASE','NGRAM','HIERARCHICAL','T01_CE','T01_ERROR_CE')
def need(x,msg):
    if not x:raise RuntimeError(msg)
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def dump(name,x,exclusive=True):
    p=OUT/name
    if exclusive:
        with p.open('x') as f:json.dump(x,f,ensure_ascii=False,allow_nan=False);f.write('\n')
    else:
        t=p.with_suffix('.tmp')
        t.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False)+'\n')
        os.replace(t,p)
def legacy(s):
    try:return json.loads(s)
    except json.JSONDecodeError:
        s=re.sub(r'("(?:mt_units|mt_active_units)":)""""',r'\1""',s)
        s=re.sub(r'("locks":)""([^"\\\r\n]*)""(?=,)',r'\1"\2"',s)
        return json.loads(s)
def pin_small():
    for p,h in PINS.items():need(digest(p)==h,'asset drift '+p.name)
def prompts():
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(str(TOK),local_files_only=True,trust_remote_code=False)
    need(tok.eos_token_id==120025,'EOS')
    rows=[]
    for d,s,ref,family,arms in CASES:
        prompt=('将以下文本翻译为 \x60缅甸语\x60，注意**只需要输出翻译后的结果，不要额外解释**：\n\n\x60'+s+'\x60') if d=='zh-my' else ('Translate the following text into \x60Chinese\x60. Note that you should **only output the translated result without any additional explanation**:\n\n\x60'+s+'\x60')
        ids=tok.apply_chat_template([{'role':'user','content':prompt}],add_generation_prompt=True,tokenize=True,return_dict=True)['input_ids']
        if ids and isinstance(ids[0],list):ids=ids[0]
        need(ids and all(type(i)==int and 0<=i<120818 for i in ids),'prompt IDs')
        target=tok.encode(ref,add_special_tokens=False)
        need(target and all(type(i)==int and 0<=i<120818 for i in target),'target ids')
        boundaries=[]
        for j,c in enumerate(ref):
            if c=='။':
                prefix=tok.encode(ref[:j+1],add_special_tokens=False)
                need(prefix==target[:len(prefix)],'unaligned reference boundary')
                boundaries.append(len(prefix))
        need(len(boundaries)>=2 and boundaries[-1]==len(target),'complete boundary')
        rows.append(dict(direction=d,source=s,reference=ref,family=family,ids=ids,target=target,boundaries=boundaries,arms=arms))
    return tok,rows
def preflight():
    pin_small()
    tok,rows=prompts()
    seed=json.loads((PRIOR/'HIERARCHICAL/attempt.json').read_text())['seed']
    need(seed==20261211,'seed')
    print(json.dumps({'status':'CPU_PREFLIGHT_PASS','prompt_lengths':[len(r['ids']) for r in rows],'cases':len(rows),'target_lengths':[len(r['target'])+1 for r in rows],'boundaries':[r['boundaries'] for r in rows],'max_forwards':6,'arms':list(ARMS),'training_steps':0}),flush=True)
def guard():
    v=legacy((LD/'lease.json').read_text())
    need(v.get('holder')==HOLDER and v.get('batch')==BATCH,'lease identity')
    need(datetime.datetime.fromisoformat(v['deadline_utc'].replace('Z','+00:00')).timestamp()>time.time(),'lease deadline')
def worker():
    guard();pin_small()
    sys.path[:0]=[str(BASE),str(MEM),str(ROOT/'r28-flex/llama.cpp/gguf-py')]
    import torch
    from gguf import GGUFReader
    from i61_gguf_model import Model,Store
    from i60_gguf_linear import decode
    from hierarchical_memory import HierarchicalMemory,indexed
    from memory import Memory,addresses,SIZES,OFFSETS,HASH_PERSON
    torch.set_num_threads(2)
    need(torch.cuda.get_device_capability()==(7,0),'V100 required')
    need(torch.cuda.mem_get_info()[0]>=14000<<20,'capacity')
    tok,rows=prompts()
    seed=json.loads((PRIOR/'HIERARCHICAL/attempt.json').read_text())['seed']
    need(seed==20261211,'seed')
    memories={}
    for arm in ARMS[1:]:
        ck=torch.load((T01/arm[4:] if arm.startswith('T01_') else PRIOR/arm)/'12.pt',map_location='cpu',weights_only=True)
        m=(HierarchicalMemory if arm=='HIERARCHICAL' else Memory)(seed=seed)
        m.load_state_dict(ck['model'],strict=True);del ck
        memories[arm]=m.cuda().eval()
    def addresses_for(ids,arm):
        if arm=='NGRAM':return addresses(ids,[0]*len(ids),seed=seed)[0]
        return [[o+int.from_bytes(hashlib.blake2b(struct.pack('<I',t),key=struct.pack('<II',seed,j),digest_size=8,person=HASH_PERSON).digest(),'little')%n for j,(o,n) in enumerate(zip(OFFSETS,SIZES))] for t in ids]
    raw=json.loads((PRIOR/'hierarchical-index.json').read_text())
    slots=[{int(k):{int(t):int(n) for t,n in v.items()} for k,v in z.items()} for z in raw['slots']]
    guard()
    need(digest(MODEL)==MODEL_SHA,'target model hash')
    model=Model(Store(GGUFReader(str(MODEL)).tensors,device='cuda'),adapt=False).eval()
    need(not list(model.parameters()),'frozen target')
    results=[]
    with torch.inference_mode():
        for k,row in enumerate(rows):
            original=LONG/row['family']/'result.json'
            if not original.is_file():continue
            rr=[r for r in json.loads(original.read_text())['rows'] if r['direction']==row['direction']]
            need(len(rr)==3 and all(r['source']==row['source'] and r['reference']==row['reference'] for r in rr),'exact prior panel')
            if not any(r['capped'] for r in rr):continue
            ids=row['ids']+row['target']
            t=torch.tensor(ids,device='cuda',dtype=torch.long)
            for arm in row['arms']:
                guard()
                h=decode(model.emb[t].contiguous(),model.emb_kind).reshape(1,len(ids),2048)
                for l,layer in enumerate(model.blocks):
                    h=layer(h)
                    if l==3 and arm!='BASE':
                        if arm=='HIERARCHICAL':
                            ix,mask=indexed(ids,slots,seed)
                            i=torch.tensor(ix,device='cuda').unsqueeze(0);v=torch.tensor(mask,device='cuda',dtype=torch.bool).unsqueeze(0)
                            h=memories[arm](h.float(),i,v).to(h.dtype)
                        else:
                            i=torch.tensor(addresses_for(ids,arm),device='cuda',dtype=torch.long).unsqueeze(0)
                            h=memories[arm](h.float(),i).to(h.dtype)
                y=model.norm(h);records=[]
                for n in row['boundaries']:
                    j=len(row['ids'])+n-1
                    logits=model.logits(y[:,j:j+1]).reshape(-1)
                    need(bool(torch.isfinite(logits).all()),'finite logits')
                    lp=torch.log_softmax(logits.float(),-1)
                    correct=row['target'][n] if n<len(row['target']) else 120025
                    records.append(dict(reference_prefix_tokens=n,complete=n==len(row['target']),eos_logp=float(lp[120025]),eos_rank=int((lp>lp[120025]).sum())+1,correct_token=correct,correct_logp=float(lp[correct]),eos_minus_correct_logp=float(lp[120025]-lp[correct]),argmax=int(lp.argmax())))
                    guard()
                need(torch.cuda.max_memory_reserved()<=15000<<20,'memory guard')
                rec=dict(case=row['family'],direction=row['direction'],arm=arm,reference_tokens_with_eos=len(row['target'])+1,original_generation_tokens=next(r['generated_tokens'] for r in rr if r['arm']==arm.removeprefix('T01_')),boundaries=records)
                dump(f'{k:02d}-{arm}.result.json',rec);results.append(rec)
    need(results,'no capped case')
    dump('result.json',dict(status='DEVELOPMENT_DIAGNOSTIC_COMPLETE',rows=results,training_steps=0,free_generation_requests=0,actual_forwards=len(results),promotion_eligible=False,reserved_peak_mib=torch.cuda.max_memory_reserved()>>20))
def controller():
    pin_small()
    dump('controller.json',{'status':'WAITING_RESOURCE','batch':BATCH})
    end=time.monotonic()+64800
    while time.monotonic()<end:
        try:
            if any(subprocess.check_output(['systemctl','--user','show',u,'-p','ActiveState','--value'],text=True,timeout=10).strip() in ('active','activating','deactivating','reloading') for u in PREVIOUS):
                time.sleep(30);continue
            s=legacy(subprocess.check_output([str(LEASE),'status'],text=True,timeout=15))
            ready=(s['lease'] is None and s['locks_all_free']==1 and s['gpu_used_mib']==0 and s['gpu_compute_apps']==0 and s['mt_procs']==0 and s['mt_active_units']=='' and s['free_bytes']>=12<<30 and s['load1']<6)
        except (ValueError,KeyError,TypeError,subprocess.SubprocessError):
            ready=False
        if ready:break
        time.sleep(20)
    else:
        dump('terminal.json',{'status':'RESOURCE_DEFERRED_NO_WORKER'});return 0
    eligible=False
    for _,src,ref,n,_ in CASES:
        p=LONG/n
        if not (p/'terminal.json').is_file() or not (p/'result.json').is_file():continue
        if json.loads((p/'terminal.json').read_text()).get('status')!='DEVELOPMENT_DIAGNOSTIC_TERMINAL':continue
        rr=[r for r in json.loads((p/'result.json').read_text())['rows'] if r['direction']=='zh-my']
        need(len(rr)==3 and all(r['source']==src and r['reference']==ref for r in rr),'exact prior panel')
        eligible=eligible or any(r['capped'] for r in rr)
    if not eligible:
        dump('terminal.json',{'status':'NO_ELIGIBLE_CAPPED_CASE_NO_WORKER'});return 0
    if BATCH in (LD/'history.ndjson').read_text():raise RuntimeError('batch already recorded')
    dump('controller.json',{'status':'SUBMITTING_ONCE','batch':BATCH},False)
    rc=subprocess.call([str(LEASE),'run','--holder',HOLDER,'--project','mt-pruning-platform','--batch',BATCH,'--kind','gpu','--unit',BATCH,'--max-minutes','60','--hold-akg-lock','--',str(PY),'-B',str(Path(__file__).resolve()),'worker'])
    events=[]
    for line in (LD/'history.ndjson').read_text().splitlines():
        if BATCH in line:
            try:events.append(legacy(line))
            except ValueError:pass
    releases=[e for e in events if e.get('event')=='release' and e.get('batch')==BATCH and e.get('holder')==HOLDER]
    ok=rc==0 and len(releases)==1 and releases[0].get('tree_terminated') is True and releases[0].get('rc')==0 and (OUT/'result.json').is_file()
    dump('terminal.json',dict(status='DEVELOPMENT_DIAGNOSTIC_TERMINAL' if ok else 'HOLD_NO_REPLAY',rc=rc,release=releases[-1] if releases else None))
    return 0 if ok else 4
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='preflight':preflight()
    elif sys.argv[1]=='worker':worker()
    elif sys.argv[1]=='controller':sys.exit(controller())
    else:raise SystemExit(64)
