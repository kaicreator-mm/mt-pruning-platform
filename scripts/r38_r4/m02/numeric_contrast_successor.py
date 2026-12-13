"""M02 numeral representation diagnostic on independently authored evaluation only.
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
BATCH='r38r4-numeric-contrast-20261214-v2'
HOLDER='mt-r38r4-numeric-contrast'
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
# Same numeric facts in two source representations; references differ by a single inserted digit.
# These are separate development probes, never training labels.
CASES=[
('zh-my','请准备三十六个零件。','အစိတ်အပိုင်း ၃၆ ခု ပြင်ဆင်ပေးပါ။','အစိတ်အပိုင်း ၃၃၆ ခု ပြင်ဆင်ပေးပါ။','zh_words_36'),
('zh-my','请准备36个零件。','အစိတ်အပိုင်း ၃၆ ခု ပြင်ဆင်ပေးပါ။','အစိတ်အပိုင်း ၃၃၆ ခု ပြင်ဆင်ပေးပါ။','zh_digits_36'),
('zh-my','请运送五十七箱。','သေတ္တာ ၅၇ လုံး ပို့ပေးပါ။','သေတ္တာ ၅၁၇ လုံး ပို့ပေးပါ။','zh_words_57'),
('zh-my','请运送57箱。','သေတ္တာ ၅၇ လုံး ပို့ပေးပါ။','သေတ္တာ ၅၁၇ လုံး ပို့ပေးပါ။','zh_digits_57'),
('my-zh','ရေ သုံးဆယ့်ခြောက်ဘူး ပို့ပေးပါ။','请送36瓶水。','请送336瓶水。','my_words_36'),
('my-zh','ရေ ၃၆ ဘူး ပို့ပေးပါ။','请送36瓶水。','请送336瓶水。','my_digits_36')]
ARMS=('BASE','NGRAM','HIERARCHICAL')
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
    for d,s,ref,wrong,family in CASES:
        prompt=('将以下文本翻译为 \x60缅甸语\x60，注意**只需要输出翻译后的结果，不要额外解释**：\n\n\x60'+s+'\x60') if d=='zh-my' else ('Translate the following text into \x60Chinese\x60. Note that you should **only output the translated result without any additional explanation**:\n\n\x60'+s+'\x60')
        ids=tok.apply_chat_template([{'role':'user','content':prompt}],add_generation_prompt=True,tokenize=True,return_dict=True)['input_ids']
        if ids and isinstance(ids[0],list):ids=ids[0]
        need(ids and all(type(i)==int and 0<=i<120818 for i in ids),'prompt IDs')
        alts=[tok.encode(z,add_special_tokens=False)+[120025] for z in (ref,wrong)]
        need(all(len(z)>1 and all(type(i)==int and 0<=i<120818 for i in z) for z in alts),'target ids')
        rows.append(dict(direction=d,source=s,reference=ref,wrong=wrong,family=family,ids=ids,alts=alts))
    return tok,rows
def preflight():
    pin_small()
    tok,rows=prompts()
    seed=json.loads((PRIOR/'HIERARCHICAL/attempt.json').read_text())['seed']
    need(seed==20261211,'seed')
    print(json.dumps({'status':'CPU_PREFLIGHT_PASS','prompt_lengths':[len(r['ids']) for r in rows],'cases':len(rows),'target_lengths':[[len(z) for z in r['alts']] for r in rows],'arms':list(ARMS),'training_steps':0}),flush=True)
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
            for arm in ARMS:
                guard()
                vals=[]
                for label,targets in zip(('correct','wrong'),row['alts']):
                    ids=row['ids']+targets
                    t=torch.tensor(ids,device='cuda',dtype=torch.long)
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
                    y=model.norm(h)[:,len(row['ids'])-1:-1]
                    need(y.shape[1]==len(targets),'alignment')
                    lps=[];ranks=[];eos_lps=[];correct=0
                    for j in range(0,len(targets),4):
                        logits=model.logits(y[:,j:j+4]).reshape(-1,120832)
                        need(bool(torch.isfinite(logits).all()),'finite logits')
                        logp=torch.log_softmax(logits.float(),-1)
                        tt=torch.tensor(targets[j:j+4],device='cuda',dtype=torch.long)
                        chosen=logp.gather(1,tt[:,None])
                        lps.extend(chosen.squeeze(1).cpu().tolist())
                        ranks.extend(((logp>chosen).sum(-1)+1).cpu().tolist())
                        eos_lps.extend(logp[:,120025].cpu().tolist())
                        correct+=int((logits.argmax(-1)==tt).sum())
                        need(torch.cuda.max_memory_reserved()<=15000<<20,'memory guard')
                        guard()
                    vals.append(dict(label=label,tokens=len(targets),sum_logp=sum(lps),mean_logp=sum(lps)/len(lps),content_mean_logp=sum(lps[:-1])/(len(lps)-1),eos_logp=lps[-1],eos_rank=ranks[-1],premature_eos_max_logp=max(eos_lps[:-1]),top1_correct=correct))
                c,w=vals
                rec=dict(case=k,direction=row['direction'],family=row['family'],arm=arm,alternatives=vals,mean_margin=c['mean_logp']-w['mean_logp'],sum_margin=c['sum_logp']-w['sum_logp'],content_margin=c['content_mean_logp']-w['content_mean_logp'])
                dump(f'{k:02d}-{arm}.result.json',rec);results.append(rec)
    dump('result.json',dict(status='DEVELOPMENT_DIAGNOSTIC_COMPLETE',rows=results,training_steps=0,free_generation_requests=0,promotion_eligible=False,reserved_peak_mib=torch.cuda.max_memory_reserved()>>20))
def prior_no_worker():
    old=ROOT/'r38r4-numeric-contrast-20261214-v1'
    need(json.loads((old/'terminal.json').read_text())=={'status':'RESOURCE_DEFERRED_NO_WORKER'},'original attempt not deferred')
    need(not list(old.glob('*.result.json')) and not (old/'result.json').exists(),'original result exists')
    need('r38r4-numeric-contrast-20261214-v1' not in (LD/'history.ndjson').read_text(),'original lease exists')
    state=subprocess.check_output(['systemctl','--user','show','el03-r38-r4-numeric-contrast-v1.service','-p','ActiveState','--value'],text=True,timeout=10).strip()
    need(state in ('inactive','failed'),'original controller still active')
def older_active():
    return any(subprocess.check_output(['systemctl','--user','show',u,'-p','ActiveState','--value'],text=True,timeout=10).strip() not in ('inactive','failed') for u in ["el03-r38-r4-long-context-v1.service","el03-r38-r4-loop-semantic-v1.service","el03-r38-r4-native-numeral-v1.service","el03-r38-r4-numeral-route-v1.service","el03-r38-r4-engram-position-v1.service","el03-r38-r4-native-longtext-v1.service","el03-r38-r4-long-eos-v1.service","el03-r38-r4-native-segment-v1.service"])
def controller():
    prior_no_worker();pin_small()
    dump('controller.json',{'status':'WAITING_RESOURCE','batch':BATCH})
    end=time.monotonic()+86400
    while time.monotonic()<end:
        try:
            if older_active():
                time.sleep(30);continue
            s=legacy(subprocess.check_output([str(LEASE),'status'],text=True,timeout=15))
            ready=(s['lease'] is None and s['locks_all_free']==1 and s['gpu_used_mib']==0 and s['gpu_compute_apps']==0 and s['mt_procs']==0 and s['mt_active_units']=='' and s['free_bytes']>=12<<30 and s['load1']<6)
        except (ValueError,KeyError,TypeError,subprocess.SubprocessError):
            ready=False
        if ready:break
        time.sleep(20)
    else:
        dump('terminal.json',{'status':'RESOURCE_DEFERRED_NO_WORKER'});return 0
    prior_no_worker()
    need(not older_active(),'older controller became active')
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
