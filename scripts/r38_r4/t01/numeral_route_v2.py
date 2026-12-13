"""T01 adaptive MoE numeral boundary route observation; read-only target, no fit or training.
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
BATCH='r38r4-numeral-route-20261214-v1'
HOLDER='mt-r38r4-numeral-route'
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
ARMS=('BASE',)
PREVIOUS=('el03-r38-r4-long-context-v1.service','el03-r38-r4-numeric-contrast-v1.service','el03-r38-r4-loop-semantic-v1.service','el03-r38-r4-native-numeral-v1.service')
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
    boundaries=[]
    for r in rows:
        a,b=r['alts'];n=0
        for x,y in zip(a,b):
            if x!=y:break
            n+=1
        need(n<min(len(a),len(b))-1,'content divergence')
        boundaries.append((n,a[n],b[n]))
    need(all(a==b for a,b in zip(boundaries[::2],boundaries[1::2])),'matched target boundaries')
    print(json.dumps({'boundary_checks':boundaries,'forward_requests':12}),flush=True)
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
    guard()
    need(digest(MODEL)==MODEL_SHA,'target model hash')
    model=Model(Store(GGUFReader(str(MODEL)).tensors,device='cuda'),adapt=False).eval()
    need(not list(model.parameters()),'frozen target')
    results=[]
    with torch.inference_mode():
        for k,row in enumerate(rows):
            guard()
            good,bad=row['alts']
            common=0
            for g,w in zip(good,bad):
                if g!=w:break
                common+=1
            need(common<min(len(good),len(bad))-1,'content divergence required')
            ids=row['ids']+good[:common]
            target_good,target_bad=good[common],bad[common]
            t=torch.tensor(ids,device='cuda',dtype=torch.long)
            captured={}
            handles=[]
            def observer(l):
                def pre(module,args):
                    # Observe the same input used by the original MoE routing, at the
                    # first differing target prediction only; never replace activations.
                    v=args[0].reshape(-1,2048).float()
                    p=torch.nn.functional.linear(v,module.router).sigmoid()
                    scores=p+module.bias
                    idx=scores.topk(8,dim=-1,sorted=False).indices[-1:]
                    vals=scores[-1:].topk(9,dim=-1,sorted=True).values
                    weights=p[-1:].gather(1,idx);weights=weights/(weights.sum(-1,keepdim=True)+1e-20)*2.826
                    need(bool(torch.isfinite(vals).all()),'nonfinite routing')
                    captured[l]={'experts':idx[0,:8].cpu().tolist(),'weights':weights[0].cpu().tolist(),'boundary_margin':float(vals[0,7]-vals[0,8])}
                return pre
            for l in range(1,48):handles.append(model.blocks[l].mlp.register_forward_pre_hook(observer(l)))
            try:
                h=decode(model.emb[t].contiguous(),model.emb_kind).reshape(1,len(ids),2048)
                for l,layer in enumerate(model.blocks):h=layer(h)
                logits=model.logits(model.norm(h)[:,-1:]).reshape(-1)
            finally:
                for handle in handles:handle.remove()
            need(len(captured)==47 and bool(torch.isfinite(logits).all()),'route/logit coverage')
            lp=torch.log_softmax(logits.float(),-1)
            # No observer on the matched repeated forward: verify the hook did not
            # change the actual computed logits before interpreting its evidence.
            guard()
            clean=model(t[None,:]).reshape(-1)
            max_diff=float((clean-logits).abs().max())
            need(max_diff==0.,'observer changed logits')
            need(torch.cuda.max_memory_reserved()<=15000<<20,'memory guard')
            rec=dict(case=k,direction=row['direction'],family=row['family'],common_prefix_tokens=common,prompt_tokens=len(row['ids']),good_token=target_good,bad_token=target_bad,good_token_logp=float(lp[target_good]),bad_token_logp=float(lp[target_bad]),margin=float(lp[target_good]-lp[target_bad]),observer_max_logit_diff=max_diff,routes=captured)
            dump(f'{k:02d}-BASE.result.json',rec);results.append(rec)
    pairs=[]
    for a,b in zip(results[::2],results[1::2]):
        need(a['direction']==b['direction'] and a['good_token']==b['good_token'] and a['bad_token']==b['bad_token'],'matched target boundary')
        layer_stats=[]
        for l in range(1,48):
            x,y=a['routes'][l],b['routes'][l]
            sx,sy=set(x['experts']),set(y['experts'])
            wx=dict(zip(x['experts'],x['weights']));wy=dict(zip(y['experts'],y['weights']))
            layer_stats.append(dict(layer=l,overlap=len(sx&sy),weight_l1=sum(abs(wx.get(i,0)-wy.get(i,0)) for i in sx|sy),word_margin=x['boundary_margin'],digit_margin=y['boundary_margin']))
        pairs.append(dict(word_case=a['case'],digit_case=b['case'],direction=a['direction'],digit_minus_word_logit_margin=b['margin']-a['margin'],layer_stats=layer_stats))
    dump('result.json',dict(status='DEVELOPMENT_DIAGNOSTIC_COMPLETE',rows=results,pairs=pairs,training_steps=0,free_generation_requests=0,actual_forwards=12,promotion_eligible=False,reserved_peak_mib=torch.cuda.max_memory_reserved()>>20))
def controller():
    pin_small()
    dump('controller.json',{'status':'WAITING_RESOURCE','batch':BATCH})
    end=time.monotonic()+43200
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
