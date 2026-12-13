"""M02 actual target-model error-family diagnostic on two hand-authored examples.
No fit loader, protected panel, optimizer, or candidate promotion."""
import datetime,hashlib,json,os,re,struct,subprocess,sys,time
from pathlib import Path
ROOT=Path('/home/cc/.cache/mt-pruning')
BASE=ROOT/'r32-capability-recovery-v2'
MEM=ROOT/'r38-r4-w1-memory-v1'
PRIOR=ROOT/'r38-r4-m02-memory-v1-01/worker'
TOK=ROOT/'hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06'
MODEL=BASE/'anchor-fusion-v1/k64-q4mp.gguf'
PY=ROOT/'r29-k64-qlora-feas-v1/venv/bin/python'
LEASE=Path('/home/cc/audio-kg-full-two-r10/operator/research-r9/lease/v100_lease.sh')
LD=Path('/home/cc/.cache/v100-shared-lease')
BATCH='m02-r38r4-error-family-20261213-v1'
HOLDER='mt-r38r4-m02-error-family'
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
TOK/'tokenizer.json':'ad96ef9f641b79bb63807bea87cecf1dd0534325b463dad44cccbb3d0c571db7'}
MODEL_SHA='a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170'
CASES=[('zh-my','不要打开三号门。','နံပါတ် ၃ တံခါးကို မဖွင့်ပါနဲ့။',96),('my-zh','စာအုပ် သုံးအုပ် မဟုတ်ဘဲ နှစ်အုပ် ယူလာပါ။','请带两本书来，而不是三本。',48)]
ARMS=('BASE','UNIGRAM','NGRAM','HIERARCHICAL')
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
    for d,s,ref,cap in CASES:
        prompt=('将以下文本翻译为 \x60缅甸语\x60，注意**只需要输出翻译后的结果，不要额外解释**：\n\n\x60'+s+'\x60') if d=='zh-my' else ('Translate the following text into \x60Chinese\x60. Note that you should **only output the translated result without any additional explanation**:\n\n\x60'+s+'\x60')
        ids=tok.apply_chat_template([{'role':'user','content':prompt}],add_generation_prompt=True,tokenize=True,return_dict=True)['input_ids']
        if ids and isinstance(ids[0],list):ids=ids[0]
        need(ids and all(type(i)==int and 0<=i<120818 for i in ids),'prompt IDs')
        rows.append(dict(direction=d,source=s,reference=ref,cap=cap,ids=ids))
    return tok,rows
def preflight():
    pin_small()
    tok,rows=prompts()
    seed=json.loads((PRIOR/'HIERARCHICAL/attempt.json').read_text())['seed']
    need(seed==20261211,'seed')
    print(json.dumps({'status':'CPU_PREFLIGHT_PASS','prompt_lengths':[len(r['ids']) for r in rows],'cases':2,'arms':list(ARMS),'training_steps':0}),flush=True)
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
        ck=torch.load(PRIOR/arm/'12.pt',map_location='cpu',weights_only=True)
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
        for row in rows:
            for arm in ARMS:
                guard();ids=list(row['ids']);new=[];t0=time.monotonic()
                dump(row['direction']+'-'+arm+'.attempt.json',{'cap':row['cap'],'prompt_tokens':len(ids),'arm':arm})
                for _ in range(row['cap']):
                    guard()
                    t=torch.tensor(ids,device='cuda',dtype=torch.long)
                    h=decode(model.emb[t].contiguous(),model.emb_kind).reshape(1,len(ids),2048)
                    for k,layer in enumerate(model.blocks):
                        h=layer(h)
                        if k==3 and arm!='BASE':
                            if arm=='HIERARCHICAL':
                                ix,mask=indexed(ids,slots,seed)
                                i=torch.tensor(ix,device='cuda').unsqueeze(0);v=torch.tensor(mask,device='cuda',dtype=torch.bool).unsqueeze(0)
                                h=memories[arm](h.float(),i,v).to(h.dtype)
                            else:
                                i=torch.tensor(addresses_for(ids,arm),device='cuda',dtype=torch.long).unsqueeze(0)
                                h=memories[arm](h.float(),i).to(h.dtype)
                    logits=model.logits(model.norm(h)[:,-1:])
                    need(bool(torch.isfinite(logits).all()),'nonfinite logits')
                    n=int(logits.argmax(-1).item())
                    need(n<120818 and tok.convert_ids_to_tokens(n) is not None,'unknown output ID')
                    ids.append(n);new.append(n)
                    need(torch.cuda.max_memory_reserved()<=15000<<20,'memory guard')
                    if n==120025:break
                ix,mask=indexed(ids,slots,seed)
                def cov(mm):
                    return dict(tokens=len(mm),any_head=sum(any(x) for x in mm),high_order=sum(any(x[2:]) for x in mm))
                rec=dict(direction=row['direction'],arm=arm,source=row['source'],reference=row['reference'],hypothesis=tok.decode(new,skip_special_tokens=True),eos=new[-1]==120025,capped=new[-1]!=120025,generated_tokens=len(new),seconds=time.monotonic()-t0,hierarchical_index_prompt_coverage=cov(mask[:len(row['ids'])]),hierarchical_index_generated_coverage=cov(mask[len(row['ids']):]))
                dump(row['direction']+'-'+arm+'.result.json',rec);results.append(rec)
    dump('result.json',dict(status='DEVELOPMENT_DIAGNOSTIC_COMPLETE',rows=results,training_steps=0,promotion_eligible=False,reserved_peak_mib=torch.cuda.max_memory_reserved()>>20))
def controller():
    pin_small()
    dump('controller.json',{'status':'WAITING_RESOURCE','batch':BATCH})
    end=time.monotonic()+1800
    while time.monotonic()<end:
        try:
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
