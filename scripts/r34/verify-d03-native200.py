"""R34 D03 read-only native200 replay; verify prior Fusion now, optional Gate once terminal.
No model execution, no changes to frozen plan or data. Use existing pinned native conda env.
"""
import collections as C,hashlib as H,importlib.util,json,math,pathlib as P,sys
R=P.Path.home()/'.cache/mt-pruning'
BASE=R/'r32-anchor-fusion-native200-v1'
GATE=R/'r34-c04-gate-native200-v1'
PANEL=R/'r31-k64-small-v1/flores-zhmy200.json'
PLAN=R/'r34-c04-precision-v1/d03-gate-native200-plan.json'
def need(v,m):
    if not v:raise ValueError(m)
def sha(b):return H.sha256(b).hexdigest()
def read(p,h=None):
    b=p.read_bytes()
    if h:need(sha(b)==h,'pin '+str(p))
    return json.loads(b)
def main(paired):
    p=read(PANEL,'2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63')
    plan=read(PLAN,'526c581b1f00b27c87e8ef7034a81715113abaf2c8ef45963853d44a80b2dbc4')
    rows=p['rows'];dirs=('zh-my','my-zh')
    need(C.Counter(x['direction'] for x in rows)=={d:100 for d in dirs} and len({x['id'] for x in rows})==200,'matrix')
    order=rows+[next(x for x in rows if x['direction']==d) for d in dirs]
    driver=R/'r29-depth-study-v1/depth-wave.py'
    need(sha(driver.read_bytes())=='cef83b1265302fe2119b0ac07bf2e6e314ba2a0cf4663bf4609aad63160aaa71','driver')
    spec=importlib.util.spec_from_file_location('driver',driver);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    proto=m.module('completion');sc=m.module('score');e=sc.evaluator()
    original=read(BASE/'result.json','4d811e9d39d701db5ecb786b6ac545a398ae12459262f255a110eba10086ef74')
    def verify(root,name,expected_model,expected_bytes,expected_result=None):
        result=read(root/'result.json',expected_result);rp=root/name
        a=read(root/'admission.json');run=read(rp/'run-plan.json');props=read(rp/'props.json')
        complete=read(root/'complete.json');terminal=read(rp/'complete.json')
        need(complete['status']=='COMPLETE_GENERIC_PANEL_RESEARCH' and complete['requests']==202 and complete['result_sha256']==sha((root/'result.json').read_bytes()),'terminal')
        need(a['panel_sha256']==plan['panel_sha256'] and a['rows']==200 and a['requests']==202 and a['runtime_hashes']==plan['runtime_hashes'],'admission')
        need(len(a['models'])==1 and a['models'][0]['sha256']==expected_model and a['models'][0]['bytes']==expected_bytes,'model')
        need(run['model_full_hash_rechecked'] and run['actual_model_sha256']==run['expected_model_sha256']==expected_model and run['runtime_file_hashes']==plan['runtime_hashes'] and run['requests']==202 and props['model_path']==run['model'],'run')
        cmd=run['server_command']
        for k,v in {'--n-gpu-layers':'99','--n-cpu-moe':'0','--ctx-size':'2048','--batch-size':'512','--threads':'16','--parallel':'1','--cache-type-k':'f16','--cache-type-v':'f16','--temp':'0','--top-k':'1','--top-p':'1','--seed':'0','--n-predict':'640'}.items():
            need(cmd.count(k)==1 and cmd[cmd.index(k)+1]==v,'profile '+k)
        need(cmd[0]==plan['models'][0]['binary'] and '--no-warmup' in cmd,'binary')
        raw=(rp/'runs.jsonl').read_bytes();jsha=sha(raw);met=result['metrics'][name]
        need(raw.endswith(b'\n') and jsha==terminal['journal_sha256']==met['journal_sha256'] and terminal['requests']==202 and terminal['unique_ids']==200,'journal')
        need(met['model_sha256']==expected_model and met['model_bytes']==expected_bytes,'metric model')
        journal=list(map(json.loads,raw.splitlines()));need(len(journal)==202,'count')
        seen={};tasks=[];requests=[];repeat=0
        for i,(x,j) in enumerate(zip(order,journal)):
            z=sc.verify_row(proto,rp,j,x,i,expected_model,(run['model'],props.get('model_alias')))
            need(j['repeat']==(x['id'] in seen),'repeat marker')
            if j['repeat']:
                need((z['text'],z['raw_tokens'])==(seen[x['id']]['text'],seen[x['id']]['raw_tokens']),'repeat')
                repeat+=1
            else:seen[x['id']]=j
            tasks.append(z['task'])
            requests.append(j['request_sha256'])
        need(len(seen)==200 and repeat==2 and all(x<y for x,y in zip(tasks,tasks[1:])),'coverage/task sequence')
        scores={};stats={}
        for d in dirs:
            q=[x for x in rows if x['direction']==d]
            metric=e['chrf_pp']();stat=e['segment_stats'](metric,[seen[x['id']]['text'] for x in q],[x['reference'] for x in q])
            val=e['score_from_stats'](metric,stat)
            need(abs(val-result['directions'][d][name]['chrf_pp'])<1e-10,'score mismatch '+d)
            flags=C.Counter(f for x in q for f in e['failure_flags'](x['source'],x['reference'],seen[x['id']]['text'],d.split('-')[1],seen[x['id']]['finish'],seen[x['id']]['tokens']))
            need(dict(flags)==result['directions'][d][name]['flags'],'flags mismatch')
            scores[d]={'chrFpp':val,'flags':dict(flags),'length_finish':sum(seen[x['id']]['finish']=='length' for x in q)}
            stats[d]=(metric,stat)
        return {'requests':202,'unique':200,'raw_capture_files_verified':606,'repeat_exact':2,'journal_sha256':jsha,'request_sequence_sha256':sha(json.dumps(requests,separators=(',',':')).encode()),'result_sha256':sha((root/'result.json').read_bytes()),'scores':scores,'metrics':met},seen,requests,stats
    b,bs,bq,bt=verify(BASE,'fusion','a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170',11294002976,'4d811e9d39d701db5ecb786b6ac545a398ae12459262f255a110eba10086ef74')
    out={'status':'ACTUAL_BASELINE_RAW_REPLAY_PASS','baseline':b,'panel_sha256':plan['panel_sha256'],'plan_sha256':sha(PLAN.read_bytes()),'limits':'Read-only historical replay; no inference. Bootstrap describes exposed panel, not independent qualification.'}
    if paired:
        g,gs,gq,gt=verify(GATE,'gate',plan['models'][0]['sha256'],plan['models'][0]['bytes'])
        need(bq==gq,'exact raw request SHA parity')
        comparison={}
        for d,threshold in zip(dirs,(39.069,21.135)):
            metric,st=bt[d];z=e['paired_bootstrap'](metric,st,gt[d][1])
            comparison[d]={'baseline':b['scores'][d],'candidate':g['scores'][d],'paired_bootstrap':z,'absolute_gate':threshold,'absolute_pass':g['scores'][d]['chrFpp']>=threshold,'changed_outputs':sum(bs[x['id']]['text']!=gs[x['id']]['text'] for x in rows if x['direction']==d)}
        out.update(status='ACTUAL_PAIRED_RAW_REPLAY_COMPLETE_SEMANTIC_GATE_SEPARATE',gate=g,request_sha_parity=202,comparison=comparison,resource_ratios={'decode':g['metrics']['decode_tok_s']/b['metrics']['decode_tok_s'],'prefill':g['metrics']['prefill_ms_per_token']/b['metrics']['prefill_ms_per_token'],'peak_mib_delta':g['metrics']['vram_peak_mib']-b['metrics']['vram_peak_mib']})
    print(json.dumps(out,sort_keys=True,allow_nan=False))
if __name__=='__main__':
    need(sys.argv[1:] in (['--baseline-only'],['--paired']),'mode')
    main(sys.argv[1]=='--paired')
