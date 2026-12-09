"""Pin actual source records and exact eval request identities; no raw export."""
import collections,csv,hashlib,io,json,sys,subprocess
from pathlib import Path
ROLE='d21df01a7c2e625d0c6d2706ac6c14230819ce6ebf0ac264e19bbab78051ecc0'
PLAN='ae76b29ca2d19a73ce0716790d6ca1f79689720fd51db20bcb0b43f6b3889802'
PINS={'r29-alt-scale-v1/train.tokens.jsonl':'5ac4ccd317f84f38e0f5442485847fc87a1288f202d0b5590a12edd6e1693ba1','r30-distill-v3/data/train.jsonl':'4c4662bfd643c529f812a4d81906bd7fe0ab071b985297ed3ce80c6d7f843d2e','r38-r1-a01-data-v1/conditional-fit-binding.json':'34f06d493aa2cfbfc733974a4d15db1f8f2f33ae0ddc7b8489a5023cfb647a37','r38-r1-a01-data-v1/burmese-chinese.csv':'4947fa6b539b5979a0f6dea47707a3c93468080e25b8af3e0940cd1c83153f82','r38-r1-a01-quota-v1/request-spec.json':'d7ada97740674b58aac9aaa75709915e66df156ebd7af16c32cdf0957921e2e4'}
def sha(b):return hashlib.sha256(b).hexdigest()
def file(p,pin):
    b=p.read_bytes();assert sha(b)==pin,str(p);return b
def canon(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
def metric_call(hyp=None,ref=None):
    # Keep the historical metric environment separate from the CUDA trainer.
    exe=Path.home()/'.cache/mt-pruning/r37-d04-matched-eval-v1/venv/bin/python'
    code="""import json,sys,numpy,sacrebleu
assert numpy.__version__=='2.2.6' and sacrebleu.__version__=='2.6.0'
x=json.load(sys.stdin)
print(json.dumps({'numpy':numpy.__version__,'sacrebleu':sacrebleu.__version__} if x is None else {'chrf2pp':sacrebleu.sentence_chrf(x[0],[x[1]],word_order=2).score}))
"""
    return json.loads(subprocess.check_output([str(exe),'-I','-c',code],input=json.dumps(None if hyp is None else [hyp,ref],ensure_ascii=False),text=True))
def prepare(stage,include_eval=True):
    root=Path.home()/'.cache/mt-pruning'
    c=json.loads(file(stage/'final-research-contract.json',ROLE))
    p=json.loads(file(stage/'bounded-plan.json',PLAN))
    raw={k:file(root/k,v) for k,v in PINS.items() if include_eval or k in list(PINS)[:3]}
    admitted={x['source_id'].removeprefix('ALT:'):x for x in c['rows'] if x['role']=='fit'}
    assert len(admitted)==110 and all(x['train_allowed'] and not x['protected'] for x in admitted.values())
    fit={}
    for k in list(PINS)[:2]:
        for line in raw[k].splitlines():
            r=json.loads(line)
            if r['id'] not in admitted:continue
            e=admitted[r['id']];g=e['group'];ids=r['input_ids'];start=r['response_start']
            assert g not in fit and sha(canon(ids))==e['token_record_sha256'] and g=='ALT_ARTICLE:'+r['article']
            assert r['direction']==e['direction'] and len(ids)==e['tokens'] and len(ids)-start==e['response_tokens'] and ids[-1]==120025 and 0<start<len(ids)<=2048
            fit[g]=dict(ids=ids,start=start,direction=e['direction'],token_record_sha256=e['token_record_sha256'])
    assert len(fit)==110
    for ep in (1,2):
        seen=[]
        for s in [v for v in p['fit_schedule'] if v['epoch']==ep]:
            assert collections.Counter(r['direction'] for r in s['groups'])=={'my-zh':5,'zh-my':5}
            assert sum(len(fit[x['group']]['ids']) for x in s['groups'])==s['tokens']<=4096
            for x in s['groups']:
                v=fit[x['group']];assert v['token_record_sha256']==x['token_record_sha256'] and v['direction']==x['direction']
                seen.append(x['group'])
        assert len(seen)==len(set(seen))==110 and set(seen)==set(fit)
    if not include_eval:return p,c,fit,None,None,None,None
    import numpy,tokenizers,transformers
    versions={x.__name__:x.__version__ for x in (numpy,tokenizers,transformers)}
    assert versions==c['baseline']['runtime']['evaluation']['required_tokenizer_versions'],versions
    metric_versions=metric_call();assert metric_versions=={'numpy':'2.2.6','sacrebleu':'2.6.0'}
    pin=c['baseline']['models']['tokenizer'];td=Path(pin['host_path'])
    file(td/'tokenizer.json',pin['tokenizer_json_sha256']);file(td/'tokenizer_config.json',pin['tokenizer_config_sha256'])
    cp=Path.home()/'mt-pruning-platform/mtpruning/corpus.py';file(cp,pin['corpus_py_sha256'])
    sys.path.insert(0,str(cp.parents[1]));from mtpruning.corpus import build_prompt
    tok=transformers.AutoTokenizer.from_pretrained(str(td),local_files_only=True,trust_remote_code=False)
    spec=json.loads(raw['r38-r1-a01-quota-v1/request-spec.json']);assert spec['n_predict']==640 and spec['temperature']==0 and spec['top_k']==1 and spec['repeat_penalty']==1
    roles={x['group']:x for x in c['rows'] if x['role'] in ('calibration','selection')}
    assert len(roles)==32 and all(x['source_corpus']=='OmniL2L' and not x['train_allowed'] and not x['protected'] for x in roles.values())
    wanted={int(x['id']):x for x in roles.values()};assert len(wanted)==32
    ev={};col={'my':'burmese','zh':'chinese'}
    for i,r in enumerate(csv.DictReader(io.StringIO(raw['r38-r1-a01-data-v1/burmese-chinese.csv'].decode('utf-8-sig'))),1):
        if i not in wanted:continue
        e=wanted[i];a,b=e['direction'].split('-');source=r[col[a]].strip();ref=r[col[b]].strip()
        assert sha(source.encode())==e['source_sha256'] and sha(ref.encode())==e['reference_sha256']
        prompt,_=build_prompt(a,b,source)
        ids=tok.apply_chat_template([{'role':'user','content':prompt}],add_generation_prompt=True,return_dict=True,return_tensors='pt')['input_ids'][0].tolist()
        assert sha(prompt.encode())==e['prompt_text_sha256'] and sha(canon(ids))==e['prompt_token_sha256'] and sha(canon(dict(spec,prompt=ids)))==e['request_sha256']
        assert len(ids)+spec['n_predict']<=2048
        ev[e['group']]=dict(ids=ids,reference=ref,direction=e['direction'],role=e['role'],request_sha256=e['request_sha256'])
    assert set(ev)==set(roles) and not set(ev)&set(fit)
    for role,items in p['eval_roles'].items():
        assert {x['group'] for x in items}=={g for g,x in ev.items() if x['role']==role}
        assert all(ev[x['group']]['request_sha256']==x['request_sha256'] for x in items)
    report=dict(status='ACTUAL_INPUT_BINDINGS_PASS',fit_groups=110,calibration_groups=16,selection_groups=16,fit_token_records=110,eval_request_bindings=32,updates_per_trainable_arm=22,planned_total_updates=110,max_update_tokens=max(x['tokens'] for x in p['fit_schedule']),tokens_per_trainable_arm=sum(x['tokens'] for x in p['fit_schedule']),versions=versions,metric_versions=metric_versions,source_pins=PINS,role_sha256=ROLE,plan_sha256=PLAN,raw_data_export=False,model_execution='NOT_RUN',gpu_minutes=0)
    return p,c,fit,ev,tok,spec,report
if __name__=='__main__':print(json.dumps(prepare(Path(sys.argv[1]))[-1],sort_keys=True,indent=2))
