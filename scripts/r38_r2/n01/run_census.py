"""Actual fit110/cal16, equal-table-budget, prefix-only research census."""
import csv,hashlib,io,json,sys,collections,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from causal_lexical_index import FAMILIES,LAYOUT,feature_keys,signature,verdict
from engram_index import decimal_alias,partitioned_summary
PIN='d21df01a7c2e625d0c6d2706ac6c14230819ce6ebf0ac264e19bbab78051ecc0'
def sha(b):return hashlib.sha256(b).hexdigest()
def file(p,pin):b=p.read_bytes();assert sha(b)==pin,str(p);return b
def canon(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
def main(stage):
    t=time.monotonic();root=Path.home()/'.cache/mt-pruning'
    c=json.loads(file(stage/'final-research-contract.json',PIN))
    assert sha((stage/'bounded-plan.json').read_bytes())==sys.argv[2]
    plan=json.loads((stage/'bounded-plan.json').read_text())
    assert plan['families']==list(FAMILIES) and plan['table_bytes']==5242880 and plan['calibration_groups']==16
    assert sha((root/'r38-r1-a01-data-v1/conditional-fit-binding.json').read_bytes())=='34f06d493aa2cfbfc733974a4d15db1f8f2f33ae0ddc7b8489a5023cfb647a37'
    admitted={r['source_id'].removeprefix('ALT:'):r for r in c['rows'] if r['role']=='fit'}
    cal=[r for r in c['rows'] if r['role']=='calibration'];assert len(admitted)==110 and len(cal)==16 and all(r['source_corpus']=='OmniL2L' and not r['train_allowed'] for r in cal)
    import numpy,tokenizers,transformers
    versions={x.__name__:x.__version__ for x in (numpy,tokenizers,transformers)}
    assert versions==c['baseline']['runtime']['evaluation']['required_tokenizer_versions']
    pin=c['baseline']['models']['tokenizer'];td=Path(pin['host_path'])
    file(td/'tokenizer.json',pin['tokenizer_json_sha256']);file(td/'tokenizer_config.json',pin['tokenizer_config_sha256'])
    cp=Path.home()/'mt-pruning-platform/mtpruning/corpus.py';file(cp,pin['corpus_py_sha256'])
    sys.path.insert(0,str(cp.parents[1]));from mtpruning.corpus import build_prompt
    tok=transformers.AutoTokenizer.from_pretrained(str(td),local_files_only=True,trust_remote_code=False)
    decode=lambda ids:tok.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
    fit=[]
    for name,digest in [('r29-alt-scale-v1/train.tokens.jsonl','5ac4ccd317f84f38e0f5442485847fc87a1288f202d0b5590a12edd6e1693ba1'),('r30-distill-v3/data/train.jsonl','4c4662bfd643c529f812a4d81906bd7fe0ab071b985297ed3ce80c6d7f843d2e')]:
        for line in file(root/name,digest).splitlines():
            r=json.loads(line);k=r['id']
            if k not in admitted:continue
            e=admitted[k];ids=r['input_ids']
            assert sha(canon(ids))==e['token_record_sha256'] and r['direction']==e['direction'] and 'ALT_ARTICLE:'+r['article']==e['group']
            assert len(ids)==e['tokens'] and len(ids)-r['response_start']==e['response_tokens']
            fit.append((e['group'],e['direction'],ids,r['response_start']))
    assert len(fit)==len({x[0] for x in fit})==110
    aliases={}
    for i in {i for _,_,ids,_ in fit for i in ids}:
        a=decimal_alias(decode([i]))
        if a is not None:aliases[i]=a
    raw=file(root/'r38-r1-a01-data-v1/burmese-chinese.csv','4947fa6b539b5979a0f6dea47707a3c93468080e25b8af3e0940cd1c83153f82')
    spec=json.loads(file(root/'r38-r1-a01-quota-v1/request-spec.json','d7ada97740674b58aac9aaa75709915e66df156ebd7af16c32cdf0957921e2e4'))
    wanted={int(x['id']):x for x in cal};evalrows=[];col={'my':'burmese','zh':'chinese'}
    for i,r in enumerate(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))),1):
        if i not in wanted:continue
        e=wanted[i];a,b=e['direction'].split('-');source=r[col[a]].strip();ref=r[col[b]].strip()
        assert sha(source.encode())==e['source_sha256'] and sha(ref.encode())==e['reference_sha256']
        prompt,_=build_prompt(a,b,source)
        ids=tok.apply_chat_template([{'role':'user','content':prompt}],add_generation_prompt=True,return_dict=True,return_tensors='pt')['input_ids'][0].tolist()
        assert sha(prompt.encode())==e['prompt_text_sha256'] and sha(canon(ids))==e['prompt_token_sha256'] and sha(canon(dict(spec,prompt=ids)))==e['request_sha256']
        target=tok.encode(ref,add_special_tokens=False)+[120025]
        evalrows.append((e['group'],e['direction'],ids+target,len(ids)))
    assert len(evalrows)==len({x[0] for x in evalrows})==16
    # Collect FIT only. Store keys and next-token sets in memory, never emit raw keys.
    support={f:{n:collections.defaultdict(set) for n in (2,3)} for f in FAMILIES}
    conditional=collections.defaultdict(lambda:collections.defaultdict(set))
    fit_positions=[];causal=0
    for g,d,ids,start in fit:
        for pos in range(1,len(ids)):
            z=feature_keys(ids,pos,decode,aliases);ph='response' if pos>=start else 'prompt'
            assert z==feature_keys(ids[:pos],pos,decode,aliases);causal+=1
            for f,ks in z.items():
                for n,k in ks.items():
                    support[f][n][k].add(g);conditional[f,n,k,d,ph][g].add(ids[pos])
            fit_positions.append((g,d,ph,z))
    sig={f:{n:collections.defaultdict(set) for n in (2,3)} for f in FAMILIES}
    for f,orders in support.items():
        for n,ks in orders.items():
            for k in ks:sig[f][n][signature(k,n)].add(k)
    collisions={f:partitioned_summary(support[f],LAYOUT) for f in FAMILIES}
    stats=collections.defaultdict(collections.Counter)
    def observe(split,g,d,ph,z):
        for f in FAMILIES:
            for n in (2,3):
                ctr=stats[split,f,n,d,ph];ctr['positions']+=1
                k=z[f].get(n)
                if k is None:ctr['no_complete_key']+=1;continue
                groups=conditional.get((f,n,k,d,ph),{})
                own=g if split=='fit_leave_group_out' else None
                other=set(groups)-{own}
                if other:ctr['any_cross_group_support']+=1
                if len(other)>=2:ctr['at_least_2_cross_group_support']+=1
                s=verdict(groups,own,len(sig[f][n].get(signature(k,n),set()))>1)
                ctr[s]+=1
                if s=='supported_unambiguous_proxy':ctr['rare_2to4' if len(other)<5 else 'common_5plus']+=1
    for g,d,ph,z in fit_positions:observe('fit_leave_group_out',g,d,ph,z)
    for g,d,ids,start in evalrows:
        for pos in range(1,len(ids)):
            z=feature_keys(ids,pos,decode,aliases)
            assert z==feature_keys(ids[:pos],pos,decode,aliases);causal+=1
            observe('calibration_read_only',g,d,'response' if pos>=start else 'prompt',z)
    out=[dict(split=s,family=f,order=n,direction=d,phase=ph,**dict(v)) for (s,f,n,d,ph),v in sorted(stats.items())]
    return dict(status='ACTUAL_THREE_FAMILY_CAUSAL_INDEX_SCREEN_NOT_QUALITY_QUALIFICATION',fit_groups=110,calibration_groups=16,fit_group_directions=dict(collections.Counter(x[1] for x in fit)),calibration_group_directions=dict(collections.Counter(x[1] for x in evalrows)),causal_checks=causal,table_bytes_per_family=5242880,table_rows=81920,versions=versions,role_contract_sha256=PIN,plan_sha256=sys.argv[2],collisions=collisions,stats=out,source_roles_consumed={'fit':110,'calibration':16},model_execution='NOT_RUN',optimizer_steps=0,new_generation_requests=0,gpu_minutes=0,raw_text_or_keys_emitted=False,limits='Prompt includes template tokens; response uses reference prefixes only, not generation. Group support conditioned on direction and phase; at least two other fit groups and unique continuation token proxy reject ambiguity, not semantic correctness. Lexical syllable-like segmentation is heuristic. Evaluation only queries fixed fit index, never adds rows or learns thresholds; no fresh/selection/retention accessed. Equal allocated table bytes not actual model/runtime cost.',wall_seconds=round(time.monotonic()-t,3))
if __name__=='__main__':print(json.dumps(main(Path(sys.argv[1])),ensure_ascii=False,sort_keys=True,indent=2))
