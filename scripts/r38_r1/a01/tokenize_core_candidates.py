"""Reconstruct core candidate request identities without executing any model."""
import csv,hashlib,io,json,pathlib,sys,time
def sha(b):return hashlib.sha256(b).hexdigest()
def ts(s):return sha(s.encode())
def canonical(v):return json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
def main(stage):
    t=time.monotonic()
    root=pathlib.Path.home()/'.cache/mt-pruning'
    c=json.loads((stage/'common-research-contract.json').read_text())
    pool=json.loads((stage/'public-candidate-pool.json').read_text())
    raw=(stage/'burmese-chinese.csv').read_bytes()
    assert sha(raw)==pool['source']['csv_sha256']
    rows=list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
    raw_spec=(stage/'request-spec.json').read_bytes()
    assert sha(raw_spec)==c['artifacts']['request_spec']['sha256']
    spec=json.loads(raw_spec);assert 'prompt' not in spec
    import transformers,tokenizers,numpy
    versions={m.__name__:m.__version__ for m in (transformers,tokenizers,numpy)}
    assert versions==c['runtime']['evaluation']['required_tokenizer_versions'],versions
    cp=pathlib.Path.home()/'mt-pruning-platform/mtpruning/corpus.py'
    assert sha(cp.read_bytes())==c['models']['tokenizer']['corpus_py_sha256']
    sys.path.insert(0,str(cp.parents[1]))
    from mtpruning.corpus import build_prompt
    td=pathlib.Path(c['models']['tokenizer']['host_path'])
    assert sha((td/'tokenizer.json').read_bytes())==c['models']['tokenizer']['tokenizer_json_sha256']
    assert sha((td/'tokenizer_config.json').read_bytes())==c['models']['tokenizer']['tokenizer_config_sha256']
    tokenizer=transformers.AutoTokenizer.from_pretrained(str(td),local_files_only=True,trust_remote_code=False)
    columns={'my':'burmese','zh':'chinese'}
    out=[]; holds=[]
    for r in pool['candidates']:
        if r['phase']!='core':continue
        src,tgt=r['direction'].split('-');p=rows[r['row']-1]
        source=p[columns[src]].strip();ref=p[columns[tgt]].strip()
        assert ts(source)==r['source_sha256'] and ts(ref)==r['reference_sha256']
        prompt,_=build_prompt(src,tgt,source)
        ids=tokenizer.apply_chat_template([{'role':'user','content':prompt}],add_generation_prompt=True,return_dict=True,return_tensors='pt')['input_ids'][0].tolist()
        if len(ids)+spec['n_predict']>2048:holds.append(r['group'])
        request=dict(spec,prompt=ids)
        out.append({'group':r['group'],'row':r['row'],'phase':r['phase'],'role':r['role'],'direction':r['direction'],'source_sha256':r['source_sha256'],'reference_sha256':r['reference_sha256'],'prompt_text_sha256':ts(prompt),'prompt_token_sha256':sha(canonical(ids)),'prompt_tokens':len(ids),'request_sha256':sha(canonical(request)),'status':'CANDIDATE_ONLY'})
    assert len(out)==144 and len({r['group'] for r in out})==144
    print(json.dumps({'status':'ACTUAL_CORE_CANDIDATE_TOKENIZATION_NOT_ADMISSION','rows':out,'row_count':len(out),'prompt_token_min':min(r['prompt_tokens'] for r in out),'prompt_token_max':max(r['prompt_tokens'] for r in out),'context_limit_holds':holds,'versions':versions,'request_spec_sha256':sha(raw_spec),'corpus_py_sha256':sha(cp.read_bytes()),'tokenizer_sha256':c['models']['tokenizer']['tokenizer_json_sha256'],'candidate_pool_sha256':sha((stage/'public-candidate-pool.json').read_bytes()),'wall_seconds':round(time.monotonic()-t,3),'model_execution':'NOT_RUN','new_data_admission':0,'limits':'Historical decoder request reused for candidate identity and context preflight only. Final JIT prompt, reference, role, legality and independent review remain required; optional branches not tokenized/frozen here.'},ensure_ascii=False,indent=2,sort_keys=True))
if __name__=='__main__':main(pathlib.Path(sys.argv[1]))
