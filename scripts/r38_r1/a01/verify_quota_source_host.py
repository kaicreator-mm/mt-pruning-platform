"""CPU-only pinned candidate request identities and TICO vs ALT train overlap."""
import collections,hashlib,json,pathlib,sys,time,zipfile
from verify_public_source_host import overlap,digest,text_sha
def sha(b):return hashlib.sha256(b).hexdigest()
def canon(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
def run(stage):
 t=time.monotonic();root=pathlib.Path.home()/'.cache/mt-pruning'
 c=json.loads((stage/'common-research-contract.json').read_text())
 raw=(stage/'quota-public-projection.json').read_bytes();rows=json.loads(raw)
 assert len(rows)==113 and len({r['group'] for r in rows})==113
 assert collections.Counter(r['phase'] for r in rows)=={'tico':30,'replacement':83}
 for r in rows:
  assert text_sha(r['source'])==r['source_sha256'] and text_sha(r['reference'])==r['reference_sha256']
 # compare all TICO representatives vs same public train and previously admitted fit target scope as Omni.
 archive=root/'r29-alt-pilot-v1/ALT-Parallel-Corpus-20191206.zip';train=root/'r29-alt-pilot-v1/URL-train.txt'
 assert digest(archive)==c['artifacts']['corpus']['sha256']
 assert digest(train)=='d57d680eebc9823b65c74c5de95320f17c3a5ead94bfa66a6849f3ed0cdd411a'
 train_ids={l.split('\t',1)[0].strip().removeprefix('URL.') for l in train.read_text(encoding='utf-8-sig').splitlines() if l.startswith('URL.')}
 assert len(train_ids)==1698
 historical={}
 with zipfile.ZipFile(archive) as z:
  for lang in ('my','zh'):
   pairs=[]
   for line in z.read('ALT-Parallel-Corpus-20191206/data_'+lang+'.txt').decode('utf-8-sig').splitlines():
    if '\t' not in line:continue
    ident,txt=line.split('\t',1);f=ident.split('.')
    if len(f)>=3 and f[1] in train_ids:pairs.append(('ALT_TRAIN:'+ident,txt.strip()))
   historical[lang]=pairs
 fit=json.loads((stage/'conditional-fit-binding.json').read_text())['conditional_selected']
 panel=json.loads((root/'r30-distill-v3/panels/alt-train480.json').read_text())['rows']
 by={r['alt_id']:r for r in panel}
 teacher={r['id']:r for r in (json.loads(l) for l in (root/'r30-teacher-alt480-v1/K128q4/runs.jsonl').open()) if not r['repeat']}
 for r in fit:
  a,b=r['direction'].split('-');p=by[r['id'].removeprefix('t:')]
  historical[a].append(('FIT_SOURCE:'+r['id'],p['source']))
  historical[b].append(('FIT_REFERENCE:'+r['id'],p['reference']))
  if r['target_kind']=='LOCAL_K128_ALT_DISTILLATION':historical[b].append(('FIT_TARGET:'+r['id'],teacher[r['id']]['text']))
 stats={};collisions={}
 for lang in ('my','zh'):
  pairs=[(r['group'],r['source'] if r['direction'].split('-')[0]==lang else r['reference']) for r in rows if r['phase']=='tico']
  hit,n=overlap(pairs,historical[lang])
  stats[lang]={'candidate_groups':len(pairs),'historical_strings':len(historical[lang]),'jaccard_pairs_compared':n,'collision_groups':len(hit)}
  collisions[lang]=hit
 excluded={r['public_group'] for a in collisions.values() for r in a}
 # Tokenizer only, no model loading. Candidate request not execution admission.
 import transformers,tokenizers,numpy
 versions={x.__name__:x.__version__ for x in (transformers,tokenizers,numpy)}
 assert versions==c['runtime']['evaluation']['required_tokenizer_versions']
 cp=pathlib.Path.home()/'mt-pruning-platform/mtpruning/corpus.py'
 assert digest(cp)==c['models']['tokenizer']['corpus_py_sha256']
 sys.path.insert(0,str(cp.parents[1]))
 from mtpruning.corpus import build_prompt
 td=pathlib.Path(c['models']['tokenizer']['host_path'])
 assert digest(td/'tokenizer.json')==c['models']['tokenizer']['tokenizer_json_sha256']
 assert digest(td/'tokenizer_config.json')==c['models']['tokenizer']['tokenizer_config_sha256']
 spec_raw=(stage/'request-spec.json').read_bytes();assert sha(spec_raw)==c['artifacts']['request_spec']['sha256']
 spec=json.loads(spec_raw);assert 'prompt' not in spec
 tok=transformers.AutoTokenizer.from_pretrained(str(td),local_files_only=True,trust_remote_code=False)
 result=[];holds=[]
 for r in rows:
  a,b=r['direction'].split('-');prompt,_=build_prompt(a,b,r['source'])
  ids=tok.apply_chat_template([{'role':'user','content':prompt}],add_generation_prompt=True,return_dict=True,return_tensors='pt')['input_ids'][0].tolist()
  if len(ids)+spec['n_predict']>2048:holds.append(r['group'])
  result.append({'group':r['group'],'phase':r['phase'],'direction':r['direction'],'role':r['role'],'source_sha256':r['source_sha256'],'reference_sha256':r['reference_sha256'],'prompt_text_sha256':text_sha(prompt),'prompt_token_sha256':sha(canon(ids)),'prompt_tokens':len(ids),'request_sha256':sha(canon(dict(spec,prompt=ids))),'status':'CANDIDATE_ONLY'})
 return {'status':'ACTUAL_TICO_ALT_OVERLAP_AND_QUOTA_TOKENIZATION_NOT_ADMISSION','projection_sha256':sha(raw),'tico_alt_overlap':{'train_articles':len(train_ids),'stats':stats,'collisions':collisions,'excluded_groups':sorted(excluded),'collision_group_count':len(excluded)},'tokenization':{'rows':result,'row_count':len(result),'versions':versions,'request_spec_sha256':sha(spec_raw),'prompt_token_min':min(r['prompt_tokens'] for r in result),'prompt_token_max':max(r['prompt_tokens'] for r in result),'context_limit_holds':holds},'new_data_admitted':0,'model_execution':'NOT_RUN','gpu_minutes':0,'wall_seconds':round(time.monotonic()-t,3),'limits':'TICO 30 representatives vs public ALT official train and prior fit source/ref/targets; Omni replacements inherited complete member overlap from previous checks. Candidate request identities only. No private controls, pretraining or full all-history proof.'}
if __name__=='__main__':print(json.dumps(run(pathlib.Path(sys.argv[1])),ensure_ascii=False,sort_keys=True,indent=2))
