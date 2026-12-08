"""Exact fit-only historical source, reference and target normalized identities.
Run on source host under CPU lease, no model loading, no raw text output.
"""
import collections,hashlib,json,pathlib,subprocess,sys,time,unicodedata
def sha(s):return hashlib.sha256(s.encode()).hexdigest()
def norm(s):return ''.join(c for c in unicodedata.normalize('NFKC',s).casefold() if unicodedata.category(c)[0] not in 'PZC')
def run(stage):
 t=time.monotonic()
 root=pathlib.Path.home()/'.cache/mt-pruning'
 c=json.loads((stage/'common-research-contract.json').read_text())
 fitfile=stage/'conditional-fit-binding.json'
 assert hashlib.sha256(fitfile.read_bytes()).hexdigest()==c['artifacts']['fit_binding']['sha256']
 res=json.loads(subprocess.check_output([sys.executable,str(stage/'check_fit_reconstruction.py'),str(stage),str(root)],text=True))
 assert res['fit_verified']==110 and res['status']=='PASS'
 f=json.loads(fitfile.read_text())['conditional_selected']
 panel=json.loads((root/'r30-distill-v3/panels/alt-train480.json').read_text())['rows']; by={r['alt_id']:r for r in panel}
 teach={r['id']:r for r in (json.loads(l) for l in (root/'r30-teacher-alt480-v1/K128q4/runs.jsonl').open()) if not r['repeat']}
 rows=[]
 for r in f:
  p=by[r['id'].removeprefix('t:')]
  source=p['source'];ref=p['reference'];target=ref if r['target_kind']=='ALT_HUMAN_REFERENCE' else teach[r['id']]['text']
  assert sha(source)==r['source_sha256'] and sha(ref)==r['human_reference_sha256'] and sha(target)==r['target_sha256']
  rows.append({'group':'ALT_ARTICLE:'+r['article'],'source_id':'ALT:'+r['id'],'direction':r['direction'],'role':'fit','phase':'core','source_sha256':sha(source),'reference_sha256':sha(ref),'target_sha256':sha(target),'source_normalized_sha256':sha(norm(source)),'reference_normalized_sha256':sha(norm(ref)),'target_normalized_sha256':sha(norm(target)),'target_kind':r['target_kind'],'token_record_sha256':r['token_record_sha256'],'tokens':r['tokens'],'response_tokens':r['response_tokens'],'status':'HISTORICAL_RESEARCH_FIT_RECONSTRUCTED_PENDING_R38_BINDING','prior_evidence':r['evidence']})
 assert len(rows)==110 and len({r['group'] for r in rows})==110
 return {'status':'ACTUAL_FIT_METADATA_RECONSTRUCTED_NOT_R38_ADMISSION','rows':rows,'fit_reconstruction':res,'wall_seconds':round(time.monotonic()-t,3),'model_execution':'NOT_RUN','gpu_minutes':0}
if __name__=='__main__':print(json.dumps(run(pathlib.Path(sys.argv[1])),ensure_ascii=False,sort_keys=True,indent=2))
