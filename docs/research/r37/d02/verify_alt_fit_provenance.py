"""Metadata and exact source-pair verification only; no semantic admission."""
import pathlib as P,hashlib as H,json,sys,zipfile,unicodedata,collections as C
def sha(p):return H.sha256(p.read_bytes()).hexdigest()
def pin(p,h):assert sha(p)==h,str(p);return p
def norm(s):return ' '.join(unicodedata.normalize('NFKC',s).split()).casefold()
def digest(s):return H.sha256(s.encode()).hexdigest()
def main():
 root=P.Path.home()/'.cache/mt-pruning';a=root/'r29-alt-scale-v1';b=root/'r29-alt-pilot-v1'
 proposal=json.load(sys.stdin);chosen=proposal['fit_candidates'];assert len(chosen)==64
 token=pin(a/'train.tokens.jsonl','5ac4ccd317f84f38e0f5442485847fc87a1288f202d0b5590a12edd6e1693ba1')
 raw=pin(a/'train.jsonl','30465b1f6a0444f974c41e67326526fa74135a0a9503f2116f58967fbd2a92f0')
 rec=pin(a/'token-receipt.json','ff97b876a7233677d368fe22052e0ed4b022379ef90a4eba8b369429ad5e255b')
 recipe=pin(a/'tokenize-scale.py','af9427286c57f95a270307a8d50f02ca4f8496d4345ad92854815a3a08a318e5')
 prep=pin(a/'prepare-raw.py','ee9ce6fb2d68646171217fee9f1fa46cf3c85109aaaf9ac8697c2cf19f79b32e')
 source_receipt=pin(b/'data-receipt.json','e4745ebe901b3db56eeb5ef5c809360b9b93a80da7dcb1709f724c4659871950')
 s=json.loads(source_receipt.read_text());src=pin(b/'ALT-Parallel-Corpus-20191206.zip',s['source_hashes']['ALT-Parallel-Corpus-20191206.zip'])
 tr=pin(b/'URL-train.txt',s['source_hashes']['URL-train.txt'])
 arts={l.split('\t',1)[0].split('.')[1] for l in tr.read_text(encoding='utf-8-sig').splitlines() if l.strip()}
 td={x['id']:x for l in token.open() for x in [json.loads(l)]};rd={x['id']:x for l in raw.open() for x in [json.loads(l)]}
 with zipfile.ZipFile(src) as z:
  data={l:dict(t.split('\t',1) for t in z.read('ALT-Parallel-Corpus-20191206/data_'+l+'.txt').decode('utf-8-sig').splitlines() if '\t' in t) for l in ('zh','my','en')}
 out=[];seen=set();ns=set()
 for q in chosen:
  k=q['id'];t=td[k];v=rd[k];dr=q['direction'];sl,tl=dr.split('-')
  assert t['direction']==v['direction']==dr and t['article']==v['article']==q['article'] and q['article'] in arts
  assert q['article'] not in seen;seen.add(q['article'])
  assert v['source']==data[sl][k].strip() and v['target']==data[tl][k].strip()
  norm_keys={(sl,norm(v['source'])),(tl,norm(v['target']))}
  assert not norm_keys&ns;ns|=norm_keys
  ids=t['input_ids'];n=t['response_start'];assert len(ids)==q['tokens'] and n==q['prompt_tokens'] and len(ids)-n==q['response_tokens'] and ids[-1]==120025
  assert digest(json.dumps(ids,separators=(',',':')))==q['token_record_sha256']
  out.append({'id':k,'article':q['article'],'direction':dr,'source_sha256':digest(v['source']),'human_reference_sha256':digest(v['target']),'source_norm_sha256':digest(norm(v['source'])),'reference_norm_sha256':digest(norm(v['target'])),'token_record_sha256':q['token_record_sha256'],'tokens':len(ids),'response_tokens':len(ids)-n,'eos_verified':True,'provenance':'EXACT_ALT_ORIGINAL_PARALLEL_TEXT','semantic_eligibility':'NOT_REVIEWED'})
 assert C.Counter(v['direction'] for v in out)=={'zh-my':32,'my-zh':32}
 print(json.dumps({'status':'ACTUAL_64_FIT_PROVENANCE_EXACT_NOT_SEMANTIC_ADMISSION','rows':out,'pins':{p.name:sha(p) for p in (token,raw,rec,recipe,prep,source_receipt,src,tr)},'normalized_within_selected_overlap':0,'eos_rows':64,'limits':['Full raw human reference and source strings match pinned original official train archive; no external teacher output. Token file/record and EOS exact; inherited tokenization recipe rejects length violations rather than truncating, actual re-tokenization not rerun.','64 distinct official train articles, source/reference normalized exact duplicates absent within this selected subset; no all-history near/reverse/variant or #13 independent proof.','Source license documented in previous ALT manifest, no independent bilingual semantic admission; previous historical scale receipt remains candidate-only. No source/target text published.']} ,ensure_ascii=False,sort_keys=True))
if __name__=='__main__':main()
