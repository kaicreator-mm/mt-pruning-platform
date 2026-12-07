"""Train-only ALT/K128 historical source and token audit; no R37 admission."""
import pathlib as P, hashlib as H, json, zipfile, collections as C, sys, unicodedata
def sha(b):return H.sha256(b).hexdigest()
def pin(p,h):
 b=p.read_bytes();assert sha(b)==h,str(p);return b
def lines(b):return [json.loads(l) for l in b.splitlines()]
def norm(s):return ' '.join(unicodedata.normalize('NFKC',s).split()).casefold()
def main():
 root=P.Path.home()/'.cache/mt-pruning'; r=root/'r30-distill-v3'; a=root/'r29-alt-pilot-v1'
 rec=json.loads(pin(r/'data/receipt.json','aa45e2d7cc1009346d81cf33949c66670cebd46cc776a068aa1a2bf2e02b2e6f'))
 assert rec['status']=='V3_DISTILLATION_DATA_ADMITTED_BY_AUTOMATIC_RULES' and rec['kept']==425
 assert rec['teacher_model_sha256']=='5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619'
 train=lines(pin(r/'data/train.jsonl',rec['files']['train']))
 panel=json.loads(pin(r/'panels/alt-train480.json',rec['panel_sha256']))
 journal=lines(pin(root/'r30-teacher-alt480-v1/K128q4/runs.jsonl',rec['teacher_runs_sha256']))
 by={x['id']:x for x in panel['rows']};j={x['id']:x for x in journal if not x['repeat']}
 assert len(by)==len(j)==480 and len(train)==425 and len(journal)==486 and all(x['split']=='train' for x in by.values())
 sr=json.loads(pin(a/'data-receipt.json','e4745ebe901b3db56eeb5ef5c809360b9b93a80da7dcb1709f724c4659871950'))
 import io
 with zipfile.ZipFile(io.BytesIO(pin(a/'ALT-Parallel-Corpus-20191206.zip',sr['source_hashes']['ALT-Parallel-Corpus-20191206.zip']))) as z:
  orig={l:dict(t.split('\t',1) for t in z.read('ALT-Parallel-Corpus-20191206/data_'+l+'.txt').decode('utf-8-sig').splitlines() if '\t' in t) for l in ('zh','my')}
 index=pin(a/'URL-train.txt',sr['source_hashes']['URL-train.txt'])
 official={l.split('\t',1)[0].split('.')[1] for l in index.decode('utf-8-sig').splitlines() if l.strip()}
 out=[]
 for x in train:
  d=x['direction']
  if d not in ('zh-my','my-zh'):continue
  k=x['id'];v=by[k];t=j[k];sl,tl=d.split('-');i=v['alt_id'];ids=x['input_ids'];n=x['response_start']
  assert x['article']==v['article'] in official and x['direction']==v['direction']==t['direction']
  assert v['source']==orig[sl][i].strip() and v['reference']==orig[tl][i].strip()
  assert t['model_sha256']==rec['teacher_model_sha256'] and t['finish']=='eos' and not t['repeat']
  assert ids[:n]==v['prompt_ids'] and ids[-1]==120025 and 0<n<len(ids)<=512 and len(ids)-n<=384
  # Distinguish exact native token lineage from re-tokenized target; only exact rows count below.
  exact=ids[n:]==t['raw_tokens'] or ids[n:]==t['tokens']+[120025]
  out.append(dict(id=k,alt_id=i,article=x['article'],direction=d,source_sha256=sha(v['source'].encode()),reference_sha256=sha(v['reference'].encode()),teacher_text_sha256=sha(t['text'].encode()),source_norm_sha256=sha(norm(v['source']).encode()),target_norm_sha256=sha(norm(t['text']).encode()),token_sha256=sha(json.dumps(ids,separators=(',',':')).encode()),tokens=len(ids),response_tokens=len(ids)-n,exact_teacher_token_suffix=exact))
 assert C.Counter(x['direction'] for x in out)=={'zh-my':140,'my-zh':137}
 print(json.dumps({'rows':out,'historical_receipt_sha256':sha((r/'data/receipt.json').read_bytes()),'pins':{'train':rec['files']['train'],'panel':rec['panel_sha256'],'teacher_journal':rec['teacher_runs_sha256'],'teacher_model':rec['teacher_model_sha256'],'ALT_archive':sr['source_hashes']['ALT-Parallel-Corpus-20191206.zip'],'ALT_train_index':sr['source_hashes']['URL-train.txt']},'limits':['Historical automatic risk rules, not independent semantic quality or new R37 admission.','Source and human reference match pinned ALT archive; teacher is local original K128, no Wave01 Gemini source. Exact teacher journal and prompt/EOS; only exact suffix rows eligible for provisional pool.','No historical dev or new held panel opened, no GPU/training, no external model requests.']},ensure_ascii=False,sort_keys=True))
if __name__=='__main__':main()
