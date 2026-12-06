"""R33 first real-evidence import. No inference, training, or historical data mutation.
Use existing shared CPU lease for actual trace I/O. A fresh output per mode.
"""
import argparse,collections as C,hashlib,json,pathlib as P,sqlite3,struct,math,unicodedata as U
R=P.Path.home()/'.cache/mt-pruning';D=R/'r32-capability-recovery-v2';F=R/'r31-scale-training-v1/risk-frozen-v1/dataset-frozen';O=R/'r33-evidence-v1'
PINS={
 'manifest':'b5930713047cc7799d2e914d5d1939dac2e72898b5430f1d445f17639d639a6d',
 'native':'2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63',
 'scale':'a9c47ad902e37470994b542e5468f04b9d9088cfc0416a40ef62b21102c384a1',
 'mask':'b215a0d2c00c75416999dbaf61d3dfb1af5a85bebd01d534c3ec550e3f2188c3',
 'fusion':'a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170',
 'teacher':'5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619',
 'plan':'f6e71f9a6a82244389dae870df279f4b3e22b011f4b150bceaf40a018b6bcf87',
 'capture':'ea20bd1502fe6ebbd9e0e4b0592f189eb4b3afd6ef2d56055e7cef34acf5b6b2',
 'i11':'62b2286021fbd89ca570fb2982b55f8dd1dd70dcde576b35a93ff362cffed40a',
 'i15':'0cafa05fe25e4985a7826c5850e2ad5fe6466332fc24fddac48c81c25b7b14be',
 'i40':'ccc41919644649081b73187fe49ebae1d0b50033ab9761ddb423ff62a44f3a9a',
 'lexicon':'ad294bd878069388ca637e3a8448cf6598f1bf6a59cbe131232e48a37b10dd99'}
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def js(p,pin=None):
 if pin:assert sha(p)==pin,p
 return json.loads(p.read_text())
def jl(p):return [json.loads(x) for x in p.open()]
def textsha(s):return hashlib.sha256(s.encode()).hexdigest()
def canon(s):return ''.join(U.normalize('NFC',s).casefold().split())
def dump(p,x):
 with p.open('x') as f:json.dump(x,f,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)
 return sha(p)
def dataset():
 m=js(F/'dataset-manifest.json',PINS['manifest']);rows={}
 for n,v in m['files'].items():
  p=F/n;assert p.stat().st_size==v['bytes'] and sha(p)==v['sha256'],n
 for split,n in [('train',2000),('dev',400)]:
  ls=jl(F/(split+'-lineage.jsonl'));ts=jl(F/(split+'.jsonl'))
  assert len(ls)==len(ts)==n
  for a,b in zip(ls,ts):
   assert all(a[k]==b[k] for k in ('id','article','direction','input_ids','response_start'))
   assert textsha(a['source'])==a['source_sha256'] and textsha(a['target'])==a['target_sha256'],a['id']
   assert 0<a['response_start']<len(a['input_ids'])<=m['max_len'] and a['id'] not in rows
   rows[a['id']]=dict(a,split=split)
 assert not ({canon(x['source']) for x in rows.values() if x['split']=='train'} & {canon(x['source']) for x in rows.values() if x['split']=='dev'})
 assert not ({x['article'] for x in rows.values() if x['split']=='train'} & {x['article'] for x in rows.values() if x['split']=='dev'})
 return rows,m
def e01(rows,m):
 p=R/'r31-scale-training-v1/scale-input.jsonl';assert sha(p)==PINS['scale'];external=jl(p);assert len(external)==4000 and len({x['id'] for x in external})==4000
 native=js(R/'r31-k64-small-v1/flores-zhmy200.json',PINS['native'])['rows'];assert len(native)==200
 for x in native:assert isinstance(x['source'],str)
 overlap=set(canon(x['source']) for x in native)&set(canon(x['source']) for x in rows.values() if x['split']=='train');assert not overlap
 cand={x['id']:x for x in external};stats={};external_match=C.Counter();unmatched=[]
 for split in ('train','dev'):
  for direction in ('zh-my','my-zh'):
   z=[x for x in rows.values() if x['split']==split and x['direction']==direction];assert len(z)==(1000 if split=='train' else 200)
   counter=lambda k:dict(C.Counter(str(x[k]) for x in z))
   risks=C.Counter(r for x in z for r in x['review_evidence'].get('risk',[]))
   reviews=C.Counter(x['review_evidence']['kind'] for x in z)
   target_tokens=[len(x['input_ids'])-x['response_start'] for x in z]
   stats[split+'/'+direction]=dict(rows=len(z),teachers=counter('teacher'),domains=counter('domain'),length_groups=counter('length_group'),risks=dict(risks),review_kinds=dict(reviews),target_tokens=sum(target_tokens),mean_target_tokens=sum(target_tokens)/len(z))
   for x in z:
    a=cand.get(x['id'])
    if not a:unmatched.append(x['id']);continue
    assert a['source']==x['source'] and a['direction']==x['direction'],x['id']
    if x['teacher'] in a['candidates']:
     v=a['candidates'][x['teacher']]; external_match['external_selected_exact' if v['target']==x['target'] else 'external_selected_changed']+=1
    else:external_match['selected_teacher_not_in_four_external']+=1
 return dict(status='ACTUAL_E01_HISTORICAL_CORPUS_AUDIT',manifest_sha256=PINS['manifest'],native_sha256=PINS['native'],scale_sha256=PINS['scale'],external_sources=len(external),groups=stats,external_match=dict(external_match),unmatched_ids=unmatched,exact_train_dev_overlap=0,exact_train_native_overlap=len(overlap),limits='Existing selected 2400 source/target pairs and 4000 external source rows; historical review evidence not human gold. Exact normalized-source isolation not semantic near-duplicate proof. No new target admission, #13 access or training.')
def route_records(b,q):
 n=len(q['prompt_ids']);prefix=q['prefix'];assert struct.unpack_from('<6i',b)==(0x52333231,120832,n,n+len(prefix),64,1)
 off=24;pos=0;count=0
 while True:
  a,=struct.unpack_from('<i',b,off);off+=4
  if a==-1:break
  k,nt=struct.unpack_from('<2i',b,off);off+=8
  assert a==pos and nt==378 and k==(min(32,n-pos) if pos<n else 1);pos+=k;off+=120832*4
  wanted=pos>=n;z={}
  for _ in range(nt):
   ln,=struct.unpack_from('<i',b,off);off+=4;tag=b[off:off+ln].decode('ascii');off+=ln
   cnt,=struct.unpack_from('<i',b,off);off+=4
   if wanted and tag.startswith(('ffn_moe_topk-','ffn_moe_weights_scaled-')):
    assert cnt==8,(tag,cnt);z[tag]=struct.unpack_from('<8f',b,off)
   off+=4*cnt
   assert off<=len(b)
  if wanted:
   assert len(z)==94;count+=1
   yield pos-n,z
 assert off==len(b) and pos==n+len(prefix) and count==len(prefix)+1
def add_route(db,model,source,split,direction,phase,step,layer,ids,weights,evidence):
 assert len(ids)==8 and len(set(ids))==8 and all(isinstance(x,int) and 0<=x<128 for x in ids)
 assert len(weights)==8 and all(w is None or (math.isfinite(w) and w>=0) for w in weights)
 db.executemany('INSERT INTO route VALUES(?,?,?,?,?,?,?,?,?,?,?)',[(model,source,split,direction,phase,step,layer,i,x,w,evidence) for i,(x,w) in enumerate(zip(ids,weights))])
def b01(rows):
 p=D/'ngram-fusion-structure-v1';plan=js(p/'plan.json',PINS['plan']);cap=js(p/'capture-complete.json',PINS['capture'])
 assert cap['plan_sha256']==PINS['plan'] and cap['model_sha256']==plan['model_sha256']==PINS['fusion']
 mask=js(R/'r28-mask-design/out/mask-robust64.json',PINS['mask']);mask=mask.get('kept') or mask
 assert set(mask)==set(map(str,range(1,48))) and all(len(v)==64 and len(set(v))==64 for v in mask.values())
 out=O/'b01.sqlite';assert not out.exists()
 db=sqlite3.connect(out);db.executescript("""
 CREATE TABLE source(id TEXT PRIMARY KEY,direction TEXT NOT NULL,split TEXT NOT NULL,source_sha TEXT NOT NULL,article TEXT NOT NULL);
 CREATE TABLE evidence(id TEXT PRIMARY KEY,path TEXT NOT NULL,sha TEXT NOT NULL,level TEXT NOT NULL,limits TEXT NOT NULL);
 CREATE TABLE route(model TEXT,source TEXT,split TEXT,direction TEXT,phase TEXT,step INTEGER,layer INTEGER,rank INTEGER,expert INTEGER,weight REAL,evidence TEXT,PRIMARY KEY(model,source,phase,step,layer,rank,evidence));
 CREATE TABLE component(evidence TEXT,source TEXT,variant TEXT,layer INTEGER,direction TEXT,payload TEXT);
 CREATE TABLE deleted_contribution(evidence TEXT,source TEXT,variant TEXT,layer INTEGER,direction TEXT,expert INTEGER,weight REAL,norm REAL,alignment REAL,oracle_remaining REAL);
 """)
 db.executemany('INSERT INTO source VALUES(?,?,?,?,?)',[(x['id'],x['direction'],x['split'],x['source_sha256'],x['article']) for x in rows.values()])
 counts=C.Counter();files=0
 for i,q in enumerate(plan['rows']):
  a=rows[q['id']];assert a['source_sha256']==q['source_sha256'] and a['direction']==q['direction']
  assert (a['split']=='train')==(q['split']=='fit')
  f=p/'fusion'/f'{i}-1.bin';rel=str(f.relative_to(D));h=cap['files'][rel]['sha256'];assert sha(f)==h
  ev='capture/'+q['id'];db.execute('INSERT INTO evidence VALUES(?,?,?,?,?)',(ev,rel,h,'OBSERVATION','Actual Fusion captured final prefill and forced decode prefix; not free-generation or causal function.'))
  for step,z in route_records(f.read_bytes(),q):
   for l in range(1,48):
    local=z[f'ffn_moe_topk-{l}'];assert all(e==int(e) and 0<=int(e)<64 for e in local)
    ids=[mask[str(l)][int(e)] for e in local];w=z[f'ffn_moe_weights_scaled-{l}']
    add_route(db,PINS['fusion'],q['id'],a['split'],q['direction'],'prefill_last' if step==0 else 'forced_decode',step,l,ids,w,ev);counts[a['split']]+=8
  files+=1
  if files%20==0:db.commit();print('B01_FILES',files,flush=True)
 assert files==160
 for n in ('i11','i15','i40'):
  rel={'i11':'i11-task-route-v1/result.json','i15':'i15-same-state-v1/result.json','i40':'i40-source-form-components-v1/result.json'}[n]
  x=js(D/rel,PINS[n]);db.execute('INSERT INTO evidence VALUES(?,?,?,?,?)',(n,rel,PINS[n],'OBSERVATION' if n=='i11' else 'SAME_STATE_COMPONENT_DIAGNOSIS',x['limits']))
  if n=='i11':
   for k in ('earlier_prefill','first_divergence'):
    for z in x[k]:
     a=rows[z['id']];assert a['direction']==z['direction']
     for model,field in [('teacher','teacher_ids'),('fusion','student_original_ids')]:
      ids=z[field];add_route(db,PINS[model],z['id'],a['split'],z['direction'],'i11_'+k,z['position'],z['layer'],ids,[None]*8,n)
      counts['i11']+=8
  else:
   for z in x['rows']:
    db.execute('INSERT INTO component VALUES(?,?,?,?,?,?)',(n,z['id'],z['kind'],z['layer'],z['direction'],json.dumps(z,sort_keys=True)))
    for e in z.get('deleted_experts',[]):db.execute('INSERT INTO deleted_contribution VALUES(?,?,?,?,?,?,?,?,?,?)',(n,z['id'],z['kind'],z['layer'],z['direction'],e['expert'],e['weight'],e['norm'],e['alignment'],e['oracle_remaining']))
 db.executescript('CREATE INDEX route_source ON route(source,phase,layer,expert);CREATE INDEX route_expert ON route(model,layer,expert,direction,split);')
 db.commit();assert db.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
 result=dict(status='ACTUAL_B01_EVIDENCE_INDEX',counts=dict(counts),capture_files=files,route_rows=db.execute('SELECT count(*) FROM route').fetchone()[0],capture_sources=db.execute("SELECT count(DISTINCT source) FROM route WHERE evidence LIKE 'capture/%'").fetchone()[0],distinct_layers=db.execute('SELECT count(DISTINCT layer) FROM route').fetchone()[0],distinct_layer_experts=db.execute('SELECT count(*) FROM (SELECT DISTINCT layer,expert FROM route)').fetchone()[0],component_rows=db.execute('SELECT count(*) FROM component').fetchone()[0],deleted_contributions=db.execute('SELECT count(*) FROM deleted_contribution').fetchone()[0],limits='160 historical captured sources, all original IDs mapped using exact retained mask. I11 selected sources and I15/I40 group/per-expert evidence separate. No unobserved weights invented. No R27 broad raw import yet; incremental B01 scope.')
 db.close();result['sqlite_sha256']=sha(out);return result
def units(s):
 import regex
 a=[m.group() for m in regex.finditer(r'[A-Za-z0-9]+(?:[.,][0-9]+)*|\X',U.normalize('NFC',s))]
 return tuple(x.casefold() for x in a if not x.isspace())
def n01(rows):
 lex=js(D/'ngram-aligned-phrase-v1/lexicon.json',PINS['lexicon']);assert lex['dataset_manifest_sha256']==PINS['manifest'] and len(lex['entries'])==856
 p=O/'b01.sqlite';prev=js(O/'b01-result.json');assert sha(p)==prev['sqlite_sha256']
 target=O/'n01.sqlite';assert not target.exists()
 db=sqlite3.connect(target);db.execute('ATTACH DATABASE ? AS b',(str(p),));db.executescript('CREATE TABLE phrase(id INTEGER PRIMARY KEY,direction TEXT,source_units TEXT,target_units TEXT,support INTEGER,dominance REAL,reverse_dominance REAL);CREATE TABLE hit(phrase INTEGER,source TEXT,split TEXT,direction TEXT,PRIMARY KEY(phrase,source));')
 lookup=C.defaultdict(list);width=C.defaultdict(set)
 for i,e in enumerate(lex['entries']):
  key=tuple(e['source']);d=e['direction'];lookup[(d,key)].append(i);width[d].add(len(key));db.execute('INSERT INTO phrase VALUES(?,?,?,?,?,?,?)',(i,d,json.dumps(e['source'],ensure_ascii=False),json.dumps(e['target'],ensure_ascii=False),e['support'],e['dominance'],e['reverse_dominance']))
 hits=C.Counter();matched=C.defaultdict(set)
 for x in rows.values():
  u=units(x['source']);d=x['direction'];ids=set()
  for k in width[d]:
   for j in range(len(u)-k+1):ids.update(lookup.get((d,u[j:j+k]),()))
  db.executemany('INSERT INTO hit VALUES(?,?,?,?)',[(i,x['id'],x['split'],d) for i in sorted(ids)])
  key=x['split']+'/'+d;hits[key]+=len(ids)
  if ids:matched[key].add(x['id'])
 db.execute('CREATE INDEX hit_source ON hit(source)')
 # Source-level co-occurrence, not aligned source token locations or expert ownership.
 db.executescript("""
 CREATE TABLE source_expert AS SELECT source,split,direction,phase,layer,expert,count(*) invocations,avg(weight) mean_weight FROM b.route WHERE evidence LIKE 'capture/%' GROUP BY source,split,direction,phase,layer,expert;
 CREATE INDEX sx_source ON source_expert(source);
 CREATE TABLE association AS SELECT h.phrase,s.split,s.direction,s.phase,s.layer,s.expert,count(*) source_count,sum(s.invocations) invocations,avg(s.mean_weight) mean_source_weight FROM hit h JOIN source_expert s ON h.source=s.source GROUP BY h.phrase,s.split,s.direction,s.phase,s.layer,s.expert;
 CREATE INDEX assoc_phrase ON association(phrase,split,layer,expert);
 """)
 db.commit();assert db.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
 result=dict(status='ACTUAL_N01_SOURCE_PHRASE_ROUTE_ASSOCIATION',lexicon_entries=856,hit_counts=dict(hits),sources_with_hit={k:len(v) for k,v in matched.items()},captured_sources_with_hit=db.execute('SELECT count(DISTINCT h.source) FROM hit h JOIN source_expert s ON h.source=s.source').fetchone()[0],association_rows=db.execute('SELECT count(*) FROM association').fetchone()[0],b01_sha256=prev['sqlite_sha256'],limits='Source-level co-occurrence on historical captured data; aligned graphemes are not Burmese words; statistical phrase table not gold. No causal knowledge assignment or live memory intervention. Train/dev split preserved; dev references not used in hit lookup.')
 db.close();result['sqlite_sha256']=sha(target);return result
def main():
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['e01','b01','n01']);a=p.parse_args();O.mkdir(mode=0o700,exist_ok=True)
 rows,m=dataset()
 result={'e01':lambda:e01(rows,m),'b01':lambda:b01(rows),'n01':lambda:n01(rows)}[a.mode]()
 h=dump(O/(a.mode+'-result.json'),result);print('RESULT',a.mode,h,json.dumps(result,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
