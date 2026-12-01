import sys,json,pathlib,zipfile,hashlib,random,unicodedata,re,collections
P=pathlib.Path; d=P(sys.argv[1]); s=P(sys.argv[2]); z=zipfile.ZipFile(s/'ALT-Parallel-Corpus-20191206.zip'); langs=('zh','en','my'); data={l:dict(x.split('\t',1) for x in z.read('ALT-Parallel-Corpus-20191206/data_'+l+'.txt').decode('utf-8-sig').splitlines()) for l in langs}; old=[json.loads(x) for x in (d/'pilot.jsonl').read_text().splitlines()]; assert len(old)==72; norm=lambda t:' '.join(unicodedata.normalize('NFKC',t).split()).casefold(); articles={x['article'] for x in old}; seen={l:{norm(data[l][x['id']]) for x in old} for l in langs}; rng=random.Random(129); dirs=['zh-my','my-zh','zh-en','en-zh','en-my','my-en']; out={}
for split,counts in [('dev',[8]*6),('train',[320,320,80,80,80,80])]:
 allowed={x.split('\t',1)[0].split('.')[1] for x in (s/f'URL-{split}.txt').read_text().splitlines()}; ids=sorted(i for i in data['zh'] if i.split('.')[1] in allowed);rng.shuffle(ids); rows=[]
 for direction,n in zip(dirs,counts):
  a,b=direction.split('-');k=0
  for i in ids:
   article=i.split('.')[1];t={l:data[l][i].strip() for l in langs}
   if article in articles or any(len(v)<3 or norm(v) in seen[l] for l,v in t.items()):continue
   if not re.search(r'[\u1000-\u109f]',t['my']) or not re.search(r'[\u3400-\u9fff]',t['zh']):continue
   if len(t['my'])>280 or len(t['en'])>220 or len(t['zh'])>100:continue
   rows.append(dict(id=i,article=article,direction=direction,source=t[a],target=t[b]));articles.add(article)
   for l in langs:seen[l].add(norm(t[l]))
   k+=1
   if k==n:break
  if k!=n:raise ValueError((split,direction,k,n))
 rng.shuffle(rows);p=d/(split+'.jsonl');p.write_text(''.join(json.dumps(x,ensure_ascii=False,separators=(',',':'))+'\n' for x in rows));out[split]={'rows':len(rows),'directions':dict(collections.Counter(x['direction'] for x in rows)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
print(json.dumps(out)); (d/'raw-receipt.json').write_text(json.dumps({'status':'RAW_CANDIDATES_NOT_TOKENIZED','seed':129,'pilot_excluded':72,'article_and_normalized_disjoint':True,'splits':out},indent=2)+'\n')
