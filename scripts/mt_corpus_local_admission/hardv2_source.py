"""Read-only: hash the hard-v2 source chain on LAN200 (v1 audit rows + v2 patch). Emits ids and hashes only."""
import json,hashlib,sys,glob
from pathlib import Path
h=Path.home()/'.cache/mt-pruning'
sha=lambda b:hashlib.sha256(b).hexdigest()
def fsha(p):
    hh=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):hh.update(b)
    return hh.hexdigest()
def tx(t):return sha(t.encode('utf-8'))
files={}
v1=sorted((h/'r39-r2-myzh-hard-v1-audit').glob('v1-*.jsonl'))
old={}
for p in v1:
    files[str(p)]=fsha(p)
    for l in open(p,encoding='utf-8'):
        if l.strip():
            r=json.loads(l);old[r['id']]=r
d=h/'r39-r2-myzh-hard-v2-audit'
for n in ('audit.json','audit.py','patch.json','triage.jsonl'):files[str(d/n)]=fsha(d/n)
patch=json.loads((d/'patch.json').read_text())
keys=set()
rows=[]
for pid in sorted(old):
    r=old[pid];keys|=set(r)
    pr=[p for p in patch if p['id']==pid]
    if pr:
        assert len(pr)==1 and pr[0]['source']==r['source'] and pr[0]['target_old' if 'target_old' in pr[0] else 'old']==r['target']
    rows.append(dict(id=pid,v1_source=tx(r['source']),v1_target=tx(r['target']),v1_status=r.get('self_review_status'),
        patched=bool(pr),v2_target=tx(pr[0]['target']) if pr else None,v2_status=pr[0].get('status') if pr else None))
out=dict(files=files,v1_files=len(v1),rows=rows,old_keys=sorted(keys),patch_rows=len(patch),patch_keys=sorted({k for p in patch for k in p}))
Path(sys.argv[1]).write_text(json.dumps(out,ensure_ascii=False))
print(len(rows),len(patch),sorted(keys))
