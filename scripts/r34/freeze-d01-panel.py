"""Freeze D01 prospective panel: reuse unconsumed LA2 dev02, exact tokenizer and historical prompt protocol."""
import hashlib,json,pathlib as P,collections as C
from tokenizers import Tokenizer
R=P.Path.home()/'.cache/mt-pruning'
def read(p,h):
    b=p.read_bytes()
    if hashlib.sha256(b).hexdigest()!=h:raise ValueError(str(p))
    return b
def main():
    p=R/'r33-code-la2-l11-v1/la2-l13-dev02.json'
    old=json.loads(read(p,'430aae6b9ab79d9da420e8018b1e3507ad45e4aa6642aa75f009de9f9bc6fd48'))
    audit=json.loads(read(R/'r33-evidence-v1/l11-train-plan-v1/panel-audit.json','9fb6a2a53a1baa8723c19a50ee12e858f1b415eb355da7e25d999ae00aa033db'))
    assert audit['exact_overlap']==0 and audit['max_near_ratio']<.9 and audit['rows']==16 and audit['panel_sha256']=='430aae6b9ab79d9da420e8018b1e3507ad45e4aa6642aa75f009de9f9bc6fd48'
    tp=R/'hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06/tokenizer.json'
    read(tp,'ad96ef9f641b79bb63807bea87cecf1dd0534325b463dad44cccbb3d0c571db7');t=Tokenizer.from_file(str(tp))
    hist=json.loads((R/'r33-evidence-v1/block-loop-dev01-v1/plan.json').read_bytes())
    templates={}
    for d in ('zh-my','my-zh'):
        rs=[x for x in hist['rows'] if x['direction']==d];assert len(rs)==8
        splits=set()
        for x in rs:
            s=t.decode(x['prompt_ids'],skip_special_tokens=False)
            assert s.count(x['source'])==1 and t.encode(s,add_special_tokens=False).ids==x['prompt_ids']
            a,b=s.split(x['source']);splits.add((a,b))
        assert len(splits)==1;templates[d]=splits.pop()
    rows=[]
    for x in old['rows']:
        a,b=templates[x['direction']];s=a+x['source']+b
        ids=t.encode(s,add_special_tokens=False).ids
        assert ids[0]==120000 and ids[-3:]==[120007,120029,120030] and t.decode(ids,skip_special_tokens=False)==s
        rows.append(dict(x,prompt_ids=ids,split='prospective_research_only'))
    assert C.Counter(x['direction'] for x in rows)=={'zh-my':8,'my-zh':8} and len({x['id'] for x in rows})==len({x['source'] for x in rows})==16
    out={'scope':'R34_D01_PROSPECTIVE_DEV02_REUSE_NO_FIT','source_panel_sha256':audit['panel_sha256'],'source_audit_sha256':'9fb6a2a53a1baa8723c19a50ee12e858f1b415eb355da7e25d999ae00aa033db','tokenizer_sha256':'ad96ef9f641b79bb63807bea87cecf1dd0534325b463dad44cccbb3d0c571db7','historical_template_parity':16,'rows':rows,'limits':'Previously frozen builder development references, not independent gold. Historical audit 4240 sources, lexical overlap not semantic proof. No fit or tuning; reuse once for R34 screening.'}
    print(json.dumps(out,ensure_ascii=False,sort_keys=True,allow_nan=False))
if __name__=='__main__':main()
