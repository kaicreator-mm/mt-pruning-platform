"""Prepare an optional independent ALT parallel-corpus candidate arm.
Do not use Wave01 sources/outputs. All references are original NICT corpus text.
This is structural/length screening, not semantic admission or training."""
import argparse,collections as C,hashlib,json,pathlib as P,random,re,unicodedata as U,zipfile
from prepare_scale import Guard,need,sha,norm,tri,write,save,EOS,V
from assemble_approved import valid_tokens
PINS={"ALT-Parallel-Corpus-20191206.zip":"05f7b31b517d4c4e074bb7fb57277758c0e3e15d1ad9cfc5727e9bce79b07bbd","URL-train.txt":"d57d680eebc9823b65c74c5de95320f17c3a5ead94bfa66a6849f3ed0cdd411a","URL-dev.txt":"e3d35c2f54e204216011a2509925b359c5712c768c2b17bc74e19b8d4ec7e50d","URL-test.txt":"6d67d6bf5c4e7574116355d71ef927c66aca2f7ab7267b14591ea250f24ec722"}
def mapping(lines):
    a={}
    for l in lines:
        if l.strip():
            k,v=l.split("\t",1);need(k not in a,"duplicate corpus id");a[k]=v.strip()
    return a
def number_forms(s):
    s="".join(str(U.decimal(c)) if c.isdecimal() else c for c in U.normalize("NFKC",s))
    return sorted(re.findall(r"\d+(?:[.,:/-]\d+)*",s))
def main(a):
    from transformers import AutoTokenizer
    import sys
    R=P.Path(a.root);D=R/"r29-alt-pilot-v1";out=P.Path(a.output)
    for f,h in PINS.items():need(sha(D/f)==h,"official corpus pin "+f)
    with zipfile.ZipFile(D/"ALT-Parallel-Corpus-20191206.zip") as z:
        pre="ALT-Parallel-Corpus-20191206/"
        data={l:mapping(z.read(pre+"data_"+l+".txt").decode("utf-8-sig").splitlines()) for l in ("zh","my","en")}
        readme=z.read(pre+"README.txt").decode("utf-8-sig")
    need(all(set(x)==set(data["zh"]) for x in data.values()) and len(data["zh"])==20106,"aligned corpus cardinality")
    arts={s:{k.split(".")[1]:v for k,v in mapping((D/("URL-"+s+".txt")).read_text(encoding="utf-8-sig").splitlines()).items()} for s in ("train","dev","test")}
    need({s:len(v) for s,v in arts.items()}=={"train":1698,"dev":98,"test":97} and not (set(arts["train"])&set(arts["dev"]) or set(arts["train"])&set(arts["test"]) or set(arts["dev"])&set(arts["test"])),"official split")
    corpus=R/"run-d01b-r19/corpus/corpus.jsonl";fd=R/"r31-k64-small-v1/flores-zhmy200.json"
    need(sha(corpus)=="9caa788d82dea867889bdac6e62c0f1a3ff1b6d4b3ccd7cad19ba74c5a98a0c4" and sha(fd)=="2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63","protected pins")
    protect={norm(r[k]) for r in [*map(json.loads,corpus.open()),*json.loads(fd.read_text())["rows"]] for k in ("source","reference") if r.get(k)}
    # Only normalize held-out text for exclusion. Never emit the ALT test rows.
    eval_strings={norm(data[l][i]) for i in data["zh"] if i.split(".")[1] in arts["test"] for l in ("zh","my","en")}
    dev_strings={norm(data[l][i]) for i in data["zh"] if i.split(".")[1] in arts["dev"] for l in ("zh","my","en")}
    guards={"dev":Guard(protect|eval_strings),"train":Guard(protect|eval_strings|dev_strings)}
    M=R/"hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06"
    need(sha(M/"tokenizer.json")=="ad96ef9f641b79bb63807bea87cecf1dd0534325b463dad44cccbb3d0c571db7","tokenizer pin")
    tok=AutoTokenizer.from_pretrained(str(M),local_files_only=True,trust_remote_code=False);need(tok.eos_token_id==EOS,"EOS")
    sys.path.insert(0,str(P.Path.home()/"mt-pruning-platform"))
    from mtpruning.corpus import build_prompt
    sp=set(tok.all_special_ids);used=set();grams=[];inv=C.defaultdict(list);outrows={};rej=C.Counter()
    def unique(texts):
        a=[norm(x) for x in texts]
        if len(set(a))!=len(a) or any(v in used for v in a):return False
        gs=[tri(v) for v in a]
        for g in gs:
            if len(g)<10:continue
            cs=C.Counter(j for t in g for j in inv[t])
            if any(n/(len(g)+len(grams[j])-n)>=.80 for j,n in cs.items()):return False
        for v,g in zip(a,gs):
            used.add(v);j=len(grams);grams.append(g)
            if len(g)>=10:
                for t in g:inv[t].append(j)
        return True
    for split,quota in (("dev",250),("train",1200)):
        ids=sorted(i for i in data["zh"] if i.split(".")[1] in arts[split])
        random.Random(20261204+(split=="train")).shuffle(ids);cnt=C.Counter();selected=[]
        for i in ids:
            ar=i.split(".")[1];z,m,e=(data[l][i] for l in ("zh","my","en"))
            if any(not t or "\ufffd" in t or any(U.category(c)=="Cc" and c not in "\r\n\t" for c in t) for t in (z,m,e)) or not re.search("[\u3400-\u9fff]",z) or not re.search("[\u1000-\u109f]",m):rej[(split,"script_or_invalid")]+=1;continue
            if not .7<=len(norm(m))/max(1,len(norm(z)))<=13:rej[(split,"length_ratio")]+=1;continue
            if not number_forms(z)==number_forms(m)==number_forms(e):rej[(split,"numeric_forms_differ")]+=1;continue
            if any(guards[split].check(norm(t)) for t in (z,m,e)):rej[(split,"protected_overlap")]+=1;continue
            d="zh-my" if cnt["zh-my"]<=cnt["my-zh"] else "my-zh"
            if cnt[d]>=quota:d="my-zh" if d=="zh-my" else "zh-my"
            src,tgt=(z,m) if d=="zh-my" else (m,z)
            src_lang,tgt_lang=d.split("-");prompt,_=build_prompt(src_lang,tgt_lang,src)
            p=tok.apply_chat_template([{"role":"user","content":prompt}],add_generation_prompt=True,return_dict=True,return_tensors="pt")["input_ids"][0].tolist()
            tt=tok.encode(tgt,add_special_tokens=False)
            if len(p)+len(tt)+1>512 or len(tt)+1<5 or sp.intersection(tt) or U.normalize("NFC",tok.decode(tt,skip_special_tokens=False,clean_up_tokenization_spaces=False)).strip()!=U.normalize("NFC",tgt).strip():rej[(split,"tokenization_or_length")]+=1;continue
            if not unique((z,m,e)):rej[(split,"selected_duplicate")]+=1;continue
            row={"id":"ALT-"+i+"-"+d,"article":ar,"direction":d,"input_ids":p+tt+[EOS],"response_start":len(p),"source":src,"target":tgt,"english_pivot":e,"original_id":i,"original_url":arts[split][ar],"official_split":split,"teacher":"NICT_ALT_HUMAN_PARALLEL_REFERENCE","license":"CC-BY-4.0","semantic_status":"CANDIDATE_ONLY"}
            valid_tokens(row,512);selected.append(row);cnt[d]+=1
            if cnt["zh-my"]==cnt["my-zh"]==quota:break
        need(cnt=={"zh-my":quota,"my-zh":quota},"candidate count "+split+str(cnt));outrows[split]=selected
        print("ALT",split,dict(cnt),flush=True)
    need(not ({r["article"] for r in outrows["train"]}&{r["article"] for r in outrows["dev"]}),"article isolation")
    out.mkdir(mode=0o700,exist_ok=False)
    for s,rr in outrows.items():write(out/(s+"-candidates.jsonl"),rr)
    (out/"NICT-ALT-README.txt").write_text(readme,encoding="utf-8")
    report={"status":"ALT_LICENSE_DOCUMENTED_CANDIDATES_ONLY_SEMANTIC_REVIEW_HOLD","source":"NICT ALT Parallel Corpus 20191206","official_page":"https://www2.nict.go.jp/astrec-att/member/mutiyama/ALT/index.html","license":"CC BY 4.0 (translated texts); original English Wikinews CC BY 2.5 as documented by NICT","license_url":"https://creativecommons.org/licenses/by/4.0/","source_pins":PINS,"base_model_license":"Apache-2.0 https://huggingface.co/tencent/Hy-MT3-30B-A3B/blob/main/LICENSE.txt","counts":{s:dict(C.Counter(r["direction"] for r in rr)) for s,rr in outrows.items()},"protected_exact_near_guard":"FLORES pinned source/reference + all ALT official test and all ALT official dev excluded from train; selected zh/my/en normalized exact and character trigram >=0.80 disjoint; no guarantee of pretraining decontamination","filters":[{"split":s,"reason":r,"rows":n} for (s,r),n in sorted(rej.items())],"files":{p.name:{"sha256":sha(p),"bytes":p.stat().st_size} for p in out.iterdir()},"limitations":"News only; source and target both translated from English, may have semantic errors. Numeral screening conservatively excludes valid written-number alternatives. No external teacher outputs, no new teacher API, no training admission. Dev pool can include previously evaluated development data, not protected final evaluation."}
    save(out/"candidate-manifest.json",report);print(json.dumps(report,ensure_ascii=False),flush=True);print("ALT_MANIFEST_SHA",sha(out/"candidate-manifest.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",required=True);p.add_argument("--output",required=True);main(p.parse_args())
