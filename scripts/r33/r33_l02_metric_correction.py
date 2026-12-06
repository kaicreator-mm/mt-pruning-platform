"""Recompute L02 metrics from immutable actual results; never regenerate output."""
import pathlib as P,json,hashlib,collections,sys
from sacrebleu.metrics import CHRF
R=P.Path.home()/'.cache/mt-pruning';O=R/'r33-evidence-v1/l02-fixed-loop-v1'
PIN='b15299f0e514f7a9050026bc6e5d6f0caf31a6cdf9e969700b0276c341fcfbbd'
ARMS=('k8_once','k4_once','k4_loop_l18')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def corpus(m,hyps,refs):
    assert len(hyps)==len(refs)==8
    return m.corpus_score(hyps,[refs]).score
def main():
    p=O/'result.json';assert sha(p)==PIN
    r=json.loads(p.read_text());assert len(r['files'])==57 and all(sha(O/f)==h for f,h in r['files'].items())
    assert len(r['rows'])==16 and len({x['group'] for x in r['rows']})==16 and collections.Counter(x['direction'] for x in r['rows'])=={'zh-my':8,'my-zh':8}
    m=CHRF(word_order=2);summary={}
    for d in ('zh-my','my-zh'):
        rows=[x for x in r['rows'] if x['direction']==d];refs=[x['reference'] for x in rows];summary[d]={}
        for a in ARMS:
            v=[x['arms'][a] for x in rows];hyps=[x['text'] for x in v];s=[m.sentence_score(h,[ref]).score for h,ref in zip(hyps,refs)]
            assert all(abs(x-y['sentence_chrf'])<1e-8 for x,y in zip(s,v))
            bad=m.corpus_score(hyps,[[ref] for ref in refs]).score
            assert abs(bad-r['summary'][d]['arms'][a]['chrf'])<1e-8 and abs(bad-s[0])<1e-8
            summary[d][a]=dict(corpus_chrf=corpus(m,hyps,refs),mean_sentence_chrf=sum(s)/8,legacy_invalid_chrf=bad,source_count=8,decode_tok_s=r['summary'][d]['arms'][a]['decode_tok_s'],prefill_ms=r['summary'][d]['arms'][a]['prefill_ms'],finish_length=sum(x['finish']=='length' for x in v))
    out=dict(status='ACTUAL_L02_FULL_CORPUS_METRIC_CORRECTION',source_sha256=PIN,verified_raw_files=57,summary=summary,limits='No new inference. chrF corpus reference streams corrected, original result preserved; sentence scores and prior sentence bootstrap not affected.')
    with (O/'metric-correction.json').open('x') as f:json.dump(out,f,indent=2,sort_keys=True)
    print('RESULT',sha(O/'metric-correction.json'),json.dumps(out),flush=True)
if __name__=='__main__':main()
