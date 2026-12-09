"""Source-host only: aggregate already captured layer observations, never run a model."""
import collections as C, hashlib, json, math, pathlib as P, statistics as S, sys
ROOT=P.Path.home()/'.cache/mt-pruning'
PIN='a88b3f2093396e3ada03857f29f52e26fd62cf9ae05defe05a4a48829803e50d'
def calculate(rows):
    assert len(rows)==29184
    by=C.defaultdict(list)
    for x in rows:
        l=x['layer'];assert 0<=l<48
        v=x['l_out_teacher_rel'];assert math.isfinite(v) and v>=0
        by[x['direction'],x['phase'],x['model'],x['id'],l].append(v)
    ag=C.defaultdict(dict)
    for (d,p,m,i,l),v in by.items():ag[d,p,l,m][i]=S.mean(v)
    out=[]
    for l in range(48):
        metrics={}
        for d in ('zh-my','my-zh'):
            for p in ('prefill','decode'):
                a=ag[d,p,l,'fusion'];b=ag[d,p,l,'base']
                assert len(a)==len(b)==6 and set(a)==set(b)
                metrics[d+'/'+p]={'sources':len(a),'fusion_teacher_relative':S.mean(a.values()),'base_teacher_relative':S.mean(b.values()),'fusion_minus_base':S.mean(a[i]-b[i] for i in a)}
        out.append({'layer':l,'metrics':metrics})
    return out
def main():
    f=ROOT/'r32-capability-recovery-v2/whole-model-wave-v1/layers.json'
    raw=f.read_bytes();assert hashlib.sha256(raw).hexdigest()==PIN
    out={'status':'ACTUAL_HISTORICAL_LAYER_REAGGREGATION_NOT_NEW_FIT_CAL','source_sha256':PIN,'rows':29184,'layers':calculate(json.loads(raw)),'limitations':'Historical exposed cohorts only; descriptive teacher-relative differences, not same-state causal layer attribution; base and Fusion differ in pruning/precision. No new teacher calls, data or held selection. No individual source text or vectors emitted.'}
    P.Path(sys.argv[1]).write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
