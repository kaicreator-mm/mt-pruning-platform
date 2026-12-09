"""Reindex immutable historical aggregate evidence; no new fit/cal data or inference."""
import hashlib,json,pathlib as P,sys
def make(root):
    names=['r34/wave02-functional-evidence.json','r34/a03-hy-mt3-architecture.md','r34/wave03-task-and-cost-evidence.json','r33/wave24-la2-directional-signal-audit.md','r33/wave19-full-block-loop-native-terminal.md']
    raw={n:(root/n).read_bytes() for n in names}
    f=json.loads(raw[names[0]]);st=f['directional_route_stability']
    route={p:{r['layer']:r for r in v['layers']} for p,v in st.items()}
    assert all(set(v)==set(range(1,48)) for v in route.values())
    out=[]
    for l in range(48):
        band='L00' if l==0 else 'L01-15' if l<=15 else 'L16-31' if l<=31 else 'L32-47'
        out.append({'layer':l,'geometry':'dense' if l==0 else 'moe64_top8_shared','historical_route_associations':{p:v[l] for p,v in route.items()} if l else {},'historical_same_state_oracle':f['same_state_oracle'].get(str(l)),'teacher_relative_layer_metric':'PENDING_SOURCE_HOST_REAGGREGATION','teacher_relative_band_context':{d+'/'+p:f['bands'][d+'/'+p+'/'+band] for d in ('zh-my','my-zh') for p in ('prefill','decode')},'band_context_not_layer_measurement':True,'causal_language_function':'UNKNOWN','new_admitted_fit_cal_observations':0})
    return {'status':'ACTUAL_HISTORICAL_EVIDENCE_INDEX_PARTIAL','source_hashes':{n:hashlib.sha256(b).hexdigest() for n,b in raw.items()},'layers':out,'historical_layer_rows':f['whole_rows'],'historical_route_layer_count':47,'historical_same_state_oracle_layers':sorted(int(x) for x in f['same_state_oracle']),'candidate_hypotheses':{'loop':[{'window':[15,16,17,18],'structure':'contiguous','why':'legacy actual fixed two-visit baseline with known mixed direction and prior negative quality'},{'window':[3],'structure':'local_repeat','why':'early same-state oracle signal indicates a distinct region worth fit-only testing, not recurrence benefit'},{'window':[30,31,32,33],'structure':'contiguous','why':'late-middle oracle evidence at L30 and L33 suggests comparison of distinct state region, not proven window'}],'engram':[{'layout':[4],'why':'early Myanmar lexical/segmentation hypothesis, no causal ownership claim'},{'layout':[15],'why':'legacy actual local trained memory bridge'},{'layout':[4,15],'why':'early+mid equal total table budget hypothesis'}],'selection_status':'HYPOTHESES_ONLY_NOT_ADMITTED_OR_RANKED_BY_HELD_OUTPUTS; final shortlist before L01/N04 requires lawful fit/cal and exact A01 gate'},'historical_limits':f['limits'],'new_teacher_calls':0,'new_model_requests':0,'new_training_updates':0,'new_fit_cal_groups':0}
if __name__=='__main__':P.Path(sys.argv[2]).write_text(json.dumps(make(P.Path(sys.argv[1])),indent=2)+'\n')
