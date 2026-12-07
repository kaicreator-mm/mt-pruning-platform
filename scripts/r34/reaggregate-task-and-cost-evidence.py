"""R34 B04 task-linked reaggregation and B05 analytical byte-cost model. Read only; no training or model forward."""
import json,hashlib,pathlib as P,collections as C,math
R=P.Path.home()/'.cache/mt-pruning';D=R/'r32-capability-recovery-v2';W=R/'r33-evidence-v1'
pins={}
def load(p):
    b=p.read_bytes();pins[str(p.relative_to(R))]=hashlib.sha256(b).hexdigest();return json.loads(b)
def main():
    i31=load(D/'i31-myanmar-digit-pair-v1/result.json')
    i33=load(D/'i33-speech-act-transfer-v1/result.json')
    i52=load(D/'i52-neural-gap-v1/result.json')
    i56=load(D/'i56-primary-transfer-v1/paired-result.json')
    i57=load(D/'i57-primary-retention-v1/result.json')
    e02=load(W/'e02-common-gap-v1/e02-baseline-fact-review.json')
    ep=load(W/'e02-common-gap-v1/paired-result.json')
    n02=load(W/'wave02/n02.json')
    assert e02['paired_sha256']==pins['r33-evidence-v1/e02-common-gap-v1/paired-result.json']
    assert len(i31['rows'])==12 and len(i33['rows'])==6 and len(i52['rows'])==len(i56['rows'])==32 and len(i57['rows'])==20 and len(e02['rows'])==32
    assert len({x['id'] for x in i52['rows']})==32
    old={x['id']:x for x in i52['rows']}
    for x in i56['rows']:
        y=old[x['id']]
        assert all(x[k]==y[k] for k in ('source','direction','fusion','teacher','reference'))
    # Recompute text identity; not semantic correctness. No comparison across nonidentical source IDs.
    speech={}
    for x in i33['rows']:
        a=speech.setdefault(x['contrast_role'],{'pairs':0,'fusion_same_text':0,'teacher_same_text':0})
        a['pairs']+=1
        for m in ('fusion','teacher'):
            a[m+'_same_text']+=int(x['arms'][m]['original']['text']==x['arms'][m]['contrast']['text'])
    digits={'pairs':12,'token_exact':sum(bool(x['token_exact']) for x in i31['rows']),'same_text':sum(x['arms']['normalized']['text']==x['arms']['original']['text'] for x in i31['rows'])}
    verdicts={}
    for x in e02['rows']:
        assert x['fusion'] in 'PFH' and x['primary_fusion'] in 'PFH'
        for k in (x['direction'],x['direction']+'/'+x['category']):
            a=verdicts.setdefault(k,{'n':0,'transition':{}})
            a['n']+=1;t=x['fusion']+'>'+x['primary_fusion'];a['transition'][t]=a['transition'].get(t,0)+1
    # Measure how different model outputs are on the same historical fixed panels.
    change={}
    for d in ('zh-my','my-zh'):
        q=[x for x in i56['rows'] if x['direction']==d];assert len(q)==16
        change[d]={'n':len(q),'fusion_pf_same_text':sum(x['fusion']==x['primary_fusion'] for x in q),'teacher_fusion_same_text':sum(x['teacher']==x['fusion'] for x in q),'teacher_pf_same_text':sum(x['teacher']==x['primary_fusion'] for x in q),'chrF':i56['scores'][d]}
    # Count source overlap explicitly; no sum of overlapping evidence as independent samples.
    cohorts={'i31':set(x['id'] for x in i31['rows']),'i33':set(x['id'] for x in i33['rows']),'i52':set(x['id'] for x in i52['rows']),'i56':set(x['id'] for x in i56['rows']),'i57':set(x['id'] for x in i57['rows']),'e02':set(x['id'] for x in e02['rows'])}
    overlap={a+'/'+b:len(x&y) for i,(a,x) in enumerate(cohorts.items()) for b,y in list(cohorts.items())[i+1:]}
    # Exact A03 stored geometry, not new models. Each ordinary MoE block attention+shared+router+expert+norm.
    # 24 Q4_K down layers and 23 Q6_K down layers. Q4_K/Q6_K per 256 elements 144/210 bytes.
    assert 47*64*2048*768*3==14193524736
    attn=2048*(4096+512+512)+4096*2048
    shared=3*2048*768
    norm=(2*2048+2*128)*4
    per_expert=lambda down: (2*2048*768//256*144+2048*768//256*down)+(2048+1)*4
    assert per_expert(144)==2662404 and per_expert(210)==3067908
    block=lambda down:64*per_expert(down)+2*(attn+shared)+norm
    payload=11288874752
    assert 24*64*per_expert(144)+23*64*per_expert(210)==8605413120
    assert 48*attn*2==1811939328 and 47*shared*2==443547648
    # Hypothetical savings only; no physical pruning or re-quantization performed.
    costs={'fusion_payload_bytes':payload,'fusion_file_bytes':11294002976,'per_moe_block_payload_bytes':{'q4_down':block(144),'q6_down':block(210)},'physical_block_share_savings_1':{'q4_down':block(144),'q6_down':block(210)},'physical_block_share_savings_4_range':[4*block(144),4*block(210)],'logical_kv_per_token_bytes':2048,'kv_48_logical_ctx2048_bytes':48*2048*2048,'kv_extra4_logical_ctx2048_bytes':4*2048*2048,'routed_visits_47x8':376,'routed_visits_extra4x8':32,'expert_ffn_width_768_to_640_ideal_unaligned_saving_bytes':8580759552//6,'expert_ffn_width_768_to_640_existing_down_quant_row_aligned':640%256==0,'expert_ffn_width_768_to_512_geometry_saving_bytes':8580759552//3,'expert_ffn_width_768_to_512_existing_down_quant_row_aligned':512%256==0,'expert_width_note':'640 is NOT aligned to current Q4_K/Q6_K down rows (256-element block); ideal saving is not a valid current GGUF layout. 512 aligned arithmetic only, loader/quality untested; no router change or candidate admission.','attention_f16_to_q8_0_hypothetical_saving_bytes':attn*48*(2*32-34)//32,'dense_shared_f16_to_q8_0_hypothetical_saving_bytes':(42467328+221773824)*(2*32-34)//32,'memory_break_even_per_removed_block_bytes':[block(144),block(210)],'memory_break_even_note':'Net payload saving subtract all learned memory, lookup index, adapters and runtime persistent data; KV and traffic separate; not a proposed expert count change.'}
    print(json.dumps({'status':'ACTUAL_STORED_TASK_EVIDENCE_AND_ANALYTICAL_COSTS','pins':pins,'cohort_sizes':{k:len(v) for k,v in cohorts.items()},'overlap_by_source_id':overlap,'speech_act_text_identity':speech,'digits_text_identity':digits,'e02_named_fact_transitions':verdicts,'i56_text_identity':change,'n02':{'stats':n02['stats'],'screen_gate':n02['screen_gate'],'total_entries':n02['total_entries'],'eligible_entries':n02['eligible_entries']},'cost_model':costs,'limits':'Text identity not semantic labels. E02 uses prior scoped builder verdicts, not new independent adjudication. Source IDs overlap is not full near-duplicate test. Cost estimates are geometry arithmetic, not new execution or quality. No new inference.'},sort_keys=True,allow_nan=False))
if __name__=='__main__':main()
