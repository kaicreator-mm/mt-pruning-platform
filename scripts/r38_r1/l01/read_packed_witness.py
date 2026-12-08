"""Validate the original packed-model stdout, retain raw and parsed separately."""
import hashlib,json,pathlib,re,sys
def parse(raw):
    lines=raw.decode().splitlines()
    if not lines or not lines[0].startswith('LOAD '):raise ValueError('missing model-load witness')
    prefix=[]
    while lines and lines[0].startswith('LOAD '):
        line=lines.pop(0)
        if not re.fullmatch(r'LOAD \d+ \d+(?:\.\d+)?',line):raise ValueError('unexpected load record')
        prefix.append(int(line.split()[1]))
    if prefix!=[0,8,16,24,32,40,47]:raise ValueError('incomplete model load')
    x=json.loads('\n'.join(lines))
    assert x['status']=='ACTUAL_PACKED_MODEL_FIXED_LOOP_GRADIENT_WITNESS_PASS_NATIVE_PENDING'
    assert x['fit_groups']==2 and x['max_fit_sequence']==253
    assert {r['direction'] for r in x['identity']}=={'my-zh','zh-my'}
    assert all(r['packed_logits_bit_identity'] and r['disabled_extra_visits']==0 and r['train_enabled_extra_visits']==1 and r['candidate_delta_norm']>0 for r in x['identity'])
    assert x['steps'][0]['grads']['g']>0 and x['steps'][0]['grads']['A']==x['steps'][0]['grads']['B']==0
    assert x['steps'][1]['grads']['A']>0 and x['steps'][1]['grads']['B']>0 and x['steps'][1]['changed']['A'] and x['steps'][1]['changed']['B']
    assert x['frozen_buffer_versions_unchanged'] and x['memory']['peak_reserved_mib']<=15000 and x['new_free_generation_requests']==0
    assert x['native_kv_and_native_logits']=='NOT_RUN' and x['model_quality']=='NOT_RUN'
    return x
if __name__=='__main__':
    p=pathlib.Path(sys.argv[1]);raw=p.read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='846620b9032a15329f9ca6733b8ab01690e4dc448001fee52408fbf06733f71a'
    print(json.dumps(parse(raw),sort_keys=True,ensure_ascii=False,indent=2))
