"""Parse and check actual native-source-host packed Engram evidence."""
import hashlib,json,pathlib,re,sys
def run(d):
 p=d/'packed-stdout.log';q=d/'packed-stderr.log'
 assert hashlib.sha256(p.read_bytes()).hexdigest()=='3bb4aecb8069e84e9530f38b38644b324adede6b1a636e01984bbc7be5c6707d'
 assert hashlib.sha256(q.read_bytes()).hexdigest()=='e18ca2e97da3bfbf0e592342c5fc838dcf9eb1f9411ae10cd6f402a72a0398de'
 lines=p.read_text().splitlines();load=[]
 while lines and lines[0].startswith('LOAD '):
  s=lines.pop(0);assert re.fullmatch(r'LOAD \d+ \d+(?:\.\d+)?',s);load.append(int(s.split()[1]))
 assert load==[0,8,16,24,32,40,47]
 x=json.loads('\n'.join(lines))
 assert x['status']=='ACTUAL_PACKED_ENGRAM_GRADIENT_WITNESS'
 assert x['fit_groups']==110 and x['technical_training_groups']==2
 assert x['params']==3164161 and x['asset_bytes']=={'table_fp16':5242880,'projection_and_gate_f32':2170884}
 assert x['evaluation_rows_consumed']==x['new_free_generation_requests']==0
 assert all(r['initial_logits_bit_identity'] and r['off_no_lookup'] and r['enabled_lookup'] and r['candidate_residual_norm']>0 for r in x['identity'])
 assert [(r['supported_response_prediction_positions'],r['response_tokens']) for r in x['identity']]==[(1,24),(185,190)]
 a,b=x['steps']
 assert a['grads']['g']>0 and a['changed']['g'] and a['grads']['table.weight']==0 and not a['changed']['table.weight']
 assert all(b['grads'][k]>0 and b['changed'][k] for k in ('table.weight','key.weight','value.weight','query.weight'))
 assert x['frozen_buffer_versions_unchanged'] and x['no_memory_control_after_update']
 assert x['memory']['peak_reserved_mib']<=15000
 assert x['native_runtime']==x['model_quality']=='NOT_RUN'
 return x
if __name__=='__main__':print(json.dumps(run(pathlib.Path(sys.argv[1])),indent=2,ensure_ascii=False,sort_keys=True))
