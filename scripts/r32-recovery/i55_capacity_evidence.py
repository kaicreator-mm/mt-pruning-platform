"""I55: exact-request, historical common-panel capacity and scale-training comparison.
No inference, training, candidate construction or selection on native200.
"""
import pathlib as P, json, hashlib, collections, random, statistics, sys
R=P.Path.home()/'.cache/mt-pruning';D=R/'r32-capability-recovery-v2';O=D/'i55-capacity-evidence-v1'
PANEL='r31-k64-small-v1/flores-zhmy200.json'
# Path, arm, exact result digest, model digest. No RP decode variants.
ARMS={
 'fusion':('r32-anchor-fusion-native200-v1','fusion','4d811e9d39d701db5ecb786b6ac545a398ae12459262f255a110eba10086ef74','a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170'),
 'robust64_q4':('r30-wide-fd600-v1','K64_base_q4','1ab698faf34b089aed3358c3eb25fa211a3c5bf6ab9c1b386a32b61fc52e5ef7','b0bcd20f43f76cf4a7a54cc55148413f4962c001508d2209e6d4968409ac4731'),
 'primary64_q4':('r31-zhmy-primary-compare-v1','K64_primary_Q4','4394c12d3ef2cbd021b5bd5a8e5425bb3f42ba545b73a92d47503cd7815660f7','e0ff7d1b38aefeb0a16d4bf4864508ff59811059cc9730b0287411cfd261e959'),
 'early64_q4':('r31-early64-native200-v1','K64_early_hybrid_Q4','86d89653eccec1dfdf0724c8fa8a104937b9450898c1a6ab4fe9f44f72fc222c','7550f29d17a0e77d3f36fe4dcb9ce7d1501d607607f0f345eb25326b392b8c6a'),
 'robust64_mp':('r31-risk-s250-native200-v1','K64_base_MP','ae13818d3c5b1c045fba41b4a7a19e8bf84130dd944e245517b4d7d55e610605','de1f3feca6881f5f62c4ede923f8129ca234db7fc2dc1daa5cbe495cf82f599d'),
 's214_mp':('r31-zhmy-primary-compare-v1','K64_s214_MP','4394c12d3ef2cbd021b5bd5a8e5425bb3f42ba545b73a92d47503cd7815660f7','e91e7a14c92647b2d05e0c36c4f334988487cfcc7bd5121265ea177236c13956'),
 's250_mp':('r31-risk-s250-native200-v1','K64_wave01_s250_MP','ae13818d3c5b1c045fba41b4a7a19e8bf84130dd944e245517b4d7d55e610605','b4f307f1307a859a220ae15ffd727a8595cf74ff7a20d07a57bab6ddc2ac0667'),
 'three64_mp':('r32-i20-three-layer-native200-v1','three','eeb3628c69dd2261bdcf1b5d5c551e9d78a1dc81a98c3e9df34ca4679d9ea176','45bebc988d1918a99aa78d8ae9b9be50b52411d48c942673d648717e7f1f685e'),
 'swap96_q4':('r30-wide-fd600-v1','K96_swap8_q4','1ab698faf34b089aed3358c3eb25fa211a3c5bf6ab9c1b386a32b61fc52e5ef7','adfbede85ca07d13646a5abd835c8974e73a12e23ad07287bec3d3bcc053290d'),
 'distill96_mp':('r30-k96-fd600','K96_distill_s212_mp','c39bb94ceb319da66d4c007b16225575e8d7eb7224cbc5ecf6c0806ef8806950','1ecf7a1853a8c08e16a9aa215a512d09d8782cb24a62977d5b92bc0bbf2d6d19'),
 'teacher128_q4':('r30-wide-fd600-v1','K128q4','1ab698faf34b089aed3358c3eb25fa211a3c5bf6ab9c1b386a32b61fc52e5ef7','5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619')
}
CONTRASTS=[('primary64_q4','robust64_q4'),('early64_q4','primary64_q4'),('robust64_mp','robust64_q4'),('s214_mp','robust64_mp'),('s250_mp','robust64_mp'),('fusion','s214_mp'),('three64_mp','fusion'),('swap96_q4','robust64_q4'),('distill96_mp','fusion'),('teacher128_q4','swap96_q4')]
def sha(b):return hashlib.sha256(b).hexdigest()
def read(p,h=None):
 b=p.read_bytes()
 if h:assert sha(b)==h,p
 return json.loads(b)
def verify_request(a,b):
 assert a==b,'mismatched serialized generation request'
def paired(a,b,seed=127,n=4000):
 assert len(a)==len(b)>0
 ds=[x-y for x,y in zip(a,b)]
 rng=random.Random(seed);m=len(ds)
 draws=sorted(sum(ds[rng.randrange(m)] for _ in range(m))/m for _ in range(n))
 return dict(mean=statistics.mean(ds),ci95=[draws[int(.025*n)],draws[int(.975*n)]],wins=sum(x>1e-9 for x in ds),losses=sum(x< -1e-9 for x in ds),ties=sum(abs(x)<=1e-9 for x in ds))
def main():
 from sacrebleu.metrics import CHRF
 metric=CHRF(word_order=2)
 panel=read(R/PANEL,'2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63')['rows'];by={r['id']:r for r in panel};assert len(by)==200 and collections.Counter(r['direction'] for r in panel)=={'zh-my':100,'my-zh':100}
 files={};pins={};reqs={};outputs={};metrics={}
 for key,(run,arm,receipt,model) in ARMS.items():
  root=R/run;result=read(root/'result.json',receipt);m=result['metrics'][arm];assert m['model_sha256']==model
  pins[str((root/'result.json').relative_to(R))]=receipt
  j=root/arm/'runs.jsonl';b=j.read_bytes();assert sha(b)==m['journal_sha256'];pins[str(j.relative_to(R))]=sha(b)
  out={}
  for line in b.splitlines():
   r=json.loads(line);i=r['id']
   if i not in by or r['repeat']:continue
   assert i not in out and r['model_sha256']==model and r['direction']==by[i]['direction']
   f=j.parent/r['request_directory']
   for n,k in [('request.json','request_sha256'),('response.json','response_sha256'),('server.log','server_log_sha256')]:
    p=f/n;assert sha(p.read_bytes())==r[k],p;files[str(p.relative_to(R))]=r[k]
   a=read(f/'request.json');b=read(f/'response.json')
   assert a['prompt']==by[i]['prompt_ids'] and a['temperature']==0 and a['top_k']==1
   if i in reqs:verify_request(a,reqs[i])
   else:reqs[i]=a
   assert b['tokens']==r['raw_tokens'] and b['content'].strip()==r['text'].strip()
   out[i]=dict(text=r['text'],finish=r['finish'],score=metric.sentence_score(r['text'],[by[i]['reference']]).score)
  assert set(out)==set(by)
  outputs[key]=out;metrics[key]={k:m[k] for k in ('model_bytes','model_sha256','decode_tok_s','vram_peak_mib','unique','server_profile')}
 assert len(files)==len(ARMS)*200*3
 directions={}
 for d in ('zh-my','my-zh'):
  ids=[r['id'] for r in panel if r['direction']==d];refs=[by[i]['reference'] for i in ids]
  stats={}
  for k,out in outputs.items():
   stats[k]=dict(chrf_pp=metric.corpus_score([out[i]['text'] for i in ids],[refs]).score,length=sum(out[i]['finish']!='eos' for i in ids),vs_fusion=paired([out[i]['score'] for i in ids],[outputs['fusion'][i]['score'] for i in ids]))
  contrasts={a+'__vs__'+b:dict(corpus_delta=stats[a]['chrf_pp']-stats[b]['chrf_pp'],**paired([outputs[a][i]['score'] for i in ids],[outputs[b][i]['score'] for i in ids])) for a,b in CONTRASTS}
  # Reference-conditioned opportunity screen ONLY. No routing or selection from native data.
  gap=[i for i in ids if outputs['teacher128_q4'][i]['score']-outputs['fusion'][i]['score']>=10]
  cov={k:sum(outputs[k][i]['score']-outputs['fusion'][i]['score']>=10 for i in gap) for k in outputs}
  directions[d]=dict(scores=stats,contrasts=contrasts,teacher_gap10_count=len(gap),gap10_recovered_count=cov)
 result=dict(status='ACTUAL_HISTORICAL_COMMON_PANEL_READBACK_NOT_NEW_EVAL',panel_sha256=sha((R/PANEL).read_bytes()),arms=ARMS,pins=pins,files=files,metrics=metrics,directions=directions,rows=[dict(id=i,direction=by[i]['direction'],scores={k:o[i]['score'] for k,o in outputs.items()},finishes={k:o[i]['finish'] for k,o in outputs.items()}) for i in by],limits='Exposed native200 historical development comparison only; no new inference, labels, mask selection or training. Identical request dictionaries do not equal same runtime, quantization, mask or training. Paired sentence bootstrap descriptive; no correction for multiple comparisons, no semantic or independent admission. Speed from original cohorts, not controlled latency benchmark. Gap10 is reference-conditioned metric, not source-grounded correctness.')
 O.mkdir(mode=0o700);p=O/'result.json'
 with p.open('x') as f:json.dump(result,f,ensure_ascii=False,sort_keys=True,allow_nan=False)
 print('RESULT',sha(p.read_bytes()),len(files));print(json.dumps(directions))
if __name__=='__main__':main()
