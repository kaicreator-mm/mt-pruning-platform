"""Owner-approved bounded FP16 reclaim. Run only under existing shared CPU lease.
No directory deletion, no checkpoint/Q4/data deletion. Fail closed on identity checks.
"""
import hashlib,json,os,pathlib as P,stat,subprocess,time,shutil
R=P.Path.home()/'.cache/mt-pruning';D=R/'r32-capability-recovery-v2';O=D/'artifact-reclaim-i64-v1'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def pin(n,h):
 p=R/n
 assert p.is_file() and sha(p)==h,n
 print('PIN',n,h,flush=True)
def rd(n):return json.loads((R/n).read_text())
def ident(p):
 s=p.lstat()
 assert stat.S_ISREG(s.st_mode) and s.st_nlink==1 and p.resolve()==p,p
 return (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_blocks)
def verify_candidate(n,size,h=None):
 p=R/n;s=ident(p);assert s[2]==size,n
 actual=sha(p);assert h is None or h==actual,n
 assert s==ident(p),n
 print('VERIFIED',n,s[2],actual,flush=True)
 return dict(path=n,bytes=s[2],allocated_bytes=s[4]*512,sha256=actual,identity=list(s))
def check_idle(n):
 p=R/n
 res=subprocess.run(['lsof','-t','--',str(p)],capture_output=True,text=True,timeout=30)
 assert res.returncode in (0,1) and not res.stdout.strip(),(n,res.returncode,res.stdout)
def reclaim(label,items):
 assert items and all(tuple(x['identity'])==ident(R/x['path']) for x in items)
 for x in items:check_idle(x['path'])
 before=shutil.disk_usage(R).free
 # Persist manifest before any deletion; append each success separately.
 with (O/(label+'-verified.json')).open('x') as f:json.dump(dict(items=items,filesystem_free_before=before),f,indent=2);f.flush();os.fsync(f.fileno())
 with (O/(label+'-removed.jsonl')).open('x') as f:
  for x in items:
   p=R/x['path'];assert tuple(x['identity'])==ident(p);check_idle(x['path'])
   p.unlink();assert not p.exists();f.write(json.dumps(x,sort_keys=True)+'\n');f.flush();os.fsync(f.fileno());print('REMOVED',x['path'],x['allocated_bytes'],flush=True)
 after=shutil.disk_usage(R).free
 result=dict(group=label,files=len(items),allocated_bytes=sum(x['allocated_bytes'] for x in items),filesystem_free_before=before,filesystem_free_after=after,filesystem_free_delta=after-before)
 with (O/(label+'-result.json')).open('x') as f:json.dump(result,f,sort_keys=True);f.flush();os.fsync(f.fileno())
 print('GROUP_RESULT',json.dumps(result),flush=True)
def main():
 lease=json.loads((P.Path.home()/'.cache/v100-shared-lease/lease.json').read_text())
 assert lease['project']=='mt-pruning-platform' and lease['batch']==lease['unit']=='r32-reclaim-i64-v1' and lease['kind']=='cpu'
 assert '/r32-reclaim-i64-v1.service' in P.Path('/proc/self/cgroup').read_text()
 assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip()
 # I64 must have reached paired output; no reliance on idle GPU alone.
 i64=D/'i64-stored-direct-v1';pair=json.loads((i64/'paired-result.json').read_text())
 assert pair['status']=='ACTUAL_I64_FIXED40_PENDING_SEMANTIC_GATE' and len(pair['rows'])==40
 for n in ('r30-fast-teacher-v1/k128-q4_k_m.gguf','r32-capability-recovery-v2/anchor-fusion-v1/k64-q4mp.gguf','r32-capability-recovery-v2/i56-primary-transfer-v1/primary_fusion.gguf','r32-capability-recovery-v2/i59-primary-direct-v1/k64-q4mp.gguf','r32-capability-recovery-v2/i64-stored-direct-v1/k64-q4mp.gguf','r32-capability-recovery-v2/i64-stored-direct-v1/step-000018.pt'):
  assert (R/n).is_file() and (R/n).stat().st_size>0,n
 O.mkdir(mode=0o700)
 pin('gguf-r20-r1/k128-f16.gguf','c0f31f9243f2be7c67971b3195606bbb5ed4fa9ceb035add2520480b67f38e5b')
 assert sha(P.Path('/home/cc/mt-pruning-r25-pilot/docs/research/r20-p13-direct-gguf-slice.py'))=='7ad4ad5049c0112f96f8984b57547254c4974dab29e1739fe27d5530b2ec176f'
 for n,h in [
 ('r28-mask-design/out/mask-swap8-96.json','276edf4fcc6287251161b55776fcebcf512e835d924a38b2188d782c54dc7aa4'),
 ('r31-k64-small-v1/mask-primary-K64-v2.json','0a819154c0306d3208220f05d8334d706cf99797964e014706a37c179207aefc'),
 ('r31-k64-output-sensitive-v1/early-hybrid64/mask.json','27ec7d6c7c623f2608779eca21a4b758da0314a2f97b5a3a5ddc62b08379d4f2'),
 ('r28-mask-design/r28-build-and-quantize.sh','fcc9520b4148c3ec30bd7ae63863c34b39d15e631f592efecd0c1899d915f7f9'),
 ('r31-k64-small-v1/build-primary.py','8f5b85f8e194c5fd35d3c56fe578c7ecfd12ee6b44940c9e97a6da4a7ba0cf48'),
 ('r31-k64-output-sensitive-v1/build-early64-v1.py','626c68e39129e7f9875e5e38ece5aa396e052ac0972fe2a5aa4bfdf5946e5478'),
 ('r28-candidates/swap8-96-q4_k_m.gguf','adfbede85ca07d13646a5abd835c8974e73a12e23ad07287bec3d3bcc053290d'),
 ('r31-k64-small-v1/primary-k64/k64-q4_k_m.gguf','e0ff7d1b38aefeb0a16d4bf4864508ff59811059cc9730b0287411cfd261e959'),
 ('r31-k64-output-sensitive-v1/early-hybrid64/k64-q4_k_m.gguf','7550f29d17a0e77d3f36fe4dcb9ce7d1501d607607f0f345eb25326b392b8c6a'),
 ('r30-distill-v3/runs/r30-r31-scale-wave01-risk-v1/step-000250.pt','1acb5bc985e0717521b66e2b42b0e2d50587a363c6df5b806f779bbca51c78e9'),
 ('r30-distill-v3/delivery/r30-r31-scale-wave01-risk-v1-s250/k64-q4mp.gguf','b4f307f1307a859a220ae15ffd727a8595cf74ff7a20d07a57bab6ddc2ac0667')]:pin(n,h)
 rec=rd('r30-distill-v3/delivery/r30-r31-scale-wave01-risk-v1-s250/q4mp-receipt.json')
 assert rec['status']=='COMPLETE_MIXED_PRECISION_EXPORT_RESEARCH' and rec['verify']=='PASS_MIXED_PRECISION_PROVENANCE'
 prefix='r31-scale-training-v1/risk-frozen-v1/interrupted-export-20261205T005714/'
 p0=[(prefix+'k64-f16.gguf',15220372000,None),(prefix+'patches.bin',2340421632,None),
 ('r28-candidates/swap8-96-f16.gguf',45953803936,'bc5291e2380ef097bda3502b822e423e1036c2d608e51b7852c0a28b71851a19'),
 ('r31-k64-small-v1/primary-k64/k64-f16.gguf',31747952416,'a7361518ea1f4ec06753079763323b25d79074e52abdc80e085c8b7d583fbe07'),
 ('r31-k64-output-sensitive-v1/early-hybrid64/k64-f16.gguf',31747952416,'17e705274f62fa03cdd0ad8709325b6b373b7fde49875f258134871278c77bd2')]
 for n in ('r28-candidates/swap8-96-f16-build-receipt.json','r31-k64-small-v1/primary-k64/f16-receipt.json','r31-k64-output-sensitive-v1/early-hybrid64/f16-receipt.json'):assert rd(n)['status']=='BYTE_SLICE_VERIFIED_NOT_RUNTIME_QUALIFIED'
 reclaim('p0',[verify_candidate(*x) for x in p0])
 # P1: verify retained source/mask/recipes/adapter and Q4 for every merged artifact.
 for n,h in [
 ('r28-mask-design/out/mask-robust64.json','b215a0d2c00c75416999dbaf61d3dfb1af5a85bebd01d534c3ec550e3f2188c3'),
 ('r28-candidates/robust64-q4_k_m.gguf','b0bcd20f43f76cf4a7a54cc55148413f4962c001508d2209e6d4968409ac4731'),
 ('r29-alt-pilot-v1/delivery/direct-merge.py','d1e57e360dca60e4a664bf4835e4977a2c9e8ee44cfd89e927b922f7a4138223'),
 ('r30-k64-distill-v2/merge.py','d54f6a56511ce0f3e8f477820b8ce5d5020dac376fad455b465397340c11be8f'),
 ('r29-alt-pilot-v1/data-receipt.json','e4745ebe901b3db56eeb5ef5c809360b9b93a80da7dcb1709f724c4659871950'),
 ('r30-k64-distill-v2/data/receipt.json','4e1f5a087465b134c0c63118784a10028afc025f24c712ebd34ff968f634ab29'),
 ('r29-alt-pilot-v1/runs/r29-k64-alt-24-v1/step-24.pt','bca087a111c65c16ec5a6573e04b9a8046043633a70e8bae5748b68a611ad8f7'),
 ('r30-k64-distill-v2/runs/r30-k64-distill-teacher-v2/step-8.pt','e34057e54b77c237c71b47868b13432db26fb532239e8af8a5de7cf236e1292e'),
 ('r30-k64-distill-v2/runs/r30-k64-distill-reference-v2/step-8.pt','d309c4073446a24567c572529e094b5aa5453990d969199e89beb9d111d18f3d')]:pin(n,h)
 p1=[]
 for directory,stem,fh,qh in [
 ('r29-alt-pilot-v1/delivery/r29-direct-merge-v1','k64-alt24','1b48327b24be881de61249813a4dfc0726a52c19e553b6237df06af47c25d2fb','1b5d766f1149d781a69d6ea93c0e3026edebf1694d3426fafb399393c8f73277'),
 ('r30-k64-distill-v2/delivery/teacher','k64-distill','07951dfa8db46f26624f8a0337ba0ae61370578d56bc21cc0e06ed959d8a98b8','9b90dc8c9339d76d61307404033024422546cbacce2962249254d74f398c87b4'),
 ('r30-k64-distill-v2/delivery/reference','k64-distill','4e3b3162c49324cc72fec08acf2fe9fdf4d44b9d4aedef46144bb5a22938a166','4e24f8ac8659f12a49e4673ee8e39b3a7f8337489be69de1effe33fe08456ea2')]:
  m=rd(directory+'/merge-receipt.json');q=rd(directory+'/q4-receipt.json')
  assert m['status']=='COMPLETE_DIRECT_F16_MERGE_RESEARCH_ONLY' and m['output_sha256']==fh and m['source_gguf_sha256']=='b6e7a8985534f6434e100459bf499235f8234a83b7d6cfc3489fdcf6c559e6bb'
  assert q['tuned_f16_sha256']==fh and q['tuned_q4_sha256']==qh and q['merge_receipt_sha256']==sha(R/directory/'merge-receipt.json')
  pin(directory+'/'+stem+'-q4_k_m.gguf',qh);p1.append(verify_candidate(directory+'/'+stem+'-f16.gguf',31747952416,fh))
 # Retain source HF, original K128 and robust mask/slicer so robust64 can be regenerated.
 assert (R/'hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06/model.safetensors.index.json').is_file()
 assert len(list((R/'hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06').glob('model-*-of-00013.safetensors')))==13
 p1.append(verify_candidate('r28-candidates/robust64-f16.gguf',31747952416,'b6e7a8985534f6434e100459bf499235f8234a83b7d6cfc3489fdcf6c559e6bb'))
 reclaim('p1',p1)
 result=[json.loads((O/(x+'-result.json')).read_text()) for x in ('p0','p1')]
 with (O/'result.json').open('x') as f:json.dump(dict(status='COMPLETE_OWNER_APPROVED_FP16_RECLAIM',groups=result,allocated_bytes=sum(x['allocated_bytes'] for x in result),files=sum(x['files'] for x in result)),f,indent=2);f.flush();os.fsync(f.fileno())
 print('RESULT',sha(O/'result.json'),flush=True)
if __name__=='__main__':main()
