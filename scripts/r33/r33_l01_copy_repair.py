"""L01: isolated context rebuild, preserving prior FFN graph object and original runtime.
The existing INKLING2_LOOP full-copy rule is extended only to experimental HY_V3 loop mode.
No model weights, active library, or graph semantics changed.
"""
import hashlib,json,os,pathlib as P,shlex,subprocess
R=P.Path.home()/'.cache/mt-pruning';D=R/'r32-capability-recovery-v2';B=R/'r28-flex/build';L=R/'r28-flex/llama.cpp';I=D/'ffn-loop-runtime-v1';O=R/'r33-evidence-v1/l01-copy-repair-v1';C=R/'r20-r1/conda'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for x in iter(lambda:f.read(8<<20),b''):h.update(x)
    return h.hexdigest()
def pin(p,h):assert sha(p)==h,(str(p),sha(p),h)
def dump(p,x):
    with p.open('x') as f:json.dump(x,f,indent=2,sort_keys=True)
    return sha(p)
def main():
    src=L/'src/llama-context.cpp';orig=B/'bin/libllama.so.1.1.0';prior=I/'libllama.so.1.1.0';oldobj='src/CMakeFiles/llama.dir/llama-context.cpp.o'
    pin(src,'96a15f060f3698c03313a691ab2db389f322fa76af7fa55fecbabb4ece9769cf')
    pin(orig,'8871ebda57ce6089c71c381579e0062a1c49e9bb2cdf0fd6dfd0cc6616a95110')
    pin(prior,'6dfc190b266499c8c52528a472a2eb11b1b2e2503236b9b6409aa7e9bceda6bd')
    pin(I/'build-plan.json','75abb89ebc2d853cbc1808b57ed56858e6147c4d83aaf751763115e9584a92be')
    pin(I/'unity_4_cxx.cxx.o','b0a82516317962f10813a8821bae5460d6e7984dab1356d65a30b8dbee735886')
    q=json.loads((I/'build-plan.json').read_text())
    for n,h in {**q['unchanged_objects'],**q['unchanged_backend_libraries']}.items():pin(B/n,h)
    text=src.read_text()
    anchor='    if (lctx->model.arch == LLM_ARCH_INKLING2_LOOP) {\n        return false;\n    }'
    assert text.count(anchor)==1
    repl='''    const char * mt_r33_loop_mode = std::getenv("MT_R32_FFN_LOOP_MODE");
    const bool mt_r33_hyv3_loop = lctx->model.arch == LLM_ARCH_HY_V3 &&
        mt_r33_loop_mode != nullptr && std::strcmp(mt_r33_loop_mode, "loop") == 0;
    if (lctx->model.arch == LLM_ARCH_INKLING2_LOOP || mt_r33_hyv3_loop) {
        return false;
    }'''
    O.mkdir(mode=0o700);patched=O/'llama-context.cpp';patched.write_text('#include <cstdlib>\n#include <cstring>\n'+text.replace(anchor,repl))
    e=[x for x in json.loads((B/'compile_commands.json').read_text()) if x['file']==str(src)];assert len(e)==1;e=e[0]
    cmd=shlex.split(e['command']);assert cmd.count('-o')==1 and cmd.count(str(src))==1
    obj=O/'llama-context.cpp.o';assert cmd[cmd.index('-o')+1]==oldobj;cmd[cmd.index('-o')+1]=str(obj);cmd[cmd.index(str(src))]=str(patched)
    assert all(x not in cmd for x in ('-MD','-MMD','-MF'))
    link=q['link'].copy();assert link.count(oldobj)==1 and link[link.index('-o')+1]==str(prior)
    new=O/'libllama.so.1.1.0';link[link.index(oldobj)]=str(obj);link[link.index('-o')+1]=str(new)
    plan=dict(source_sha256=sha(src),patched_sha256=sha(patched),prior_library_sha256=sha(prior),original_library_sha256=sha(orig),prior_plan_sha256=sha(I/'build-plan.json'),compile=cmd,link=link,scope='HY_V3 experimental loop only; existing cache disabled in witness; full scheduler copy fallback, no weight edits')
    dump(O/'build-plan.json',plan)
    env=dict(os.environ,PATH=str(C/'bin')+':'+os.environ.get('PATH',''),LD_LIBRARY_PATH=str(C/'lib'))
    subprocess.run(cmd,cwd=e['directory'],env=env,check=True,timeout=300)
    subprocess.run(link,cwd=B,env=env,check=True,timeout=120)
    for n,h in {**q['unchanged_objects'],**q['unchanged_backend_libraries']}.items():pin(B/n,h)
    pin(orig,plan['original_library_sha256']);pin(prior,plan['prior_library_sha256']);pin(src,plan['source_sha256'])
    (O/'libllama.so.1').symlink_to(new.name);(O/'libllama.so').symlink_to(new.name)
    result=dict(status='ACTUAL_ISOLATED_CONTEXT_BUILD',plan_sha256=sha(O/'build-plan.json'),library_sha256=sha(new),object_sha256=sha(obj),unchanged_objects=len(q['unchanged_objects'])-1,unchanged_backends=len(q['unchanged_backend_libraries']))
    print('BUILD_RESULT',dump(O/'build-result.json',result),result,flush=True)
if __name__=='__main__':main()
