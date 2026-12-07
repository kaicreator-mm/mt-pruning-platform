"""R33-LA1 full-block runtime experiment: isolated exact source/object build.
Physical 48, virtual 52 slots; core [15,19), two passes.
No original library/source or model mutation. Modes off/identity/loop.
"""
import hashlib,json,os,pathlib as P,shlex,subprocess

R=P.Path.home()/'.cache/mt-pruning'; S=R/'r28-flex/llama.cpp'; B=R/'r28-flex/build'
C=R/'r20-r1/conda'; I=R/'r32-capability-recovery-v2/ffn-loop-runtime-v1'
O=R/'r33-evidence-v1/block-loop-runtime-v1'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for x in iter(lambda:f.read(8<<20),b''):h.update(x)
    return h.hexdigest()
def pin(p,h): assert sha(p)==h,(str(p),sha(p),h)
def replace(s,a,b):
    assert s.count(a)==1, (a,s.count(a))
    return s.replace(a,b,1)
def dump(p,x):
    with p.open('x') as f:json.dump(x,f,indent=2,sort_keys=True)
    return sha(p)
def main():
    paths={'hy-v3.cpp':S/'src/models/hy-v3.cpp','llama-model.cpp':S/'src/llama-model.cpp','llama-context.cpp':S/'src/llama-context.cpp'}
    pins={'hy-v3.cpp':'7bab12001749fbff698abeefce202b40ebe5b204b7e6ffb828e63212b9fef4a2','llama-model.cpp':'0e015f518690486e6562273d095e39f24d56bba9521ee5b95c7fe8bbb3540932','llama-context.cpp':'96a15f060f3698c03313a691ab2db389f322fa76af7fa55fecbabb4ece9769cf'}
    for n,p in paths.items():pin(p,pins[n])
    pin(I/'build-plan.json','75abb89ebc2d853cbc1808b57ed56858e6147c4d83aaf751763115e9584a92be')
    prior=json.loads((I/'build-plan.json').read_text())
    for n,h in {**prior['unchanged_objects'],**prior['unchanged_backend_libraries']}.items():pin(B/n,h)
    orig=B/'bin/libllama.so.1.1.0';pin(orig,prior['original_library_sha256'])
    hy=paths['hy-v3.cpp'].read_text()
    # Only exact 48 trunk, no MTP, fixed two-pass config; process env frozen at load.
    hy=hy.replace('#include "models.h"','#include "models.h"\n#include <cstdlib>\n#include <cstring>\n\nstatic int mt_r33_block_mode() {\n    const char * m = std::getenv("MT_R33_BLOCK_LOOP_MODE");\n    if (!m || !std::strcmp(m, "off")) return 0;\n    if (!std::strcmp(m, "identity")) return 1;\n    if (!std::strcmp(m, "loop")) return 2;\n    throw std::runtime_error("invalid MT_R33_BLOCK_LOOP_MODE");\n}',1)
    a='''        default: type = LLM_TYPE_UNKNOWN; break;
    }
}'''
    # Original default does not have break.
    a='''        default: type = LLM_TYPE_UNKNOWN;
    }
}'''
    hy=replace(hy,a,a[:-1]+'''    if (mt_r33_block_mode()) {
        if (hparams.n_layer_all != 48 || hparams.n_layer_nextn != 0 || hparams.n_embd != 2048 ||
            hparams.n_expert != 64 || hparams.n_expert_used_max() != 8 || LLAMA_MAX_LAYERS < 52) {
            throw std::runtime_error("block loop requires exact 48-layer K64 top8 trunk without MTP");
        }
        for (int il = 48; il < 52; ++il) {
            const int p = 15 + il - 48;
            hparams.n_head_arr[il] = hparams.n_head_arr[p];
            hparams.n_head_kv_arr[il] = hparams.n_head_kv_arr[p];
            hparams.n_ff_arr[il] = hparams.n_ff_arr[p];
            hparams.n_ff_exp_arr[il] = hparams.n_ff_exp_arr[p];
            hparams.n_expert_used_arr[il] = hparams.n_expert_used_arr[p];
            hparams.is_swa_impl[il] = hparams.is_swa_impl[p];
            hparams.is_recr_impl[il] = hparams.is_recr_impl[p];
        }
        hparams.n_layer_all = 52;
    }
}''')
    hy=replace(hy,'''    for (int i = 0; i < n_layer; ++i) {
        load_block(i, trunk_flags);
    }''','''    const int n_phys = mt_r33_block_mode() ? 48 : n_layer;
    for (int i = 0; i < n_phys; ++i) {
        load_block(i, trunk_flags);
    }''')
    # The virtual slots are NOT MTP. In loop mode n_layer==n_layer_all==52.
    a='''    // MTP/NextN layers are loaded as extra decoder blocks but not executed in the main pass.
    for (int il = 0; il < n_layer; ++il) {
        ggml_tensor * inpSA = inpL;'''
    hy=replace(hy,a,'''    // Keep physical layer identity distinct from virtual KV slot and visit.
    const int mode = mt_r33_block_mode();
    const int n_phys = mode ? 48 : n_layer;
    GGML_ASSERT(!mode || n_layer == 52);
    ggml_tensor * entry = nullptr;
    ggml_tensor * first = nullptr;
    for (int visit = 0; visit < n_layer; ++visit) {
        const bool second = mode && visit >= 19 && visit < 23;
        const int il = second ? visit - 4 : (mode && visit >= 23 ? visit - 4 : visit);
        const int slot = second ? 48 + visit - 19 : il;
        if (mode && visit == 15) entry = inpL;
        if (second && visit == 19) {
            first = inpL;
            GGML_ASSERT(entry != nullptr);
            if (mode == 1) {
                inpL = entry;
            } else {
                // Per-token RMS-matched reentry, fixed carry 1/8, no new weights.
                auto * scale = ggml_sqrt(ctx0, ggml_add1(ctx0, ggml_mean(ctx0, ggml_sqr(ctx0, entry)), ggml_new_f32(ctx0, 1e-5f)));
                auto * matched = ggml_mul(ctx0, ggml_rms_norm(ctx0, first, 1e-5f), scale);
                inpL = ggml_add(ctx0, entry, ggml_scale(ctx0, ggml_sub(ctx0, matched, entry), 0.125f));
                cb(inpL, "block_loop_reentry", slot);
            }
        }
        ggml_tensor * inpSA = inpL;''')
    hy=replace(hy,'''                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
            cb(cur, "attn_out", il);''','''                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, slot);
            cb(cur, "attn_out", slot);''')
    hy=replace(hy,'''        if (il == n_layer - 1 && crop_before_nextn(inp_out_ids)) {''','''        if (il == n_phys - 1 && crop_before_nextn(inp_out_ids)) {''')
    hy=replace(hy,'''        inpL = cur;
    }

    cur = build_norm(inpL, model.output_norm''','''        if (second && visit == 22 && mode == 2) {
            GGML_ASSERT(first != nullptr);
            cur = ggml_add(ctx0, first, ggml_scale(ctx0, ggml_sub(ctx0, cur, first), 0.25f));
            cb(cur, "block_loop_exit", slot);
        }
        inpL = cur;
    }

    cur = build_norm(inpL, model.output_norm''')
    # Alias after all generic physical tensor scale loading; no extra tensors.
    model=paths['llama-model.cpp'].read_text()
    model=replace(model,'''        post_arch_tensors(ml);
    }''','''        post_arch_tensors(ml);
        if (arch == LLM_ARCH_HY_V3 && hparams.n_layer_all == 52 && hparams.n_layer_nextn == 0) {
            const char * mode = std::getenv("MT_R33_BLOCK_LOOP_MODE");
            if (mode && (std::strcmp(mode, "identity") == 0 || std::strcmp(mode, "loop") == 0)) {
                for (int il = 48; il < 52; ++il) {
                    const int p = 15 + il - 48;
                    layers[il] = layers[p];
                    pimpl->dev_layer[il] = pimpl->dev_layer[p];
                }
            }
        }
    }''')
    model='#include <cstdlib>\n#include <cstring>\n'+model
    context=paths['llama-context.cpp'].read_text()
    context=replace(context,'''    if (lctx->model.arch == LLM_ARCH_INKLING2_LOOP) {
        return false;
    }''','''    if (lctx->model.arch == LLM_ARCH_INKLING2_LOOP ||
        (lctx->model.arch == LLM_ARCH_HY_V3 && lctx->model.hparams.n_layer_all == 52)) {
        return false;
    }''')
    O.mkdir(mode=0o700)
    for n,s in [('hy-v3.cpp',hy),('llama-model.cpp',model),('llama-context.cpp',context)]:
        (O/n).write_text(s)
    db=json.loads((B/'compile_commands.json').read_text())
    unity=B/'src/CMakeFiles/llama.dir/Unity/unity_4_cxx.cxx'
    u=unity.read_text();orig_hy=str(paths['hy-v3.cpp']);assert u.count(orig_hy)==1
    nu=O/unity.name;nu.write_text(u.replace(orig_hy,str(O/'hy-v3.cpp')))
    compile=[];changes={}
    for src,newsrc in [(unity,nu),(paths['llama-model.cpp'],O/'llama-model.cpp'),(paths['llama-context.cpp'],O/'llama-context.cpp')]:
        e=[x for x in db if x['file']==str(src)];assert len(e)==1
        e=e[0];cmd=shlex.split(e['command']);assert cmd.count('-o')==1 and cmd.count(str(src))==1
        old=cmd[cmd.index('-o')+1];obj=O/(src.name+'.o');cmd[cmd.index('-o')+1]=str(obj);cmd[cmd.index(str(src))]=str(newsrc)
        if src==unity:cmd+=['-I'+str(S/'src/models')]
        assert all(x not in cmd for x in ('-MD','-MMD','-MF'))
        compile.append((e['directory'],cmd));changes[old]=str(obj)
    link=prior['link'].copy()
    old_unity=str(I/'unity_4_cxx.cxx.o')
    assert link.count(old_unity)==1
    link[link.index(old_unity)]=str(O/(unity.name+'.o'))
    for old,new in changes.items():
        if 'Unity/' not in old:
            assert link.count(old)==1;link[link.index(old)]=new
    lib=O/'libllama.so.1.1.0';link[link.index('-o')+1]=str(lib)
    plan=dict(source_pins=pins,patched={n:sha(O/n) for n in paths},compile=compile,link=link,config={'window':[15,19],'passes':2,'carry':.125,'exit':.25,'modes':['off','identity','loop'],'physical':48,'slots':52,'mtp':False},scope='isolated new library, original weights, CPU/all GPU only for matched device placement; no quality claim')
    ph=dump(O/'build-plan.json',plan)
    env=dict(os.environ,PATH=str(C/'bin')+':'+os.environ.get('PATH',''),LD_LIBRARY_PATH=str(C/'lib'))
    for cwd,cmd in compile:
        print('COMPILE',cmd[cmd.index('-o')+1],flush=True)
        subprocess.run(cmd,cwd=cwd,env=env,check=True,timeout=600)
    subprocess.run(link,cwd=B,env=env,check=True,timeout=180)
    for n,h in {**prior['unchanged_objects'],**prior['unchanged_backend_libraries']}.items():pin(B/n,h)
    for n,p in paths.items():pin(p,pins[n])
    pin(orig,prior['original_library_sha256'])
    (O/'libllama.so.1').symlink_to(lib.name);(O/'libllama.so').symlink_to(lib.name)
    res=dict(status='ACTUAL_ISOLATED_FULL_BLOCK_RUNTIME_BUILD',plan_sha256=ph,library_sha256=sha(lib),objects={P.Path(v).name:sha(P.Path(v)) for v in changes.values()},original_library_sha256=sha(orig))
    print('BUILD_RESULT',dump(O/'build-result.json',res),res,flush=True)
if __name__=='__main__':main()
