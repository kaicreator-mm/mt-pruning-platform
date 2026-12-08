"""Isolated native state update build from exact prior accepted research runtime.
Recompile only HYv3 unity; inherited virtual slots/model/context objects unchanged.
"""
import hashlib,json,os,pathlib as P,subprocess,sys,time
R=P.Path.home()/'.cache/mt-pruning';I=R/'r33-evidence-v1/block-loop-runtime-v1';B=R/'r28-flex/build';C=R/'r20-r1/conda'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def pin(p,h):assert sha(p)==h,(str(p),sha(p),h)
def replace(s,a,b):assert s.count(a)==1,(a,s.count(a));return s.replace(a,b,1)
def run(O):
 t=time.monotonic();pin(I/'build-plan.json','7fe44c9d21f35307d6c8ff693bbd93e5bbdab3b866ba0581d8e4262286d86128')
 pin(I/'build-result.json','8675f7daed1cd827f1d3d483b4877f9f59f2811624b6de60c00d463869b3ac59')
 p=json.loads((I/'build-plan.json').read_text());r=json.loads((I/'build-result.json').read_text())
 for n,h in p['patched'].items():pin(I/n,h)
 for n,h in r['objects'].items():pin(I/n,h)
 pin(I/'libllama.so.1.1.0',r['library_sha256']);pin(B/'bin/libllama.so.1.1.0',r['original_library_sha256'])
 # The exact original object/library pins inherited from the first isolated build.
 prior=R/'r32-capability-recovery-v2/ffn-loop-runtime-v1/build-plan.json'
 pin(prior,'75abb89ebc2d853cbc1808b57ed56858e6147c4d83aaf751763115e9584a92be')
 prev=json.loads(prior.read_text())
 for n,h in {**prev['unchanged_objects'],**prev['unchanged_backend_libraries']}.items():pin(B/n,h)
 O.mkdir(mode=0o700)
 header=P.Path(__file__).with_name('native_state_input.hpp')
 (O/header.name).write_bytes(header.read_bytes())
 hy=(I/'hy-v3.cpp').read_text()
 hy=replace(hy,'#include <cstring>','#include <cstring>\n#include "native_state_input.hpp"')
 hy=replace(hy,'    ggml_tensor * first = nullptr;','    ggml_tensor * first = nullptr;\n    r38_loop_sidecar_input * state = nullptr;\n    if (mode == 2) {\n        auto inp = std::make_unique<r38_loop_sidecar_input>(ctx0);\n        state = inp.get();\n        res->add_input(std::move(inp));\n    }')
 a=hy.index('                // Per-token RMS-matched reentry')
 b=hy.index('                cb(inpL, "block_loop_reentry", slot);',a)
 hy=hy[:a]+'                GGML_ASSERT(state != nullptr);\n                inpL = state->transition(ctx0, entry, first);\n'+hy[b:]
 hy=replace(hy,'cur = ggml_add(ctx0, first, ggml_scale(ctx0, ggml_sub(ctx0, cur, first), 0.25f));','cur = state->writeback(ctx0, first, cur);')
 (O/'hy-v3.cpp').write_text(hy)
 u=(I/'unity_4_cxx.cxx').read_text();u=replace(u,str(I/'hy-v3.cpp'),str(O/'hy-v3.cpp'));(O/'unity_4_cxx.cxx').write_text(u)
 cwd,cmd=p['compile'][0];cmd=[str(O/'unity_4_cxx.cxx') if x==str(I/'unity_4_cxx.cxx') else str(O/'unity_4_cxx.cxx.o') if x==str(I/'unity_4_cxx.cxx.o') else x for x in cmd]
 assert str(O/'unity_4_cxx.cxx') in cmd and str(O/'unity_4_cxx.cxx.o') in cmd
 cmd+=['-I'+str(O)]
 link=p['link'].copy();assert link.count(str(I/'unity_4_cxx.cxx.o'))==1;link[link.index(str(I/'unity_4_cxx.cxx.o'))]=str(O/'unity_4_cxx.cxx.o')
 link[link.index('-o')+1]=str(O/'libllama.so.1.1.0')
 env=dict(os.environ,PATH=str(C/'bin')+':'+os.environ.get('PATH',''),LD_LIBRARY_PATH=str(C/'lib'))
 plan={'prior_plan':sha(I/'build-plan.json'),'prior_result':sha(I/'build-result.json'),'header':sha(header),'patched_source':sha(O/'hy-v3.cpp'),'compile':cmd,'link':link,'scope':'one isolated HYv3 graph object, shared four logical KV slots inherited, no model change'}
 (O/'plan.json').write_text(json.dumps(plan,indent=2,sort_keys=True)+'\n')
 subprocess.run(cmd,cwd=cwd,env=env,check=True,timeout=240)
 subprocess.run(link,cwd=B,env=env,check=True,timeout=120)
 lib=O/'libllama.so.1.1.0';(O/'libllama.so.1').symlink_to(lib.name);(O/'libllama.so').symlink_to(lib.name)
 for n,h in r['objects'].items():pin(I/n,h)
 for n,h in {**prev['unchanged_objects'],**prev['unchanged_backend_libraries']}.items():pin(B/n,h)
 result={'status':'ACTUAL_NATIVE_TRAINABLE_STATE_RUNTIME_BUILD','plan_sha256':sha(O/'plan.json'),'library_sha256':sha(lib),'object_sha256':sha(O/'unity_4_cxx.cxx.o'),'header_sha256':sha(header),'source_sha256':sha(O/'hy-v3.cpp'),'original_library_sha256':r['original_library_sha256'],'prior_library_sha256':r['library_sha256'],'wall_seconds':round(time.monotonic()-t,3),'model_execution':'NOT_RUN'}
 (O/'result.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');print(json.dumps(result),flush=True)
if __name__=='__main__':run(P.Path(sys.argv[1]))
