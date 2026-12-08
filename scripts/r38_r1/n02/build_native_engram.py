"""Isolated original HYv3 graph build. No Loop code or original library mutation."""
import hashlib,json,os,pathlib as P,subprocess,sys,time
R=P.Path.home()/'.cache/mt-pruning';B=R/'r28-flex/build';S=R/'r28-flex/llama.cpp';C=R/'r20-r1/conda'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def pin(p,h):assert sha(p)==h,(str(p),sha(p),h)
def replace(s,a,b):assert s.count(a)==1,(a,s.count(a));return s.replace(a,b,1)
def run(stage,O):
 t=time.monotonic();prior=R/'r32-capability-recovery-v2/ffn-loop-runtime-v1/build-plan.json';pin(prior,'75abb89ebc2d853cbc1808b57ed56858e6147c4d83aaf751763115e9584a92be')
 p=json.loads(prior.read_text());lib=B/'bin/libllama.so.1.1.0';pin(lib,'8871ebda57ce6089c71c381579e0062a1c49e9bb2cdf0fd6dfd0cc6616a95110')
 for n,h in {**p['unchanged_objects'],**p['unchanged_backend_libraries']}.items():pin(B/n,h)
 src=S/'src/models/hy-v3.cpp';unity=B/'src/CMakeFiles/llama.dir/Unity/unity_4_cxx.cxx'
 pin(src,'7bab12001749fbff698abeefce202b40ebe5b204b7e6ffb828e63212b9fef4a2');pin(unity,'f66de020ce74b174d47efd210faf55c3d347faa038d642c56e4447b9640fff0d')
 pin(B/'src/CMakeFiles/llama.dir/Unity/unity_4_cxx.cxx.o','65faf09ca0781c2d62aef23908c602cd2293554866ce9d08c31e2aa1b4e647fb')
 O.mkdir(mode=0o700)
 for n in ('native_hash.hpp','native_memory.hpp'):(O/n).write_bytes((stage/n).read_bytes())
 hy=replace(src.read_text(),'#include "models.h"','#include "models.h"\n#include "native_memory.hpp"')
 hy=replace(hy,'        ggml_tensor * inpSA = inpL;','''        if (il == 15) {
            const char * mode = std::getenv("MT_R38_ENGRAM_MODE");
            if (mode && std::string(mode) == "on") {
                auto mem = std::make_unique<r38_engram_input>(ctx0, n_tokens);
                inpL = mem->apply(ctx0, inpL);
                cb(inpL, "r38_engram_out", il);
                res->add_input(std::move(mem));
            } else if (mode && std::string(mode) != "off") {
                throw std::runtime_error("invalid Engram mode");
            }
        }
        ggml_tensor * inpSA = inpL;''')
 # There can be a separate MTP graph containing the same declaration; only
 # main graph declaration selected by exact count.
 (O/'hy-v3.cpp').write_text(hy)
 (O/'unity.cpp').write_text(replace(unity.read_text(),str(src),str(O/'hy-v3.cpp')))
 plan=R/'r33-evidence-v1/block-loop-runtime-v1/build-plan.json';pin(plan,'7fe44c9d21f35307d6c8ff693bbd93e5bbdab3b866ba0581d8e4262286d86128')
 old=json.loads(plan.read_text());cwd,cmd=old['compile'][0];I=plan.parent
 cmd=[str(O/'unity.cpp') if x==str(I/'unity_4_cxx.cxx') else str(O/'unity.o') if x==str(I/'unity_4_cxx.cxx.o') else x for x in cmd]+['-I'+str(O)]
 link=old['link'].copy()
 replacements={str(I/'unity_4_cxx.cxx.o'):str(O/'unity.o'),str(I/'llama-context.cpp.o'):'src/CMakeFiles/llama.dir/llama-context.cpp.o',str(I/'llama-model.cpp.o'):'src/CMakeFiles/llama.dir/llama-model.cpp.o'}
 link=[replacements.get(x,x) for x in link];link[link.index('-o')+1]=str(O/'libllama.so.1.1.0')
 # Pin the two original objects reintroduced rather than virtual-loop objects.
 pin(B/'src/CMakeFiles/llama.dir/llama-model.cpp.o','12163d61e19e67ee97c53dd156f3265a647d64e62a85164563651668a515629c')
 pin(B/'src/CMakeFiles/llama.dir/llama-context.cpp.o','ab016de0f6aeda4e977e04acdcce584075282e2bec917079aa0faeca5900f4b1')
 env=dict(os.environ,PATH=str(C/'bin')+':'+os.environ.get('PATH',''),LD_LIBRARY_PATH=str(C/'lib'))
 spec={'prior_plan_sha256':sha(prior),'source_sha256':sha(src),'patched_source_sha256':sha(O/'hy-v3.cpp'),'header_sha256':sha(O/'native_memory.hpp'),'hash_header_sha256':sha(O/'native_hash.hpp'),'compile':cmd,'link':link,'scope':'original physical48 graph only, one L15 Engram injection, no virtual Loop slots'}
 (O/'plan.json').write_text(json.dumps(spec,indent=2,sort_keys=True)+'\n')
 subprocess.run(cmd,cwd=cwd,env=env,check=True,timeout=240);subprocess.run(link,cwd=B,env=env,check=True,timeout=120)
 out=O/'libllama.so.1.1.0';(O/'libllama.so.1').symlink_to(out.name);(O/'libllama.so').symlink_to(out.name)
 pin(lib,'8871ebda57ce6089c71c381579e0062a1c49e9bb2cdf0fd6dfd0cc6616a95110')
 result={'status':'ACTUAL_NATIVE_ENGRAM_GRAPH_BUILD','plan_sha256':sha(O/'plan.json'),'library_sha256':sha(out),'object_sha256':sha(O/'unity.o'),'wall_seconds':round(time.monotonic()-t,3),'model_execution':'NOT_RUN'}
 (O/'result.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
if __name__=='__main__':run(P.Path(sys.argv[1]),P.Path(sys.argv[2]))
