"""Recompile the actual CMake unity translation unit, relink only an isolated
libllama. Never run the original build target or overwrite its source, objects,
libraries or depfiles. Pin both generated and original source and actual runtime.
"""
import pathlib as P,json,hashlib,shlex,subprocess,os
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";B=R/"r28-flex/build";L=R/"r28-flex/llama.cpp";O=D/"ffn-loop-runtime-v1";G=D/"ffn-loop-graph-v1/hy-v3.cpp";C=R/"r20-r1/conda"
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(8<<20),b""):h.update(b)
 return h.hexdigest()
src=L/"src/models/hy-v3.cpp";lib=B/"bin/libllama.so.1.1.0"
assert sha(src)=="7bab12001749fbff698abeefce202b40ebe5b204b7e6ffb828e63212b9fef4a2"
assert sha(G)=="25ed6690418383f7e8b052ab27ee9075f6dab6cedaf52b1a3b789802a1576109"
assert sha(lib)=="8871ebda57ce6089c71c381579e0062a1c49e9bb2cdf0fd6dfd0cc6616a95110"
cc=B/"compile_commands.json";entries=json.loads(cc.read_text())
matches=[e for e in entries if "unity" in P.Path(e["file"]).name.lower() and P.Path(e["file"]).is_file() and str(src) in P.Path(e["file"]).read_text()]
assert len(matches)==1
e=matches[0];u=P.Path(e["file"]);assert sha(u)=="f66de020ce74b174d47efd210faf55c3d347faa038d642c56e4447b9640fff0d"
s=u.read_text();assert s.count(str(src))==1
# CMake unity includes must remain in identical order. Includes inside the changed
# hy-v3.cpp still resolve from the original models directory.
O.mkdir(mode=0o700);unit=O/u.name;unit.write_text(s.replace(str(src),str(G)))
obj=O/(u.name+".o");new=O/"libllama.so.1.1.0"
a=e.get("arguments") or shlex.split(e["command"]);assert a.count("-o")==1 and a.count(str(u))==1
oi=a.index("-o")+1;original_obj=a[oi];a[oi]=str(obj);a[a.index(str(u))]=str(unit)
assert "-MD" not in a and "-MMD" not in a and "-MF" not in a
a+=["-I"+str(src.parent)]
# Link exactly the actual target object inventory, replacing only the one unity object.
commands=subprocess.check_output([str(C/"bin/ninja"),"-t","commands","bin/libllama.so.1.1.0"],cwd=B,text=True)
line=commands.strip().splitlines()[-1];link=shlex.split(line)
assert link[:2]==[":","&&"] and link[-2:]==["&&",":"]
link=link[2:-2];assert link.count("-o")==1 and link.count(original_obj)==1
i=link.index("-o")+1;assert link[i]=="bin/libllama.so.1.1.0";link[i]=str(new)
link[link.index(original_obj)]=str(obj)
link=[q for q in link if not q.startswith("-Wl,--dependency-file=")]
inputs={q:sha(B/q) for q in link if q.endswith(".o") and q!=str(obj)}
deps={q:sha(B/q) for q in link if q.startswith("bin/") and ".so." in q}
manifest=dict(source_sha256=sha(src),generated_sha256=sha(G),original_library_sha256=sha(lib),unity_sha256=sha(u),isolated_unity_sha256=sha(unit),compile_database_sha256=sha(cc),compile=a,link=link,unchanged_objects=inputs,unchanged_backend_libraries=deps,original_object_sha256=sha(B/original_obj))
(O/"build-plan.json").write_text(json.dumps(manifest,indent=2,sort_keys=True))
env=dict(os.environ,PATH=str(C/"bin")+":"+os.environ.get("PATH",""),LD_LIBRARY_PATH=str(C/"lib"))
print("COMPILE",str(obj),flush=True)
subprocess.run(a,cwd=e["directory"],env=env,check=True,timeout=300)
assert obj.is_file()
print("LINK",str(new),flush=True)
subprocess.run(link,cwd=B,env=env,check=True,timeout=120)
assert new.is_file() and sha(lib)==manifest["original_library_sha256"] and sha(B/original_obj)==manifest["original_object_sha256"]
for q,h in {**inputs,**deps}.items():assert sha(B/q)==h,q
(O/"libllama.so.1").symlink_to(new.name);(O/"libllama.so").symlink_to(new.name)
dynamic=subprocess.check_output(["readelf","-d",str(new)],text=True)
assert "Library soname: [libllama.so.1]" in dynamic
receipt=dict(status="ACTUAL_ISOLATED_UNITY_BUILD",plan_sha256=sha(O/"build-plan.json"),object_sha256=sha(obj),library_sha256=sha(new),original_library_sha256=sha(lib),unchanged_object_count=len(inputs),unchanged_backend_count=len(deps),dynamic=dynamic)
(O/"result.json").write_text(json.dumps(receipt,indent=2,sort_keys=True))
print("RESULT",sha(O/"result.json"),json.dumps({k:v for k,v in receipt.items() if k!="dynamic"}),flush=True)
