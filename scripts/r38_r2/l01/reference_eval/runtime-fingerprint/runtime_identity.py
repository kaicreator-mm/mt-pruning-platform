"""Bounded actual source runtime fingerprint, read-only, no torch or CUDA import.
Scope includes interpreter, Python source/extension/wheel payload trees, external
packed runtime/gguf source, visible driver identity and dynamic-library files.
Not full host OS/firmware or compromised-host attestation.
"""
import hashlib,json,os,sys,sysconfig,subprocess,site as site_module,importlib.util
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from admission import STAGE,hash_file,require
MAX_BYTES=24<<30
MAX_FILES=250000
def tree(root,skip=()):
    h=hashlib.sha256();count=size=0
    require(root.is_dir(),'runtime tree missing '+str(root))
    for d,dirs,files in os.walk(root,followlinks=False):
        dirs[:]=sorted(x for x in dirs if x not in skip and x!='__pycache__')
        for name in dirs:require(not (Path(d)/name).is_symlink(),'unexpected runtime directory symlink')
        for name in sorted(files):
            if name.endswith(('.pyc','.pyo')):continue
            p=Path(d)/name
            require(p.is_file(),'non-file runtime payload '+str(p))
            n=p.stat().st_size;count+=1;size+=n
            require(count<=MAX_FILES and size<=MAX_BYTES,'runtime fingerprint bound')
            h.update(json.dumps([str(p.relative_to(root)),n,hash_file(p)],separators=(',',':')).encode()+b'\n')
    return {'path':str(root),'files':count,'bytes':size,'sha256':h.hexdigest()}
def import_layout(std,venv_site,base_prefix,script_dir,entries,declared):
    # This environment explicitly enables system site-packages. Hash both
    # effective roots, rather than assuming sysconfig purelib is the closure.
    base_site=base_prefix/'lib'/std.name/'site-packages'
    expected=[venv_site,base_site]
    require([Path(x) for x in declared]==expected,'effective site roots drift')
    expected_path=[std.parent/'python310.zip',std,std/'lib-dynload',*expected]
    actual=[Path(x) for x in entries if Path(x)!=script_dir]
    require(actual==expected_path,'unexpected effective import path')
    require(all(x.is_dir() for x in expected),'missing effective site root')
    return expected,actual

def fingerprint():
    require(sys.flags.isolated and sys.flags.optimize==0 and sys.dont_write_bytecode and sys.pycache_prefix==str(STAGE/'kv-no-pyc-v1') and not Path(sys.pycache_prefix).exists(),'require isolated no-bytecode-cache interpreter')
    require(not os.environ.get('LD_PRELOAD') and not os.environ.get('LD_LIBRARY_PATH'),'unreviewed dynamic-library override')
    root=STAGE.parent
    expect=root/'r29-k64-qlora-feas-v1/venv/bin/python'
    require(Path(sys.executable)==expect,'wrong interpreter')
    paths=sysconfig.get_paths()
    site=Path(paths['purelib'])
    require(site==Path(paths['platlib']),'split site-packages unsupported')
    std=Path(paths['stdlib'])
    roots,import_path=import_layout(std,site,Path(sys.base_prefix),Path(__file__).resolve().parent,sys.path,site_module.getsitepackages())
    cfg=expect.parent.parent/'pyvenv.cfg'
    origins={}
    for name in ('torch','numpy','transformers','tokenizers','safetensors'):
        spec=importlib.util.find_spec(name)
        require(spec is not None and spec.origin is not None,'missing effective module '+name)
        origin=Path(spec.origin)
        require(any(origin.is_relative_to(x) for x in roots),'module outside effective roots '+name)
        origins[name]=str(origin)
    archive=import_path[0]
    archive_pin=hash_file(archive) if archive.is_file() else None
    runtime=root/'r32-capability-recovery-v2'
    gguf=root/'r28-flex/llama.cpp/gguf-py'
    raw=subprocess.check_output(['/usr/bin/nvidia-smi','--query-gpu=name,uuid,driver_version','--format=csv,noheader,nounits'],text=True,timeout=15).strip()
    require(len(raw.splitlines())==1 and 'V100' in raw,'GPU identity')
    libs={}
    listed=subprocess.check_output(['/sbin/ldconfig','-p'],text=True,timeout=15)
    for name in ('libcuda.so.1','libnvidia-ml.so.1','libc.so.6','libstdc++.so.6','libm.so.6','libgcc_s.so.1','libpthread.so.0','libdl.so.2','librt.so.1'):
        found=[l.split(' => ')[1] for l in listed.splitlines() if l.strip().startswith(name+' ') and 'x86-64' in l and ' => ' in l]
        require(bool(found),'missing dynamic library '+name)
        libs[name]=dict(path=found[0],sha256=hash_file(Path(found[0])))
    return dict(schema='r38-r2-kv-runtime-identity/v2',python=str(expect),python_sha256=hash_file(expect),python_version=sys.version,effective_site_packages=[tree(x) for x in roots],effective_import_path=[str(x) for x in import_path],module_origins=origins,python_zip_sha256=archive_pin,pyvenv_cfg_sha256=hash_file(cfg),stdlib=tree(std,('site-packages','dist-packages')),gguf=tree(gguf),packed_runtime={n:hash_file(runtime/n) for n in ('i61_gguf_model.py','i60_gguf_linear.py')},gh_sha256=hash_file(Path('/usr/local/bin/gh')),driver=raw,libraries=libs,limits='Actual bounded file payload hashes excluding bytecode caches (isolated unused cache prefix), no full host/firmware attestation.')
def identity_bytes():
    return json.dumps(fingerprint(),sort_keys=True,separators=(',',':')).encode()
if __name__=='__main__':print(identity_bytes().decode())
