"""Bounded read-only separate scoring environment closure.
Same original sentence_chrf(word_order=2); fingerprint before every score.
No model or GPU imports. Raw score input stays in local stdin.
"""
import hashlib,importlib.util,json,os,site,sys,sysconfig
from pathlib import Path
ROOT=Path.home()/'.cache/mt-pruning'
EXE=ROOT/'r37-d04-matched-eval-v1/venv/bin/python'
CACHE=ROOT/'metric-no-pyc-v1'
def require(x,msg):
    if not x:raise ValueError(msg)
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def canonical(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def fingerprint():
    require(Path(sys.executable)==EXE and sys.flags.isolated and sys.dont_write_bytecode and sys.flags.optimize==0 and sys.pycache_prefix==str(CACHE) and not CACHE.exists(),'metric interpreter/cache')
    require(not os.environ.get('LD_PRELOAD') and not os.environ.get('LD_LIBRARY_PATH'),'dynamic override')
    std=Path(sysconfig.get_path('stdlib'));pure=Path(sysconfig.get_path('purelib'))
    require(pure==Path(sysconfig.get_path('platlib')) and site.getsitepackages()==[str(pure)],'metric effective site roots')
    expected=[std.parent/'python310.zip',std,std/'lib-dynload',pure]
    require([Path(x) for x in sys.path]==expected,'metric import layout')
    cfg=EXE.parent.parent/'pyvenv.cfg'
    require('include-system-site-packages = false' in cfg.read_text(),'system site enabled')
    # Reuse the bounded tree hasher, without adding helper to the scoring
    # import search path. Tree includes wheel metadata, .so and package data.
    import importlib.util as util
    helper=Path(__file__).resolve().parent/'runtime-fingerprint'
    spec=util.spec_from_file_location('metric_tree_helper',helper/'runtime_identity.py')
    module=util.module_from_spec(spec);old=list(sys.path)
    try:spec.loader.exec_module(module)
    finally:sys.path[:]=old
    import numpy,sacrebleu
    require(numpy.__version__=='2.2.6' and sacrebleu.__version__=='2.6.0','metric version drift')
    origins={n:str(Path(m.__file__)) for n,m in (('numpy',numpy),('sacrebleu',sacrebleu))}
    require(all(Path(x).is_relative_to(pure) for x in origins.values()),'metric origin drift')
    # Actual loaded native library closure at the fixed imports, plus all
    # effective site payload (including lazy bundled extension libraries).
    libs={}
    for l in Path('/proc/self/maps').read_text().splitlines():
        fields=l.split(maxsplit=5)
        if len(fields)<6 or not fields[5].startswith('/'):continue
        name=fields[5];require(not name.endswith(' (deleted)'),'deleted mapped payload')
        p=Path(name)
        if '.so' in p.name:
            require(p.is_file(),'missing mapped library')
            libs[str(p)]=digest(p)
    require(libs,'missing mapped native closure')
    data=dict(schema='r38-r2-l01-metric-identity/v1',interpreter=str(EXE),interpreter_sha256=digest(EXE),version=sys.version,cfg_sha256=digest(cfg),import_path=[str(x) for x in expected],zip_sha256=digest(expected[0]) if expected[0].is_file() else None,site=module.tree(pure),stdlib=module.tree(std,('site-packages','dist-packages')),origins=origins,versions={'numpy':numpy.__version__,'sacrebleu':sacrebleu.__version__},mapped_libraries=libs,formula='sacrebleu.sentence_chrf(hyp,[ref],word_order=2).score',limits='Bounded effective file/import/native closure at scoring imports; not full host attestation.')
    return data,sacrebleu
def main():
    require(len(sys.argv)==2 and sys.argv[1] in ('fingerprint','score'),'metric mode')
    data,scorer=fingerprint();pin=canonical(data)
    if sys.argv[1]=='fingerprint':
        print(json.dumps(dict(metric_sha256=pin,identity=data),sort_keys=True));return
    x=json.load(sys.stdin)
    require(set(x)=={'metric_sha256','hyp','ref'} and x['metric_sha256']==pin,'metric identity drift')
    require(isinstance(x['hyp'],str) and isinstance(x['ref'],str),'metric input scope')
    print(json.dumps(dict(metric_sha256=pin,chrf2pp=scorer.sentence_chrf(x['hyp'],[x['ref']],word_order=2).score)))
if __name__=='__main__':main()
