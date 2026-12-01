"""Derive ALT sub-panels from the pinned R30 K128 teacher panel (90 rows):
alt-dev42.json (official ALT dev, 7 per direction) and alt-train48.json.
Usage: python -I -B make-panels.py <out_dir>
"""
import hashlib,json,pathlib,collections
R=pathlib.Path("/home/cc/.cache/mt-pruning")
SRC=R/"r30-k128-alt-v1/run/panel.json"
PIN="aa1ccc8801d7c40323e0b6b9e13a6552ded687e2a0ef86da92c0c7319fc118cc"
def need(v,m):
    if not v:raise ValueError(m)
def main(out):
    raw=SRC.read_bytes();need(hashlib.sha256(raw).hexdigest()==PIN,"panel pin")
    rows=json.loads(raw)["rows"];out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=False)
    for name,split,n in (("alt-dev42.json","dev",42),("alt-train48.json","train",48)):
        rr=[r for r in rows if r["split"]==split];need(len(rr)==n,"count "+split)
        need(collections.Counter(r["direction"] for r in rr)==dict.fromkeys(("zh-my","my-zh","zh-en","en-zh","en-my","my-en"),7) if split=="dev" else True,"matrix")
        b=json.dumps(dict(status="ALT_OFFICIAL_"+split.upper()+"_RESEARCH_PANEL",source="ALT official "+split+", pinned R30 K128 teacher panel",rows=rr),ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()
        (out/name).write_bytes(b);print(name,hashlib.sha256(b).hexdigest(),len(rr))
if __name__=="__main__":main(__import__("sys").argv[1])
