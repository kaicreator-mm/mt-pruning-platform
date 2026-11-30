"""Make a relocated CMake/Ninja build dir reuse the original objects for untouched edges.
CMake embeds the source root in every edge (source path + INCLUDES), so after copying a
build tree to a new source root Ninja treats every edge as changed (command hash differs).
This rewrites build.ninja so that edges NOT under the patched subtree keep the ORIGINAL
root (identical command -> original .o files stay valid), while patched-subtree edges keep
the new root and are rebuilt against the patched headers.
Usage: python -I ninja-reuse-rewrite.py <build.ninja> <new_root> <old_root> <patched_subtree_prefix>
"""
import pathlib,sys
bj=pathlib.Path(sys.argv[1]);new=sys.argv[2].rstrip("/");old=sys.argv[3].rstrip("/");keep=sys.argv[4]
s=bj.read_text(encoding="utf-8")
assert s.count(new)>0 and keep
head,sep,body=s.partition("\nbuild ")
assert sep
blocks=body.split("\nbuild ")
out=[];rewritten=0;kept=0
for b in blocks:
    first=b.split("\n",1)[0]
    target=first.split(":")[0].strip()
    if target.startswith(keep):out.append(b);kept+=1
    else:
        nb=b.replace(new,old)
        if nb!=b:rewritten+=1
        out.append(nb)
bj.write_text(head+sep+"\nbuild ".join(out),encoding="utf-8",newline="\n")
print("rewrite: kept_new_root=%d rewritten_to_old_root=%d"%(kept,rewritten))
