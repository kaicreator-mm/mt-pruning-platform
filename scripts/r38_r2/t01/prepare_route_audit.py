"""Add host-only dispatch group records to the existing pinned observer."""
import pathlib as P,sys,hashlib
from prepare_dispatch_observer import change as previous
def change(raw):
 s=previous(raw).decode()
 a='                if (nodes_to_skip != 0) {\n                    for (int j = i; j <= i + nodes_to_skip; ++j) {'
 b=a+'''
                        const ggml_tensor * rt = cgraph->nodes[j];
                        std::fprintf(stderr, "R38T01 ROUTE %d|%d|%d|%s|%s|%lld|%lld|%lld|%lld|%d\\n",
                            nodes_to_skip+1, j-i, cuda_ctx->curr_stream_no, rt->name, ggml_op_name(rt->op),
                            (long long)rt->ne[0], (long long)rt->ne[1], (long long)rt->ne[2], (long long)rt->ne[3], (int)rt->type);
'''
 c='                if (ok && (std::strcmp(node->name, "ffn_up-47") == 0'
 d='''                if (ok) {
                    std::fprintf(stderr, "R38T01 ROUTE 1|0|%d|%s|%s|%lld|%lld|%lld|%lld|%d\\n",
                        cuda_ctx->curr_stream_no, node->name, ggml_op_name(node->op),
                        (long long)node->ne[0], (long long)node->ne[1], (long long)node->ne[2], (long long)node->ne[3], (int)node->type);
                }
'''+c
 assert s.count(a)==s.count(c)==1
 return s.replace(a,b).replace(c,d).encode()
if __name__=='__main__':
 a,b=map(P.Path,sys.argv[1:]);assert not b.exists() and a.resolve()!=b.resolve()
 b.write_bytes(change(a.read_bytes()));print(hashlib.sha256(b.read_bytes()).hexdigest())
