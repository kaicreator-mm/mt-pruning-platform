"""Generate an isolated host-dispatch logging candidate, never patch production in place."""
import hashlib,pathlib as P,sys,difflib
PIN='c683114b6b322828f77558350500d68c2af78bfe01cd6015876dd7a686b562c3'
FUSED='''                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;'''
FUSED_LOG='''                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                if (std::strcmp(glu->name, "ffn_swiglu-47") == 0) {
                    std::fprintf(stderr, "R38T01 FUSED_MMVF3 up=%s gate=%s glu=%s\\n", up->name, gate->name, glu->name);
                }
                fused_mul_mat_vec = true;
                fused_node_count  = 3;'''
NORMAL='''                bool ok = ggml_cuda_compute_forward(*cuda_ctx, node);
                if (!ok) {'''
NORMAL_LOG='''                bool ok = ggml_cuda_compute_forward(*cuda_ctx, node);
                if (ok && (std::strcmp(node->name, "ffn_up-47") == 0 ||
                           std::strcmp(node->name, "ffn_gate-47") == 0 ||
                           std::strcmp(node->name, "ffn_swiglu-47") == 0 ||
                           std::strcmp(node->name, "ffn_shared_out-47") == 0)) {
                    std::fprintf(stderr, "R38T01 ORDINARY node=%s op=%s cols=%lld\\n",
                                 node->name, ggml_op_name(node->op), (long long) node->ne[1]);
                }
                if (!ok) {'''
SKIP='''                if (nodes_to_skip != 0) {
#ifdef GGML_CUDA_DEBUG'''
SKIP_LOG='''                if (nodes_to_skip != 0) {
                    for (int j = i; j <= i + nodes_to_skip; ++j) {
                        const char * name = cgraph->nodes[j]->name;
                        if (std::strcmp(name, "ffn_up-47") == 0 ||
                            std::strcmp(name, "ffn_gate-47") == 0 ||
                            std::strcmp(name, "ffn_swiglu-47") == 0 ||
                            std::strcmp(name, "ffn_shared_out-47") == 0) {
                            std::fprintf(stderr, "R38T01 FUSED_RANGE node=%s count=%d first=%s last=%s\\n",
                                         name, nodes_to_skip + 1, node->name, cgraph->nodes[i + nodes_to_skip]->name);
                        }
                    }
#ifdef GGML_CUDA_DEBUG'''
CAPTURE='''    CUDA_CHECK(cudaGraphLaunch(graph->instances[idx], cuda_ctx->stream()));'''
CAPTURE_LOG=CAPTURE+'''
    std::fprintf(stderr, "R38T01 CAPTURE_LAUNCH handle=%p chunk=%zu\\n",
                 (void *) graph->instances[idx].handle, idx);'''
REPLAY='''            CUDA_CHECK(cudaGraphLaunch(instance, cuda_ctx->stream()));'''
REPLAY_LOG=REPLAY+'''
            std::fprintf(stderr, "R38T01 REPLAY_LAUNCH handle=%p\\n", (void *) instance);'''
COMPUTE='''    ggml_cuda_graph_evaluate_and_capture(cuda_ctx, cgraph, use_cuda_graph, cuda_graph_update_required, graph_key);'''
COMPUTE_LOG='''    std::fprintf(stderr, "R38T01 GRAPH_BEGIN graph=%d capture=%d\\n",
                 (int) use_cuda_graph, (int) cuda_graph_update_required);
'''+COMPUTE+'''
    std::fprintf(stderr, "R38T01 GRAPH_END\\n");'''
def change(raw):
    if hashlib.sha256(raw).hexdigest()!=PIN:raise ValueError('source identity drift')
    s=raw.decode()
    if any(s.count(x)!=1 for x in (FUSED,NORMAL,SKIP,CAPTURE,REPLAY,COMPUTE)):raise ValueError('dispatch anchor drift')
    return ('#include <cstdio>\n#include <cstring>\n'+s.replace(FUSED,FUSED_LOG).replace(NORMAL,NORMAL_LOG).replace(SKIP,SKIP_LOG).replace(CAPTURE,CAPTURE_LOG).replace(REPLAY,REPLAY_LOG).replace(COMPUTE,COMPUTE_LOG)).encode()
if __name__=='__main__':
    src=P.Path(sys.argv[1]);dst=P.Path(sys.argv[2])
    if src.resolve()==dst.resolve() or dst.exists():raise SystemExit('isolated new output path required')
    raw=src.read_bytes();changed=change(raw);dst.write_bytes(changed)
    print(hashlib.sha256(changed).hexdigest())
