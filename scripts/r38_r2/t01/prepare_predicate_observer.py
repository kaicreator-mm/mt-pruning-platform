"""Observe exact existing L47 fusion decisions; no forced fusion or graph modification."""
import pathlib as P,sys,hashlib
from prepare_dispatch_observer import change as base_change,PIN
OLD='''    if ((is_equal(mul_mat_id_glu_ops, ops) || is_equal(mul_mat_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * ffn_gate = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_up   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * glu      = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }'''
NEW='''    if (is_equal(mul_mat_id_glu_ops, ops) || is_equal(mul_mat_glu_ops, ops)) {
        const bool watch = node_idx < cgraph->n_nodes &&
                           std::strcmp(cgraph->nodes[node_idx]->name, "ffn_gate-47") == 0 &&
                           cgraph->nodes[node_idx]->ne[1] == 1 &&
                           is_equal(mul_mat_glu_ops, ops);
        const bool subgraph_ok = ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 });
        if (watch) {
            std::fprintf(stderr, "R38T01 PRED subgraph=%d names=%s,%s,%s ops=%s,%s,%s\\n",
                (int) subgraph_ok, cgraph->nodes[node_idx]->name,
                node_idx+1 < cgraph->n_nodes ? cgraph->nodes[node_idx+1]->name : "END",
                node_idx+2 < cgraph->n_nodes ? cgraph->nodes[node_idx+2]->name : "END",
                ggml_op_name(cgraph->nodes[node_idx]->op),
                node_idx+1 < cgraph->n_nodes ? ggml_op_name(cgraph->nodes[node_idx+1]->op) : "END",
                node_idx+2 < cgraph->n_nodes ? ggml_op_name(cgraph->nodes[node_idx+2]->op) : "END");
            if (!subgraph_ok) {
                for (int k = node_idx; k < node_idx+3 && k < cgraph->n_nodes; ++k) {
                    const ggml_tensor * n = cgraph->nodes[k];
                    int internal_uses = 0;
                    for (int j=k+1; j<node_idx+3 && j<cgraph->n_nodes; ++j)
                        for (int z=0; z<GGML_MAX_SRC; ++z)
                            if (cgraph->nodes[j]->src[z] == n) ++internal_uses;
                    std::fprintf(stderr, "R38T01 PRED subnode=%s flags=%u internal_uses=%d graph_uses=%d view=%s\\n",
                        n->name, (unsigned)n->flags, internal_uses, (int)ggml_node_get_use_count(cgraph,k),
                        n->view_src ? n->view_src->name : "NONE");
                }
            }
        }
        if (subgraph_ok) {
            const ggml_tensor * ffn_gate = cgraph->nodes[node_idx];
            const ggml_tensor * ffn_up   = cgraph->nodes[node_idx + 1];
            const ggml_tensor * glu      = cgraph->nodes[node_idx + 2];
            const bool shape_ok = ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu);
            if (watch) std::fprintf(stderr, "R38T01 PRED shape=%d\\n", (int)shape_ok);
            if (shape_ok) {
                int out_nodes[] = { node_idx + 2 };
                const bool range_ok = ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
                if (watch) std::fprintf(stderr, "R38T01 PRED range=%d\\n", (int)range_ok);
                return range_ok;
            }
        }
    }'''
RANGE='''                    if (!found) {
                        is_ok = false;
                        break;
                    }'''
RANGE_LOG='''                    if (!found) {
                        if (node_count == 3 && out_count == 1 &&
                            std::strcmp(cgraph->nodes[node_idx]->name, "ffn_gate-47") == 0 &&
                            std::strcmp(dst->name, "ffn_swiglu-47") == 0 &&
                            cgraph->nodes[node_idx]->ne[1] == 1) {
                            std::fprintf(stderr, "R38T01 PRED overlap dst=%s src=%s consumer=%s src_slot=%d\\n",
                                dst->name, src->name, cgraph->nodes[j]->name, src_idx);
                        }
                        is_ok = false;
                        break;
                    }'''
# Log the existing MMVF test only within the three-op branch. No extra decision call.
VEC='''            if (ggml_cuda_should_fuse_mul_mat_vec_f(up, gate)) {'''
VEC_LOG='''            const bool vec_ok = ggml_cuda_should_fuse_mul_mat_vec_f(up, gate);
            if (std::strcmp(glu->name, "ffn_swiglu-47") == 0 && glu->ne[1] == 1)
                std::fprintf(stderr, "R38T01 PRED mmvf=%d\\n", (int)vec_ok);
            if (vec_ok) {'''
def change(raw):
 s=base_change(raw).decode()
 assert s.count(OLD)==1 and s.count(RANGE)==1
 s=s.replace(OLD,NEW).replace(RANGE,RANGE_LOG)
 start=s.index('        } else if (ggml_cuda_can_fuse(cgraph, i, { op, op, GGML_OP_GLU }, {})) {')
 tail=s[start:];assert VEC in tail
 s=s[:start]+tail.replace(VEC,VEC_LOG,1)
 return s.encode()
if __name__=='__main__':
 src=P.Path(sys.argv[1]);dst=P.Path(sys.argv[2]);assert not dst.exists() and src.resolve()!=dst.resolve()
 dst.write_bytes(change(src.read_bytes()));print(hashlib.sha256(dst.read_bytes()).hexdigest())
