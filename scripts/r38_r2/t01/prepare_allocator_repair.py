"""Single local allocation-only lifetime candidate. No CUDA code change."""
import hashlib,pathlib as P,sys
PIN='d38c47d172c39f985fb4f4b0f5d12778294101db60da727fba4df11421aa3da0'
HELPER=r'''// R38 T01: only the exact Hy-MT3 L47 single-token F16 shared FFN triple.
// The existing CUDA guard is authoritative; never force fusion.
static struct ggml_tensor * r38_l47_input(const struct ggml_cgraph * graph, int i) {
    if (i < 0 || i + 2 >= graph->n_nodes) return NULL;
    struct ggml_tensor * gate = graph->nodes[i];
    struct ggml_tensor * up = graph->nodes[i+1];
    struct ggml_tensor * glu = graph->nodes[i+2];
    if (strcmp(gate->name, "ffn_gate-47") || strcmp(up->name, "ffn_up-47") ||
        strcmp(glu->name, "ffn_swiglu-47") ||
        gate->op != GGML_OP_MUL_MAT || up->op != GGML_OP_MUL_MAT ||
        glu->op != GGML_OP_GLU || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU ||
        ggml_get_op_params_i32(glu, 1) || glu->src[0] != gate || glu->src[1] != up ||
        !gate->src[0] || !up->src[0] || !gate->src[1] || gate->src[1] != up->src[1]) return NULL;
    struct ggml_tensor * norm = gate->src[1];
    if (strcmp(norm->name, "ffn_norm-47") || norm->op != GGML_OP_MUL ||
        norm->view_src || gate->view_src || up->view_src || glu->view_src ||
        norm->flags & (GGML_TENSOR_FLAG_INPUT | GGML_TENSOR_FLAG_OUTPUT) ||
        gate->flags & GGML_TENSOR_FLAG_OUTPUT || up->flags & GGML_TENSOR_FLAG_OUTPUT ||
        norm->type != GGML_TYPE_F32 || gate->type != GGML_TYPE_F32 ||
        up->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(norm) || !ggml_is_contiguous(gate) ||
        !ggml_is_contiguous(up) || !ggml_is_contiguous(glu) ||
        norm->ne[0] != 2048 || ggml_nrows(norm) != 1 ||
        gate->ne[0] != 768 || ggml_nrows(gate) != 1 ||
        !ggml_are_same_shape(gate, up) || !ggml_are_same_shape(gate, glu)) return NULL;
    for (int k=0; k<2; ++k) {
        const struct ggml_tensor * w = graph->nodes[i+k]->src[0];
        if (w->type != GGML_TYPE_F16 || w->ne[0] != 2048 || w->ne[1] != 768 ||
            w->ne[2] != 1 || w->ne[3] != 1 || !ggml_is_contiguous(w)) return NULL;
    }
    return norm;
}

static bool r38_cuda_buft(ggml_backend_buffer_type_t buft) {
    return buft && !ggml_backend_buft_is_host(buft) &&
        strncmp(ggml_backend_buft_name(buft), "CUDA", 4) == 0;
}

static bool r38_alloc_overlap(ggml_gallocr_t galloc, int a_id, struct buffer_address a, size_t an,
                              int b_id, struct buffer_address b, size_t bn) {
    if (a_id < 0 || b_id < 0 || a_id >= galloc->n_buffers || b_id >= galloc->n_buffers ||
        !an || !bn || a.chunk < 0 || b.chunk < 0 || a.offset == SIZE_MAX || b.offset == SIZE_MAX) return false;
    if (galloc->buf_tallocs[a_id] != galloc->buf_tallocs[b_id] || a.chunk != b.chunk) return false;
    return a.offset <= b.offset ? b.offset - a.offset < an : a.offset - b.offset < bn;
}

// Inspect ordinary allocation plan, never actual tensor data. No change unless
// the exact triple's destination would overlap its common activation.
static int r38_l47_conflict(ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * ids) {
    int match = -1;
    for (int i=0; i+2<graph->n_nodes; ++i) {
        struct ggml_tensor * norm = r38_l47_input(graph, i);
        if (!norm) continue;
        struct ggml_tensor * glu = graph->nodes[i+2];
        if (norm->data || norm->buffer || glu->data || glu->buffer) continue;
        const int id = get_node_buffer_id(ids, i);
        if (id < 0 || id >= galloc->n_buffers || !r38_cuda_buft(galloc->bufts[id]) ||
            id != get_node_buffer_id(ids,i+1) || id != get_node_buffer_id(ids,i+2)) continue;
        struct hash_node * a = ggml_gallocr_hash_get(galloc, norm);
        struct hash_node * b = ggml_gallocr_hash_get(galloc, glu);
        if (a->buffer_id != id || b->buffer_id != id) continue;
        if (!r38_alloc_overlap(galloc,id,a->addr,ggml_backend_buft_get_alloc_size(galloc->bufts[id],norm),
                                id,b->addr,ggml_backend_buft_get_alloc_size(galloc->bufts[id],glu))) continue;
        if (match >= 0) return -2; // ambiguous: do not execute a changed plan
        match = i;
    }
    return match;
}
'''
def change(raw):
 assert hashlib.sha256(raw).hexdigest()==PIN
 s=raw.decode()
 def sub(a,b):
  nonlocal s
  assert s.count(a)==1,a
  s=s.replace(a,b)
 a='static void ggml_gallocr_alloc_graph_impl(ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids) {'
 sub(a,HELPER+'\n'+a.replace('void ggml_gallocr','bool ggml_gallocr').replace('const int * leaf_buffer_ids)', 'const int * leaf_buffer_ids, int hold_gate)')+'\n    struct ggml_tensor * held = NULL;')
 # hold just before allocation of first consumer; source has already been allocated.
 a='''        // allocate node
        ggml_gallocr_allocate_node(galloc, node, buffer_id);'''
 sub(a,'''        // R38: extend allocator-only lifetime, not graph use count or flags.
        if (i == hold_gate) {
            held = r38_l47_input(graph, i);
            if (!held || !ggml_gallocr_is_own(galloc, held)) return false;
            struct hash_node * h = ggml_gallocr_hash_get(galloc, held);
            if (h->n_children != 2 || h->n_views != 0 || h->buffer_id != buffer_id) return false;
            ++h->n_children;
        }
'''+a+'''
        if (held && i == hold_gate + 2) {
            struct hash_node * h = ggml_gallocr_hash_get(galloc, held);
            if (h->n_children != 1 || h->n_views != 0 || !h->allocated) return false;
            --h->n_children;
            ggml_gallocr_free_node(galloc, held);
            held = NULL;
        }''')
 a='''    }
}

static bool ggml_gallocr_reserve_n_impl('''
 sub(a,'''    }
    return held == NULL;
}

static bool ggml_gallocr_reserve_n_impl(''')
 a='''    ggml_gallocr_alloc_graph_impl(galloc, graph, node_buffer_ids, leaf_buffer_ids);'''
 sub(a,'''    if (!ggml_gallocr_alloc_graph_impl(galloc, graph, node_buffer_ids, leaf_buffer_ids, -1)) return false;
    const int conflict = r38_l47_conflict(galloc, graph, node_buffer_ids);
    if (conflict == -2) return false;
    if (conflict >= 0) {
        for (int i = 0; i < galloc->n_buffers; i++) {
            ggml_dyn_tallocr_reset(galloc->buf_tallocs[i]);
        }
        if (!ggml_gallocr_alloc_graph_impl(galloc, graph, node_buffer_ids, leaf_buffer_ids, conflict) ||
            r38_l47_conflict(galloc, graph, node_buffer_ids) != -1) return false;
    }''')
 # Invalidate an old plan when it would alias the matching triple. Existing
 # size checks remain; CUDA guard stays unchanged for every execution.
 a='''        struct node_alloc * node_alloc = &galloc->node_allocs[i];

        if (!ggml_gallocr_node_needs_realloc'''
 sub(a,'''        struct node_alloc * node_alloc = &galloc->node_allocs[i];

        if (r38_l47_input(graph,i)) {
            const struct tensor_alloc * a = &node_alloc->src[1];
            const struct tensor_alloc * b = &galloc->node_allocs[i+2].dst;
            if (a->buffer_id >= 0 && a->buffer_id < galloc->n_buffers &&
                r38_cuda_buft(galloc->bufts[a->buffer_id]) &&
                r38_alloc_overlap(galloc,a->buffer_id,a->addr,a->size_max,b->buffer_id,b->addr,b->size_max)) return true;
        }

        if (!ggml_gallocr_node_needs_realloc''')
 return s.encode()
if __name__=='__main__':
 a,b=map(P.Path,sys.argv[1:]);assert not b.exists() and a.resolve()!=b.resolve()
 b.write_bytes(change(a.read_bytes()));print(hashlib.sha256(b.read_bytes()).hexdigest())
