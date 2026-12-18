// perf_fg4_probe.cpp - generated; V4 profiling probe. Do not edit build_ops here.
#define XNNLFG2_NO_MAIN
#include "xnnl_fg4_rt.cpp"

static int perf_build_ops(fg2_rt &R, uint32_t keep, int rep, int only) {
    int flat_layout = env_int("XNNLFG_FLAT_LAYOUT", LAYOUT_NHWC);
    int l2b = env_int("XNNLFG_L2B", R.l2b);
    int max_ops = env_int("XNNLFG_PREFIX", -1);
    for (size_t oi = 0; oi < R.P.ops.size(); oi++) {
        if (max_ops >= 0 && (int)oi >= max_ops) break;
        const fg2_op &op = R.P.ops[oi];
        if (only >= 0 && (int)oi != only) continue;
        {
            uint32_t kb = op.kind == OP_CONV ? 1u : op.kind == OP_QUANT ? 2u : op.kind == OP_CONCAT ? 4u : op.kind == OP_GATHER ? 8u : op.kind == OP_PAD ? 16u : op.kind == OP_ACT ? 32u : 0u;
            if (keep && !(keep & kb)) continue;
        }
        for (int rp = 0; rp < rep; rp++) {
        if (op.kind == OP_CONV) {
            if (op.a >= R.cp.size()) { fprintf(stderr, "op%zu bad conv\n", oi); return -1; }
            cplan &pl = R.cp[op.a];
            const fg2_tensor &tin = R.P.tensors[pl.in_t], &tout = R.P.tensors[pl.out_t];
            int r = A->conv_create(R.xh, R.sub, (uint32_t)l2b, pl.cd, pl.di, tva(R, tin),
                                   pl.dw, (void *)pl.w_buf.va, pl.epl, (void *)pl.sdp_buf.va,
                                   pl.dout, tva(R, tout));
            if (r) { fprintf(stderr, "op%zu conv_create %s -> %d\n", oi, pl.cp->name.c_str(), r); return -1; }
        } else if (op.kind == OP_ACT) {
            const fg2_tensor &ti = R.P.tensors[op.a], &to = R.P.tensors[op.out];
            if (ti.cls != CLS_NHWC || to.cls != CLS_NHWC || !ti.W ||
                ti.C != to.C || ti.H != to.H || ti.W != to.W ||
                ti.dtype != DT_HALF || to.dtype != DT_HALF) {
                fprintf(stderr, "op%zu act bad tensors\n", oi); return -1;
            }
            int dims[4] = {1, (int)ti.H, (int)ti.W, (int)ti.C};
            void *id = mkdesc(R, dims, 4, LAYOUT_NHWC, DT_HALF, "act_in");
            void *od = mkdesc(R, dims, 4, LAYOUT_NHWC, DT_HALF, "act_out");
            if (!id || !od) return -1;
            int r = A->activation(R.xh, R.sub, l2b, id, tva(R, ti), od, tva(R, to),
                                  (int)op.p0, 0);
            if (r) { fprintf(stderr, "op%zu activation -> %d\n", oi, r); return -1; }
        } else if (op.kind == OP_QUANT) {
            const fg2_tensor &ti = R.P.tensors[op.a], &to = R.P.tensors[op.out];
            const fg2_tensor &ts = R.P.tensors[op.p0], &tz = R.P.tensors[op.p1];
            if (ti.cls != CLS_NHWC || to.cls != CLS_NHWC || !ti.W ||
                ti.C != to.C || ti.H != to.H || ti.W != to.W ||
                ti.dtype != DT_HALF || (to.dtype != DT_INT8 && to.dtype != DT_UINT8) ||
                ts.cls != CLS_CONST || tz.cls != CLS_CONST || ts.bytes != 2 || tz.bytes != 1 ||
                tz.dtype != to.dtype) {
                fprintf(stderr, "op%zu quant bad tensors\n", oi); return -1;
            }
            int dims[4] = {1, (int)ti.H, (int)ti.W, (int)ti.C};
            int sdims[1] = {1};
            void *id = mkdesc(R, dims, 4, LAYOUT_NHWC, DT_HALF, "q_in");
            void *od = mkdesc(R, dims, 4, LAYOUT_NHWC, (int)to.dtype, "q_out");
            void *sd = mkdesc(R, sdims, 1, LAYOUT_NHWC, DT_HALF, "q_scale");
            void *zd = mkdesc(R, sdims, 1, LAYOUT_NHWC, (int)to.dtype, "q_zp");
            if (!id || !od || !sd || !zd) return -1;
            int r = A->quantize(R.xh, R.sub, (int)op.p2, (int)op.p3, (int)op.p4,
                                id, tva(R, ti), sd, tva(R, ts), zd, tva(R, tz),
                                od, tva(R, to));
            if (r) { fprintf(stderr, "op%zu quantize -> %d\n", oi, r); return -1; }
        } else if (op.kind == OP_GATHER) {
            const fg2_tensor &td = R.P.tensors[op.a], &ti = R.P.tensors[op.p0];
            const fg2_tensor &to = R.P.tensors[op.out];
            int crow = (int)op.p1, axis = (int)op.p2;
            int esz = tens_dtype_size((int)td.dtype);
            if (crow <= 0 || crow % esz || td.bytes % (uint64_t)crow ||
                ti.cls != CLS_CONST || ti.dtype != DT_INT32 || ti.bytes % 4 ||
                td.dtype != to.dtype) {
                fprintf(stderr, "op%zu gather bad sizes/dtypes\n", oi); return -1;
            }
            uint32_t D = (uint32_t)(td.bytes / crow);
            int row_elems = crow / esz;
            uint32_t K = (uint32_t)(ti.bytes / 4);
            if (to.bytes != (uint64_t)K * crow) {
                fprintf(stderr, "op%zu gather out bytes %llu != K*crow %llu\n", oi,
                        (unsigned long long)to.bytes, (unsigned long long)(uint64_t)K * crow);
                return -1;
            }
            int ddims[2] = {(int)D, row_elems};
            void *dd = mkdesc(R, ddims, 2, flat_layout, (int)td.dtype, "ga_data");
            if (!dd) return -1;
            // HW limit found by ops-graph: single Gather node only writes rows [0,65536)
            // and wraps indices mod 65536; split into K<=65536 chunks with offsets.
            const uint32_t CHUNK = 65536;
            uint64_t id_va = (uint64_t)tva(R, ti), out_va = (uint64_t)tva(R, to);
            for (uint32_t k0 = 0; k0 < K; k0 += CHUNK) {
                uint32_t kc = (K - k0 < CHUNK) ? (K - k0) : CHUNK;
                int idims[1] = {(int)kc};
                int odims[2] = {(int)kc, row_elems};
                void *id = mkdesc(R, idims, 1, LAYOUT_LINEAR, DT_INT32, "ga_ind");
                void *od = mkdesc(R, odims, 2, flat_layout, (int)to.dtype, "ga_out");
                if (!id || !od) return -1;
                int r = A->gather(R.xh, R.sub, axis, dd, (void *)tva(R, td),
                                  id, (void *)(id_va + (uint64_t)k0 * 4),
                                  od, (void *)(out_va + (uint64_t)k0 * crow));
                if (r) { fprintf(stderr, "op%zu gather(k0=%u kc=%u) -> %d\n", oi, k0, kc, r); return -1; }
            }
        } else if (op.kind == OP_CONCAT) {
            const fg2_tensor &ta = R.P.tensors[op.a], &tb = R.P.tensors[op.b];
            const fg2_tensor &to = R.P.tensors[op.out];
            const bool has_c = (op.p1 != 0xFFFFFFFFu);
            const fg2_tensor *tc = has_c ? &R.P.tensors[op.p1] : nullptr;
            int n = has_c ? 3 : 2;
            const fg2_tensor *ins[3] = {&ta, &tb, tc};
            int axis = (int)op.p0;
            if (to.cls != CLS_NHWC || to.dtype != DT_INT8 || (to.C & 3)) {
                fprintf(stderr, "op%zu concat bad output\n", oi); return -1;
            }
            int sumH = 0, sumC = 0;
            for (int i = 0; i < n; i++) {
                const fg2_tensor &ti = *ins[i];
                if (ti.cls != CLS_NHWC || ti.dtype != DT_INT8 || (ti.C & 3) ||
                    ti.W != to.W) {
                    fprintf(stderr, "op%zu concat bad input%d\n", oi, i); return -1;
                }
                sumH += (int)ti.H; sumC += (int)ti.C;
            }
            if (!(axis == 1 && sumH == (int)to.H && sumC == n * (int)to.C) &&
                !(axis == 3 && sumH == n * (int)to.H && sumC == (int)to.C)) {
                fprintf(stderr, "op%zu concat bad axis/shape\n", oi); return -1;
            }
            // int8 concat via rank-2 FLOAT raw-byte views.  Rank-4 large tensors
            // hit the xnnlConcat TMA planner (create rc=2 or FW timeout), while
            // rank-2 selects concatFloat_normal for any size (ops-graph probe).
            int cat_axis;
            int odims[2];
            void *ids[3] = {nullptr, nullptr, nullptr};
            void *iptrs[3] = {nullptr, nullptr, nullptr};
            if (axis == 3) {
                odims[0] = (int)(to.H * to.W); odims[1] = (int)(to.C / 4);
                cat_axis = 1;
            } else {
                odims[0] = (int)to.H; odims[1] = (int)(to.W * (to.C / 4));
                cat_axis = 0;
            }
            // NOTE: descriptor dims arrays must have distinct stack slots per input
            // (in-loop reuse of a single int dims[2] corrupted inputs; set_desc/desc
            // evidently does not deep-copy what it needs beyond the rank-2 values).
            int idims[3][2];
            static const char *in_names[3] = {"cat_a", "cat_b", "cat_c"};
            for (int i = 0; i < n; i++) {
                const fg2_tensor &ti = *ins[i];
                if (axis == 3) {
                    idims[i][0] = (int)(ti.H * ti.W); idims[i][1] = (int)(ti.C / 4);
                } else {
                    idims[i][0] = (int)ti.H; idims[i][1] = (int)(ti.W * (ti.C / 4));
                }
            }
            void *od = mkdesc(R, odims, 2, LAYOUT_NHWC, DT_FLOAT, "cat_out");
            if (!od) return -1;
            for (int i = 0; i < n; i++) {
                ids[i] = mkdesc(R, idims[i], 2, LAYOUT_NHWC, DT_FLOAT, in_names[i]);
                iptrs[i] = tva(R, *ins[i]);
                if (!ids[i]) return -1;
            }
            int arg8 = env_int("XNNLFG3_CONCAT_ARG8", 0);
            int r;
            if (n == 3) {
                // libxnnl 的 3 输入 concat 节点一旦之后还有节点创建，其输出会被破坏
                // （设备实测：n=3 concat 后建任何 conv 节点都会令 concat 输出错误）。
                // 用临时 scratch buffer 拆成两次 2 输入 concat（dev 验证逐字节正确）。
                static std::vector<buf_t> g_cat_scratch;
                g_cat_scratch.push_back(buf_t());
                buf_t &sb = g_cat_scratch.back();
                int sH = (int)(ta.H + tb.H), sC = (int)(ta.C + tb.C);
                uint64_t sbytes = (uint64_t)(axis == 3 ? (uint64_t)to.H * to.W : (uint64_t)sH * to.W * to.C) * (uint64_t)(axis == 3 ? sC : 1);
                char snm[48]; snprintf(snm, sizeof snm, "cat_scratch%zu", oi);
                if (buf_alloc(R.dev, &sb, sbytes, snm)) return -1;
                int s1_odims[2], s1_idims[2][2], s2_tdims[2];
                void *s1_ids[2], *s1_ptrs[2];
                for (int i = 0; i < 2; i++) {
                    const fg2_tensor &ti = (i == 0) ? ta : tb;
                    if (axis == 3) { s1_idims[i][0] = (int)(ti.H * ti.W); s1_idims[i][1] = (int)(ti.C / 4); }
                    else { s1_idims[i][0] = (int)ti.H; s1_idims[i][1] = (int)(ti.W * (ti.C / 4)); }
                    s1_ids[i] = mkdesc(R, s1_idims[i], 2, LAYOUT_NHWC, DT_FLOAT, i == 0 ? "cat_s1a" : "cat_s1b");
                    s1_ptrs[i] = tva(R, ti);
                    if (!s1_ids[i]) return -1;
                }
                if (axis == 3) {
                    s1_odims[0] = (int)(to.H * to.W); s1_odims[1] = (int)(sC / 4);
                    s2_tdims[0] = (int)(to.H * to.W); s2_tdims[1] = (int)(sC / 4);
                } else {
                    s1_odims[0] = sH; s1_odims[1] = (int)odims[1];
                    s2_tdims[0] = sH; s2_tdims[1] = (int)odims[1];
                }
                void *s1_od = mkdesc(R, s1_odims, 2, LAYOUT_NHWC, DT_FLOAT, "cat_s1o");
                void *s2_id = mkdesc(R, s2_tdims, 2, LAYOUT_NHWC, DT_FLOAT, "cat_s2t");
                if (!s1_od || !s2_id) return -1;
                r = A->concat(R.xh, R.sub, cat_axis, s1_od, (void *)sb.va, s1_ids, s1_ptrs, 2, arg8);
                if (r) { fprintf(stderr, "op%zu concat(n3 split1) -> %d\n", oi, r); return -1; }
                void *ids2[2] = {s2_id, ids[2]};
                void *ptrs2[2] = {(void *)sb.va, iptrs[2]};
                r = A->concat(R.xh, R.sub, cat_axis, od, tva(R, to), ids2, ptrs2, 2, arg8);
                if (r) { fprintf(stderr, "op%zu concat(n3 split2) -> %d\n", oi, r); return -1; }
            } else {
                r = A->concat(R.xh, R.sub, cat_axis, od, tva(R, to), ids, iptrs, n, arg8);
                if (r) { fprintf(stderr, "op%zu concat(n=%d) -> %d\n", oi, n, r); return -1; }
            }
        } else if (op.kind == OP_PAD) {
            const fg2_tensor &ti = R.P.tensors[op.a], &to = R.P.tensors[op.out];
            uint32_t padh = op.p0;
            if (ti.cls != CLS_NHWC || to.cls != CLS_NHWC || ti.dtype != DT_HALF ||
                to.dtype != DT_HALF || ti.H + padh != to.H || ti.W != to.W || ti.C != to.C) {
                fprintf(stderr, "op%zu pad bad tensors\n", oi); return -1;
            }
            int idims[4] = {1, (int)ti.H, (int)ti.W, (int)ti.C};
            int odims[4] = {1, (int)to.H, (int)to.W, (int)to.C};
            void *id = mkdesc(R, idims, 4, LAYOUT_NHWC, DT_HALF, "pad_in");
            void *od = mkdesc(R, odims, 4, LAYOUT_NHWC, DT_HALF, "pad_out");
            if (!id || !od) return -1;
            void *pd = nullptr;
            int r = A->create_pad_desc(&pd);
            if (r || !pd) { fprintf(stderr, "op%zu create_pad_desc -> %d\n", oi, r); return -1; }
            int64_t pads[2] = {0, (int64_t)padh};
            int64_t axes[1] = {1};
            uint16_t zero = 0;
            r = A->set_pad_desc(pd, pads, 2, axes, 1, &zero, 1, 3);
            if (r) { fprintf(stderr, "op%zu set_pad_desc -> %d\n", oi, r); return -1; }
            r = A->pad_create(R.xh, R.sub, pd, id, tva(R, ti), od, tva(R, to));
            if (r) { fprintf(stderr, "op%zu pad_create -> %d\n", oi, r); return -1; }
            R.keep_pad.push_back(pd);
        } else {
            fprintf(stderr, "op%zu unknown kind %u\n", oi, op.kind); return -1;
        }
        }
    }
    return 0;
}

// ---------------------------------------------------------------------------
// perf_fg4_probe: V4 (xnnl_fg4_rt) profiling / option-sweep probe.
// modes: full | solo | kinds | cu | setperf | extras | prof | async
// ---------------------------------------------------------------------------
#include <algorithm>

static long long read_ll_file(const char *path, long long dflt) {
    FILE *f = fopen(path, "r");
    if (!f) return dflt;
    long long v = dflt;
    if (fscanf(f, "%lld", &v) != 1) v = dflt;
    fclose(f);
    return v;
}
static long long npu_cur_hz() { return read_ll_file("/sys/class/devfreq/npu_freq/cur_freq", -1); }

static void md5_hex(const void *data, size_t len, char out[33]) {
    static const uint32_t K[64] = {0xd76aa478u,0xe8c7b756u,0x242070dbu,0xc1bdceeeu,0xf57c0fafu,0x4787c62au,0xa8304613u,0xfd469501u,0x698098d8u,0x8b44f7afu,0xffff5bb1u,0x895cd7beu,0x6b901122u,0xfd987193u,0xa679438eu,0x49b40821u,0xf61e2562u,0xc040b340u,0x265e5a51u,0xe9b6c7aau,0xd62f105du,0x02441453u,0xd8a1e681u,0xe7d3fbc8u,0x21e1cde6u,0xc33707d6u,0xf4d50d87u,0x455a14edu,0xa9e3e905u,0xfcefa3f8u,0x676f02d9u,0x8d2a4c8au,0xfffa3942u,0x8771f681u,0x6d9d6122u,0xfde5380cu,0xa4beea44u,0x4bdecfa9u,0xf6bb4b60u,0xbebfbc70u,0x289b7ec6u,0xeaa127fau,0xd4ef3085u,0x04881d05u,0xd9d4d039u,0xe6db99e5u,0x1fa27cf8u,0xc4ac5665u,0xf4292244u,0x432aff97u,0xab9423a7u,0xfc93a039u,0x655b59c3u,0x8f0ccc92u,0xffeff47du,0x85845dd1u,0x6fa87e4fu,0xfe2ce6e0u,0xa3014314u,0x4e0811a1u,0xf7537e82u,0xbd3af235u,0x2ad7d2bbu,0xeb86d391u};
    static const uint32_t SH[64] = {7,12,17,22,7,12,17,22,7,12,17,22,7,12,17,22,5,9,14,20,5,9,14,20,5,9,14,20,5,9,14,20,4,11,16,23,4,11,16,23,4,11,16,23,4,11,16,23,6,10,15,21,6,10,15,21,6,10,15,21,6,10,15,21};
    uint32_t h0 = 0x67452301u, h1 = 0xefcdab89u, h2 = 0x98badcfeu, h3 = 0x10325476u;
    size_t nblk = (len + 8) / 64 + 1;
    std::vector<uint8_t> m(nblk * 64, 0);
    if (len) memcpy(m.data(), data, len);
    m[len] = 0x80;
    uint64_t bits = (uint64_t)len * 8;
    for (int i = 0; i < 8; i++) m[nblk * 64 - 8 + i] = (uint8_t)(bits >> (8 * i));
    for (size_t off = 0; off < nblk * 64; off += 64) {
        uint32_t M[16];
        for (int i = 0; i < 16; i++) M[i] = (uint32_t)m[off + 4*i] | ((uint32_t)m[off + 4*i + 1] << 8) | ((uint32_t)m[off + 4*i + 2] << 16) | ((uint32_t)m[off + 4*i + 3] << 24);
        uint32_t a = h0, b = h1, c = h2, d = h3;
        for (int i = 0; i < 64; i++) {
            uint32_t f, g;
            if (i < 16) { f = (b & c) | (~b & d); g = (uint32_t)i; }
            else if (i < 32) { f = (d & b) | (~d & c); g = (uint32_t)((5*i + 1) & 15); }
            else if (i < 48) { f = b ^ c ^ d; g = (uint32_t)((3*i + 5) & 15); }
            else { f = c ^ (b | ~d); g = (uint32_t)((7*i) & 15); }
            uint32_t tmp = d; d = c; c = b;
            uint32_t x = (a + f + K[i] + M[g]);
            b = b + ((x << SH[i]) | (x >> (32 - SH[i])));
            a = tmp;
        }
        h0 += a; h1 += b; h2 += c; h3 += d;
    }
    uint32_t hh[4] = {h0, h1, h2, h3};
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) {
        out[8*i + 2*j] = "0123456789abcdef"[(hh[i] >> (8*j + 4)) & 15];
        out[8*i + 2*j + 1] = "0123456789abcdef"[(hh[i] >> (8*j)) & 15];
    }
    out[32] = 0;
}

struct st { double mn = -1, md = -1, avg = -1; };
static st calc(std::vector<double> v) {
    st s; if (v.empty()) return s;
    std::sort(v.begin(), v.end());
    s.mn = v.front(); s.md = v[v.size() / 2];
    double a = 0; for (double x : v) a += x; s.avg = a / v.size();
    return s;
}

static int g_argc; static char **g_argv;
static const char *arg_s(const char *k, const char *d) {
    for (int i = 1; i + 1 < g_argc; i++) if (!strcmp(g_argv[i], k)) return g_argv[i + 1];
    return d;
}
static int arg_i(const char *k, int d) { const char *s = arg_s(k, nullptr); return s ? atoi(s) : d; }

static int (*p_add_ts)(void **, void *, uint32_t, void *);
static int (*p_add_perf)(void **, void *, uint32_t, void *);
static int (*p_add_barrier)(void **, void *, uint32_t, void *);
static int (*p_add_nop)(void **, void *, uint32_t);
static int (*p_set_dmasplit)(void *, uint32_t);
static int (*p_set_def_perf)(int, void *);
static int (*p_prof_create)(void *, void *, void **);
static int (*p_prof_start)(void *);
static int (*p_prof_stop)(void *);
static int (*p_prof_tofile)(void *, const char *, uint32_t);
static int (*p_prof_destroy)(void *);
static int (*p_async)(void **, uint32_t, midaLaunchConfig *, void *);
static void load_extra() {
    void *h = g_hnumd;
    if (!h) h = dlopen("/vendor/lib64/libxnumd.so", RTLD_NOW | RTLD_GLOBAL);
    p_add_ts = (int (*)(void **, void *, uint32_t, void *))dlsym(h, "midaSubgraphAddTimeStampNode");
    p_add_perf = (int (*)(void **, void *, uint32_t, void *))dlsym(h, "midaSubgraphAddPerfNode");
    p_add_barrier = (int (*)(void **, void *, uint32_t, void *))dlsym(h, "midaSubgraphAddBarrierNode");
    p_add_nop = (int (*)(void **, void *, uint32_t))dlsym(h, "midaSubgraphAddNopNode");
    p_set_dmasplit = (int (*)(void *, uint32_t))dlsym(h, "midaSubgraphSetDMASplitMode");
    p_set_def_perf = (int (*)(int, void *))dlsym(h, "midaDeviceSetDefaultPerformance");
    p_prof_create = (int (*)(void *, void *, void **))dlsym(h, "midaProfilerCreate");
    p_prof_start = (int (*)(void *))dlsym(h, "midaProfilerStart");
    p_prof_stop = (int (*)(void *))dlsym(h, "midaProfilerStop");
    p_prof_tofile = (int (*)(void *, const char *, uint32_t))dlsym(h, "midaProfilerToFile");
    p_prof_destroy = (int (*)(void *))dlsym(h, "midaProfilerDestroy");
    p_async = (int (*)(void **, uint32_t, midaLaunchConfig *, void *))dlsym(h, "midaStreamLaunchSubgraphsAsync");
}

static int readf(const char *p, std::vector<uint8_t> &v) {
    FILE *f = fopen(p, "rb"); if (!f) { fprintf(stderr, "open %s failed\n", p); return -1; }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    v.resize((size_t)n);
    if (n && fread(v.data(), 1, (size_t)n, f) != (size_t)n) { fclose(f); return -1; }
    fclose(f); return 0;
}
static void stage_input(fg2_rt &R, const std::vector<uint8_t> &in) {
    const fg2_tensor &tin = R.P.tensors[R.P.input_id];
    buf_t &bin = R.P.bufs[tin.buf_id];
    uint32_t H = R.P.H, W = R.P.W, H0 = (H + 3) & ~3u;
    cache_begin(tin, bin, nullptr);
    uint8_t *tp = (uint8_t *)tcpu(R, tin);
    if (H0 > H) memset(tp + (size_t)H * W * 16, 0, (size_t)(H0 - H) * W * 16);
    size_t want = (size_t)H * W * 16;
    if (in.size() < want) { fprintf(stderr, "input too small %zu < %zu\n", in.size(), want); }
    else for (uint32_t y = 0; y < H; y++) memcpy(tp + (size_t)y * W * 16, in.data() + (size_t)y * W * 16, (size_t)W * 16);
    cache_end(tin, bin, nullptr);
}
static void read_out(fg2_rt &R, std::vector<uint8_t> &out, uint32_t rows) {
    const fg2_tensor &tout = R.P.tensors[R.P.output_id];
    buf_t &bout = R.P.bufs[tout.buf_id];
    out.resize((size_t)rows * R.P.W * 16);
    cache_begin(tout, bout, nullptr);
    memcpy(out.data(), tcpu(R, tout), out.size());
    cache_end(tout, bout, nullptr);
}
static std::vector<uint8_t> g_in;
static int g_have_in = 0;
static void zero_arena(fg2_rt &R) {
    if (!env_int("PERF_ZERO_ARENA", 1)) return;
    if (R.P.bufs.size() < 2) return;
    buf_write(R.P.bufs[1], nullptr, (size_t)R.P.bufs[1].bytes);
}
static void fill_lc(midaLaunchConfig &lc) {
    memset(&lc, 0, sizeof lc);
    lc.cu_num = (uint32_t)env_int("O3NPU_CU", 2);
    lc.performance_level = (uint32_t)env_int("O3NPU_PERF", 2);
    lc.ddr_ratio = 1.0f;
    lc.fw_timeout = (uint32_t)env_int("XNNLFG_TIMEOUT", 10000);
    lc.name = "fsr412_lite_fg4";
}

static int setup_state(fg2_rt &R, const char *plan, double *init_ms, int *nops) {
    double t0 = now_ms();
    int rc = fg2_setup(R, plan, nullptr, nullptr, nullptr, nullptr, nullptr);
    if (rc) { fprintf(stderr, "fg2_setup rc=%d\n", rc); return rc; }
    load_extra();
    if (init_ms) *init_ms = now_ms() - t0;
    if (nops) *nops = (int)R.P.ops.size();
    return 0;
}
static int g_dmasplit = -1;
static int do_instantiate(fg2_rt &R) {
    if (g_dmasplit >= 0 && p_set_dmasplit) {
        int r = p_set_dmasplit(R.sub, (uint32_t)g_dmasplit);
        printf("  SetDMASplitMode(%d) -> %d\n", g_dmasplit, r);
    }
    midaSubgraphExecParams ep; memset(&ep, 0, sizeof ep);
    ep.l2bSize = (uint32_t)env_int("XNNLFG_L2B", 0);
    ep.vaSize = (uint32_t)env_int("XNNLFG_VA", 0);
    ep.regFenceFlag = (uint32_t)env_int("XNNLFG_FENCE", 0);
    int rc = A->sub_instantiate(&R.exec, R.sub, &ep);
    if (rc || !R.exec) { fprintf(stderr, "sub_instantiate rc=%d\n", rc); return -1; }
    return 0;
}
static int rebuild_pre(fg2_rt &R, uint32_t keep, int rep, int only) {
    if (R.exec) { A->sub_exec_destroy(R.exec); R.exec = nullptr; }
    if (R.sub) { A->sub_destroy(R.sub); R.sub = nullptr; }
    if (A->sub_create(&R.sub, R.dev, nullptr) || !R.sub) { fprintf(stderr, "sub_create failed\n"); return -1; }
    if (perf_build_ops(R, keep, rep, only)) { fprintf(stderr, "perf_build_ops failed\n"); return -1; }
    return 0;
}
static int rebuild(fg2_rt &R, uint32_t keep, int rep, int only) {
    if (rebuild_pre(R, keep, rep, only)) return -1;
    return do_instantiate(R);
}
static int count_ops(const fg2_rt &R, uint32_t keep, int rep, int only, int *xnnl, int *mida) {
    int xn = 0, md = 0;
    for (int oi = 0; oi < (int)R.P.ops.size(); oi++) {
        if (only >= 0 && oi != only) continue;
        const fg2_op &o = R.P.ops[oi];
        uint32_t kb = o.kind == OP_CONV ? 1u : o.kind == OP_QUANT ? 2u : o.kind == OP_CONCAT ? 4u : o.kind == OP_GATHER ? 8u : o.kind == OP_PAD ? 16u : o.kind == OP_ACT ? 32u : 0u;
        if (keep && !(keep & kb)) continue;
        int n = 1, extra = (o.kind == OP_CONV) ? 1 : 0;
        if (o.kind == OP_GATHER) { uint32_t K = (uint32_t)(R.P.tensors[o.p0].bytes / 4); n = (int)((K + 65535u) / 65536u); }
        xn += n * rep; md += (n + extra) * rep;
    }
    if (xnnl) *xnnl = xn;
    if (mida) *mida = md;
    return 0;
}
static const char *kname(uint32_t k) {
    switch (k) { case OP_CONV: return "CONV"; case OP_ACT: return "ACT"; case OP_QUANT: return "QUANT";
        case OP_GATHER: return "GATHER"; case OP_PAD: return "PAD"; case OP_CONCAT: return "CONCAT"; default: return "?"; }
}
static int launch_series(fg2_rt &R, int warm, int reps, st &s, int *lr_out, std::vector<double> *raw) {
    int lr = 0;
    for (int i = 0; i < warm; i++) { if (g_have_in) stage_input(R, g_in); lr = launch_exec(R); if (lr) { if (lr_out) *lr_out = lr; return -1; } }
    std::vector<double> v;
    for (int i = 0; i < reps; i++) { if (g_have_in) stage_input(R, g_in); double t0 = now_ms(); lr = launch_exec(R); double dt = now_ms() - t0; v.push_back(dt); if (lr) break; }
    s = calc(v);
    if (raw) *raw = v;
    if (lr_out) *lr_out = lr;
    return lr ? -1 : 0;
}
static int verify_golden(fg2_rt &R, const char *golden, uint32_t rows, char md5out[33], long long *mism) {
    std::vector<uint8_t> out; read_out(R, out, rows);
    md5_hex(out.data(), out.size(), md5out);
    if (mism) *mism = -1;
    if (!golden) return 0;
    std::vector<uint8_t> g;
    if (readf(golden, g)) return -1;
    long long mm = 0;
    if (g.size() != out.size()) mm = 999999999;
    size_t n = std::min(out.size(), g.size());
    int pr = 0;
    for (size_t i = 0; i < n; i++) if (out[i] != g[i]) { if (pr < 12) printf("  mism[%zu] got=%02x exp=%02x\n", i, out[i], g[i]); pr++; mm++; }
    if (mism) *mism = mm;
    return mm == 0 ? 0 : 1;
}

static int mode_full() {
    const char *plan = arg_s("--plan", nullptr);
    if (!plan) { fprintf(stderr, "--plan required\n"); return 2; }
    const char *inp = arg_s("--input", nullptr), *gold = arg_s("--golden", nullptr);
    int reps = arg_i("--reps", 5), warm = arg_i("--warm", 2);
    int cu = arg_i("--cu", -1), perf = arg_i("--perf", -1), prefix = arg_i("--prefix", -2), spin_ms = arg_i("--spin", 0);
    if (cu >= 0) { char b[16]; snprintf(b, sizeof b, "%d", cu); setenv("O3NPU_CU", b, 1); }
    if (perf >= 0) { char b[16]; snprintf(b, sizeof b, "%d", perf); setenv("O3NPU_PERF", b, 1); }
    if (prefix >= -1) { char b[16]; snprintf(b, sizeof b, "%d", prefix); setenv("XNNLFG_PREFIX", b, 1); }
    int eff_prefix = env_int("XNNLFG_PREFIX", -1);
    fg2_rt R; double tinit = 0; int nops = 0;
    if (setup_state(R, plan, &tinit, &nops)) return 2;
    long long f0 = npu_cur_hz();
    if (inp) { if (readf(inp, g_in)) return 2; g_have_in = 1; stage_input(R, g_in); }
    else zero_arena(R);
    st s; int lr = 0; std::vector<double> raw;
    if (spin_ms > 0) {
        std::vector<double> v; double te = now_ms() + spin_ms; int cnt = 0;
        while (now_ms() < te) { double t0 = now_ms(); lr = launch_exec(R); double dt = now_ms() - t0; if (lr) break; v.push_back(dt); cnt++; }
        s = calc(v); raw = v;
        printf("FULL spin %d ms launches=%d\n", spin_ms, cnt);
    } else {
        launch_series(R, warm, reps, s, &lr, &raw);
    }
    char md5[33] = ""; long long mism = -2; int vrc = -1;
    if (eff_prefix < 0) {
        if (gold) vrc = verify_golden(R, gold, R.P.H, md5, &mism);
        else { std::vector<uint8_t> o; read_out(R, o, R.P.H); md5_hex(o.data(), o.size(), md5); vrc = 0; mism = -1; }
    }
    int xn = 0, md = 0;
    if (eff_prefix >= 0) {
        for (int i = 0; i < eff_prefix && i < nops; i++) {
            const fg2_op &o = R.P.ops[i];
            int n = (o.kind == OP_GATHER) ? (int)(((uint32_t)(R.P.tensors[o.p0].bytes / 4) + 65535u) / 65536u) : 1;
            xn += n; md += n + (o.kind == OP_CONV ? 1 : 0);
        }
    } else count_ops(R, 0xffffffffu, 1, -1, &xn, &md);
    printf("FULL prefix=%d cu=%d perf=%d ops=%d xnnl=%d mida_est=%d lr=%d min=%.3f med=%.3f avg=%.3f reps=%zu md5=%s verify=%d mism=%lld f0=%lld f1=%lld init=%.1f\n",
           eff_prefix, env_int("O3NPU_CU", 2), env_int("O3NPU_PERF", 2), nops, xn, md, lr, s.mn, s.md, s.avg, raw.size(), md5, vrc, mism, f0, npu_cur_hz(), tinit);
    if (arg_i("--dump-reps", 0)) for (size_t i = 0; i < raw.size(); i++) printf("  rep%zu=%.3f\n", i, raw[i]);
    return lr ? 3 : 0;
}

static int mode_solo() {
    const char *plan = arg_s("--plan", nullptr);
    if (!plan) { fprintf(stderr, "--plan required\n"); return 2; }
    int reps = arg_i("--reps", 7), warm = arg_i("--warm", 1);
    int pmin = arg_i("--pmin", 0), pmax = arg_i("--pmax", -1);
    unsetenv("XNNLFG_PREFIX");
    fg2_rt R; double tinit = 0; int nops = 0;
    if (setup_state(R, plan, &tinit, &nops)) return 2;
    zero_arena(R);
    if (pmax < 0 || pmax > nops) pmax = nops;
    printf("SOLO plan=%s nops=%d reps=%d warm=%d cu=%d perf=%d f0=%lld\n", plan, nops, reps, warm, env_int("O3NPU_CU", 2), env_int("O3NPU_PERF", 2), npu_cur_hz());
    for (int oi = pmin; oi < pmax; oi++) {
        if (rebuild(R, 0, 1, oi)) { printf("SOLO op=%d build FAILED\n", oi); break; }
        st s; int lr = 0;
        launch_series(R, warm, reps, s, &lr, nullptr);
        int xn = 0, md = 0; count_ops(R, 0, 1, oi, &xn, &md);
        printf("SOLO op=%2d kind=%-6s xnnl=%d mida=%d min=%.3f med=%.3f avg=%.3f lr=%d\n", oi, kname(R.P.ops[oi].kind), xn, md, s.mn, s.md, s.avg, lr);
        fflush(stdout);
        if (lr) break;
    }
    return 0;
}

static int mode_kinds() {
    const char *plan = arg_s("--plan", nullptr);
    if (!plan) { fprintf(stderr, "--plan required\n"); return 2; }
    unsetenv("XNNLFG_PREFIX");
    int reps = arg_i("--reps", 15), warm = arg_i("--warm", 1);
    struct cfg { const char *nm; uint32_t keep; int rep; };
    static const cfg list[] = {
        {"conv1x", 1, 1}, {"conv2x", 1, 2}, {"conv3x", 1, 3},
        {"quant1x", 2, 1}, {"quant2x", 2, 2}, {"quant4x", 2, 4},
        {"concat1x", 4, 1}, {"concat2x", 4, 2}, {"concat4x", 4, 4},
        {"gather1x", 8, 1}, {"gather8x", 8, 8}, {"gather32x", 8, 32},
        {"conv+quant", 3, 1}, {"conv+concat", 5, 1}, {"conv+gather", 9, 1},
        {"concat+quant", 6, 1}, {"all1x", 15, 1}, {"all2x", 15, 2}, {"all3x", 15, 3},
    };
    fg2_rt R; double tinit = 0; int nops = 0;
    if (setup_state(R, plan, &tinit, &nops)) return 2;
    zero_arena(R);
    printf("KINDS plan=%s nops=%d reps=%d warm=%d cu=%d perf=%d f0=%lld\n", plan, nops, reps, warm, env_int("O3NPU_CU", 2), env_int("O3NPU_PERF", 2), npu_cur_hz());
    for (size_t i = 0; i < sizeof(list)/sizeof(list[0]); i++) {
        if (rebuild(R, list[i].keep, list[i].rep, -1)) { printf("KINDS %s build FAILED\n", list[i].nm); continue; }
        st s; int lr = 0; launch_series(R, warm, reps, s, &lr, nullptr);
        int xn = 0, md = 0; count_ops(R, list[i].keep, list[i].rep, -1, &xn, &md);
        printf("KIND %-14s rep=%d xnnl=%3d mida_est=%3d min=%.3f med=%.3f avg=%.3f lr=%d\n", list[i].nm, list[i].rep, xn, md, s.mn, s.md, s.avg, lr);
        fflush(stdout);
        if (lr) break;
    }
    return 0;
}

static int mode_cu() {
    const char *plan = arg_s("--plan", nullptr);
    if (!plan) { fprintf(stderr, "--plan required\n"); return 2; }
    unsetenv("XNNLFG_PREFIX");
    const char *cus = arg_s("--cus", "1,2,3,4,5,6,7,8,0");
    const char *perfs = arg_s("--perfs", "0,1,2");
    int reps = arg_i("--reps", 7), warm = arg_i("--warm", 1);
    fg2_rt R; double tinit = 0; int nops = 0;
    if (setup_state(R, plan, &tinit, &nops)) return 2;
    zero_arena(R);
    printf("CU plan=%s nops=%d reps=%d warm=%d f0=%lld\n", plan, nops, reps, warm, npu_cur_hz());
    for (const char *pc = perfs; *pc; ) {
        while (*pc == ',') pc++;
        if (!*pc) break;
        char *end = nullptr; int pv = (int)strtol(pc, &end, 10); pc = end;
        for (const char *cc = cus; *cc; ) {
            while (*cc == ',') cc++;
            if (!*cc) break;
            char *ce = nullptr; int cv = (int)strtol(cc, &ce, 10); cc = ce;
            char b[16]; snprintf(b, sizeof b, "%d", cv); setenv("O3NPU_CU", b, 1);
            snprintf(b, sizeof b, "%d", pv); setenv("O3NPU_PERF", b, 1);
            st s; int lr = 0; launch_series(R, warm, reps, s, &lr, nullptr);
            printf("CU cu=%d perf=%d lr=%d min=%.3f med=%.3f avg=%.3f f1=%lld\n", cv, pv, lr, s.mn, s.md, s.avg, npu_cur_hz());
            fflush(stdout);
        }
    }
    return 0;
}

static int mode_setperf() {
    const char *plan = arg_s("--plan", nullptr);
    if (!plan) { fprintf(stderr, "--plan required\n"); return 2; }
    unsetenv("XNNLFG_PREFIX");
    int reps = arg_i("--reps", 7), warm = arg_i("--warm", 1), spin_ms = arg_i("--spin", 0);
    fg2_rt R; double tinit = 0; int nops = 0;
    if (setup_state(R, plan, &tinit, &nops)) return 2;
    { const char *inp = arg_s("--input", nullptr);
      if (inp) { if (readf(inp, g_in)) return 2; g_have_in = 1; stage_input(R, g_in); }
      else zero_arena(R); }
    const char *gold = arg_s("--golden", nullptr);
    const char *modes = arg_s("--modes", "012345");
    if (!p_set_def_perf) { fprintf(stderr, "midaDeviceSetDefaultPerformance missing\n"); return 2; }
    printf("SETPERF plan=%s nops=%d f0=%lld cu=%d perf=%d\n", plan, nops, npu_cur_hz(), env_int("O3NPU_CU", 2), env_int("O3NPU_PERF", 2));
    for (int m = 0; m <= 5; m++) {
        if (!strchr(modes, '0' + m)) continue;
        int rc = p_set_def_perf(m, R.dev);
        long long fa = npu_cur_hz();
        st s; int lr = 0;
        if (spin_ms > 0) {
            std::vector<double> v; double te = now_ms() + spin_ms;
            while (now_ms() < te) { if (g_have_in) stage_input(R, g_in); double t0 = now_ms(); lr = launch_exec(R); double dt = now_ms() - t0; if (lr) break; v.push_back(dt); }
            s = calc(v);
        } else launch_series(R, warm, reps, s, &lr, nullptr);
        char md5[33] = ""; long long mism = -1; int vrc = -1;
        if (!lr && gold) vrc = verify_golden(R, gold, R.P.H, md5, &mism);
        printf("SETPERF mode=%d rc=%d f_after_set=%lld lr=%d min=%.3f med=%.3f avg=%.3f f1=%lld verify=%d mism=%lld md5=%s\n", m, rc, fa, lr, s.mn, s.md, s.avg, npu_cur_hz(), vrc, mism, md5);
        fflush(stdout);
    }
    int rc0 = p_set_def_perf(0, R.dev);
    printf("SETPERF restore mode=0 rc=%d f=%lld\n", rc0, npu_cur_hz());
    return 0;
}


static int mode_sweep() {
    const char *plan = arg_s("--plan", nullptr);
    if (!plan) { fprintf(stderr, "--plan required\n"); return 2; }
    unsetenv("XNNLFG_PREFIX");
    int reps = arg_i("--reps", 7), warm = arg_i("--warm", 1);
    const char *inp = arg_s("--input", nullptr), *gold = arg_s("--golden", nullptr);
    fg2_rt R; double tinit = 0; int nops = 0;
    if (setup_state(R, plan, &tinit, &nops)) return 2;
    if (!inp) zero_arena(R);
    else { if (readf(inp, g_in)) return 2; g_have_in = 1; stage_input(R, g_in); }
    printf("SWEEP plan=%s nops=%d reps=%d warm=%d f0=%lld\n", plan, nops, reps, warm, npu_cur_hz());
    struct cf { const char *nm; const char *k; const char *v; int dma; };
    static const cf list[] = {
        {"base", nullptr, nullptr, -1},
        {"dma0", nullptr, nullptr, 0}, {"dma1", nullptr, nullptr, 1}, {"dma2", nullptr, nullptr, 2},
        {"l2b64k", "XNNLFG_L2B", "65536", -1}, {"l2b256k", "XNNLFG_L2B", "262144", -1},
        {"l2b1m", "XNNLFG_L2B", "1048576", -1},
        {"va64k", "XNNLFG_VA", "65536", -1}, {"va1m", "XNNLFG_VA", "1048576", -1},
        {"fence1", "XNNLFG_FENCE", "1", -1},
        {"flat0", "XNNLFG_FLAT_LAYOUT", "0", -1},
    };
    for (size_t i = 0; i < sizeof(list)/sizeof(list[0]); i++) {
        const cf &c = list[i];
        if (c.k) setenv(c.k, c.v, 1);
        g_dmasplit = c.dma;
        if (rebuild(R, 0xffffffffu, 1, -1)) { printf("SWEEP %-8s build FAILED\n", c.nm); if (c.k) unsetenv(c.k); g_dmasplit = -1; continue; }
        st s; int lr = 0; launch_series(R, warm, reps, s, &lr, nullptr);
        char md5[33] = ""; long long mism = -1; int vrc = -1;
        if (!lr && gold) vrc = verify_golden(R, gold, R.P.H, md5, &mism);
        printf("SWEEP %-8s lr=%d min=%.3f med=%.3f avg=%.3f verify=%d mism=%lld\n", c.nm, lr, s.mn, s.md, s.avg, vrc, mism);
        fflush(stdout);
        if (c.k) unsetenv(c.k);
        g_dmasplit = -1;
        if (lr) break;
    }
    return 0;
}

static int mode_extras() {
    const char *plan = arg_s("--plan", nullptr);
    if (!plan) { fprintf(stderr, "--plan required\n"); return 2; }
    unsetenv("XNNLFG_PREFIX");
    int reps = arg_i("--reps", 7), warm = arg_i("--warm", 1);
    const char *gold = arg_s("--golden", nullptr);
    fg2_rt R; double tinit = 0; int nops = 0;
    if (setup_state(R, plan, &tinit, &nops)) return 2;
    { const char *inp = arg_s("--input", nullptr);
      if (inp) { if (readf(inp, g_in)) return 2; g_have_in = 1; }
      else zero_arena(R); }
    const char *only = arg_s("--only", nullptr);
    uint32_t q = (uint32_t)arg_i("--q", 0);
    uint32_t ts_mode = (uint32_t)arg_i("--ts-mode", 0);
    uint64_t ts_flags = (uint64_t)arg_i("--ts-flags", 0);
    uint32_t bar_mode = (uint32_t)arg_i("--bar-mode", 1);
    printf("EXTRAS plan=%s nops=%d q=%u ts_mode=%u ts_flags=%llu bar_mode=%u f0=%lld\n", plan, nops, q, ts_mode, (unsigned long long)ts_flags, bar_mode, npu_cur_hz());
    struct ec { const char *nm; int kind; int n; };
    static const ec list[] = {
        {"base0", 0, 0},
        {"ts1", 0, 1}, {"ts4", 0, 4}, {"ts16", 0, 16}, {"ts32", 0, 32}, {"ts64", 0, 64},
        {"bar1", 1, 1}, {"bar4", 1, 4}, {"bar16", 1, 16}, {"bar32", 1, 32}, {"bar64", 1, 64},
        {"nop16", 3, 16}, {"nop64", 3, 64},
        {"perf1", 2, 1}, {"perf4", 2, 4}, {"perf16", 2, 16},
    };
    for (size_t i = 0; i < sizeof(list)/sizeof(list[0]); i++) {
        const ec &c = list[i];
        if (only && !strstr(only, c.nm)) continue;
        if (rebuild_pre(R, 0xffffffffu, 1, -1)) { printf("EXTRAS %s build FAILED\n", c.nm); break; }
        int rc = 0;
        if (c.kind == 0 && c.n > 0) {
            if (!p_add_ts) { fprintf(stderr, "ts symbol missing\n"); break; }
            for (int k = 0; k < c.n; k++) { void *node = nullptr; uint64_t prm[2] = {ts_mode, ts_flags}; rc = p_add_ts(&node, R.sub, q, prm); if (rc) { printf("  add_ts[%d] rc=%d\n", k, rc); break; } }
        } else if (c.kind == 1) {
            if (!p_add_barrier) { fprintf(stderr, "barrier symbol missing\n"); break; }
            for (int k = 0; k < c.n; k++) { void *node = nullptr; rc = p_add_barrier(&node, R.sub, q, &bar_mode); if (rc) { printf("  add_barrier[%d] rc=%d\n", k, rc); break; } }
        } else if (c.kind == 2) {
            if (!p_add_perf) { fprintf(stderr, "perf symbol missing\n"); break; }
            for (int k = 0; k < c.n; k++) { void *node = nullptr; uint64_t prm[2] = {0, 0}; rc = p_add_perf(&node, R.sub, q, prm); if (rc) { printf("  add_perf[%d] rc=%d\n", k, rc); break; } }
        } else if (c.kind == 3) {
            if (!p_add_nop) { fprintf(stderr, "nop symbol missing\n"); break; }
            for (int k = 0; k < c.n; k++) { void *node = nullptr; rc = p_add_nop(&node, R.sub, q); if (rc) { printf("  add_nop[%d] rc=%d\n", k, rc); break; } }
        }
        if (rc) { printf("EXTRAS %-8s add failed rc=%d\n", c.nm, rc); continue; }
        if (do_instantiate(R)) { printf("EXTRAS %-8s instantiate FAILED\n", c.nm); continue; }
        st s; int lr = 0; launch_series(R, warm, reps, s, &lr, nullptr);
        char md5[33] = ""; long long mism = -1; int vrc = -1;
        if (!lr) {
            if (gold) vrc = verify_golden(R, gold, R.P.H, md5, &mism);
            else { std::vector<uint8_t> o; read_out(R, o, R.P.H); md5_hex(o.data(), o.size(), md5); }
        }
        printf("EXTRA %-8s kind=%d n=%2d lr=%d min=%.3f med=%.3f avg=%.3f verify=%d mism=%lld md5=%s\n", c.nm, c.kind, c.n, lr, s.mn, s.md, s.avg, vrc, mism, md5);
        fflush(stdout);
    }
    return 0;
}

static int mode_prof() {
    const char *plan = arg_s("--plan", nullptr);
    if (!plan) { fprintf(stderr, "--plan required\n"); return 2; }
    unsetenv("XNNLFG_PREFIX");
    const char *inp = arg_s("--input", nullptr);
    const char *pfile = arg_s("--prof-file", "/data/local/tmp/fsr4_npu/perf/prof_report.txt");
    int reps = arg_i("--reps", 3), warm = arg_i("--warm", 1);
    const char *cfghex = arg_s("--cfg", "0001");
    uint8_t cfg[64]; memset(cfg, 0, 64);
    for (int i = 0; cfghex[i] && cfghex[i+1] && i/2 < 64; i += 2) { char b[3] = {cfghex[i], cfghex[i+1], 0}; cfg[i/2] = (uint8_t)strtol(b, nullptr, 16); }
    load_libs(); bind_api(); load_extra();
    midaDeviceConfig dc; memset(&dc, 0, sizeof dc);
    void *dev0 = nullptr;
    int rc = A->device_get(&dev0, 0, &dc);
    printf("PROF device_get rc=%d dev=%p\n", rc, dev0);
    if (rc || !dev0 || !p_prof_create) return 2;
    void *prof = nullptr;
    int prc = p_prof_create(dev0, cfg, &prof);
    printf("PROF create rc=%d prof=%p cfg=%s\n", prc, prof, cfghex);
    if (prc || !prof) return 3;
    int src = p_prof_start(prof);
    printf("PROF start rc=%d\n", src);
    fg2_rt R; double tinit = 0; int nops = 0;
    if (setup_state(R, plan, &tinit, &nops)) { p_prof_stop(prof); return 4; }
    if (inp) { if (readf(inp, g_in)) return 2; g_have_in = 1; stage_input(R, g_in); }
    st s; int lr = 0; launch_series(R, warm, reps, s, &lr, nullptr);
    int stc = p_prof_stop(prof);
    int frc = p_prof_tofile(prof, pfile, (uint32_t)arg_i("--prof-mode", 0));
    printf("PROF stop rc=%d tofile rc=%d path=%s lr=%d med=%.3f\n", stc, frc, pfile, lr, s.md);
    p_prof_destroy(prof);
    return 0;
}

static int mode_async() {
    const char *plan = arg_s("--plan", nullptr);
    if (!plan) { fprintf(stderr, "--plan required\n"); return 2; }
    unsetenv("XNNLFG_PREFIX");
    const char *inp = arg_s("--input", nullptr), *gold = arg_s("--golden", nullptr);
    int reps = arg_i("--reps", 7), warm = arg_i("--warm", 1);
    fg2_rt R; double tinit = 0; int nops = 0;
    if (setup_state(R, plan, &tinit, &nops)) return 2;
    zero_arena(R);
    if (inp) { std::vector<uint8_t> in; if (readf(inp, in)) return 2; stage_input(R, in); }
    void *exec2 = nullptr;
    midaSubgraphExecParams ep; memset(&ep, 0, sizeof ep);
    ep.l2bSize = (uint32_t)env_int("XNNLFG_L2B", 0);
    ep.vaSize = (uint32_t)env_int("XNNLFG_VA", 0);
    ep.regFenceFlag = (uint32_t)env_int("XNNLFG_FENCE", 0);
    int rc2 = A->sub_instantiate(&exec2, R.sub, &ep);
    printf("ASYNC second instantiate rc=%d exec2=%p\n", rc2, exec2);
    st s1, s2, sa; int lr = 0;
    launch_series(R, warm, reps, s1, &lr, nullptr);
    printf("ASYNC single lr=%d min=%.3f med=%.3f avg=%.3f\n", lr, s1.mn, s1.md, s1.avg);
    if (!exec2) return 0;
    std::vector<double> vseq;
    for (int i = 0; i < reps; i++) {
        double t0 = now_ms();
        int r1 = launch_exec(R);
        int r2 = 0;
        if (!r1) { midaLaunchConfig lc; fill_lc(lc); r2 = A->stream_launch(exec2, &lc, R.stream); if (!r2) r2 = A->stream_sync(R.stream); }
        vseq.push_back(now_ms() - t0);
        if (r1 || r2) { lr = r1 ? r1 : r2; break; }
    }
    s2 = calc(vseq);
    printf("ASYNC seq2 lr=%d min=%.3f med=%.3f avg=%.3f\n", lr, s2.mn, s2.md, s2.avg);
    if (p_async && !lr) {
        std::vector<double> vas;
        for (int i = 0; i < reps; i++) {
            midaLaunchConfig lc; fill_lc(lc);
            void *execs[2] = {R.exec, exec2};
            double t0 = now_ms();
            int r = p_async(execs, 2, &lc, R.stream);
            if (!r) r = A->stream_sync(R.stream);
            vas.push_back(now_ms() - t0);
            if (r) { lr = r; break; }
        }
        sa = calc(vas);
        printf("ASYNC bat2 lr=%d min=%.3f med=%.3f avg=%.3f\n", lr, sa.mn, sa.md, sa.avg);
    } else printf("ASYNC p_async=%p skipped (lr=%d)\n", (void *)p_async, lr);
    if (exec2) A->sub_exec_destroy(exec2);
    if (gold) { char md5[33]; long long mm = -1; int v = verify_golden(R, gold, R.P.H, md5, &mm); printf("ASYNC verify=%d mism=%lld md5=%s\n", v, mm, md5); }
    return 0;
}

int main(int argc, char **argv) {
    g_argc = argc; g_argv = argv;
    if (argc < 2) { fprintf(stderr, "usage: perf_fg4_probe full|solo|kinds|cu|setperf|extras|prof|async ...\n"); return 2; }
    const char *m = argv[1];
    { int cu0 = arg_i("--cu", -1), pf0 = arg_i("--perf", -1); char b[16];
      if (cu0 >= 0) { snprintf(b, sizeof b, "%d", cu0); setenv("O3NPU_CU", b, 1); }
      if (pf0 >= 0) { snprintf(b, sizeof b, "%d", pf0); setenv("O3NPU_PERF", b, 1); } }
    if (!strcmp(m, "full")) return mode_full();
    if (!strcmp(m, "solo")) return mode_solo();
    if (!strcmp(m, "kinds")) return mode_kinds();
    if (!strcmp(m, "cu")) return mode_cu();
    if (!strcmp(m, "setperf")) return mode_setperf();
    if (!strcmp(m, "extras")) return mode_extras();
    if (!strcmp(m, "sweep")) return mode_sweep();
    if (!strcmp(m, "prof")) return mode_prof();
    if (!strcmp(m, "async")) return mode_async();
    fprintf(stderr, "unknown mode %s\n", m);
    return 2;
}
