// o3_perf_fg3_probe2.cpp - precise repeated prefix timing + env/API sweep for
// xnnl_fg3_rt V3 full-graph plans.  Reuses xnnl_fg3_rt.cpp internals by
// including it with XNNLFG2_NO_MAIN (same translation unit).
//
// Build:
//   NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android35-clang++ \
//     -std=c++17 -O2 -fPIE -pie -Wl,--dynamic-linker=/system/bin/linker64 \
//     -Wl,--allow-shlib-undefined -Wl,-rpath,/vendor/lib64:/system/lib64 \
//     -I tools/npu/src tools/npu/src/o3_perf_fg3_probe2.cpp \
//     -o tools/npu/out/perf/o3_perf_fg3_probe2 -ldl
//
// Modes:
//   full   --plan P [--cu 4 --perf 2 --reps 5 --warm 1 --input F --golden F]
//   prefix --plan P [--cu 4 --perf 2 --reps 5 --warm 1 --pmin 1 --pmax N]
//   sweep  --plan P [--cu 4 --perf 2 --reps 5 --warm 1 --input F --golden F]
//   cusweep--plan P [--reps 5 --warm 1]
//   settle --plan P [--cu 4 --perf 2 --reps 3]
//   spin   --plan P [--seconds 20 --cu 4 --perf 2 --every 5]
//   info   --plan P            (just setup + print info; no launch)
//
// Env respected by the included runtime (read at setup/build/launch):
//   O3NPU_CU, O3NPU_PERF, XNNLFG_PREFIX, XNNLFG_L2B, XNNLFG_VA, XNNLFG_FENCE,
//   XNNLFG_SETTLE_US, XNNLFG_FLAT_LAYOUT, O3NPU_MEM_FLAG, XNNLC_ALLOC_CLEAN,
//   O3NPU_MEM_FLAG, XNNLFG_TIMEOUT.

#define XNNLFG2_NO_MAIN
#include "xnnl_fg3_rt.cpp"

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

struct st { double mn, md, avg; std::vector<double> v; };
static st calc(std::vector<double> v) {
    st s; s.v = v;
    std::sort(v.begin(), v.end());
    s.mn = v.empty() ? -1 : v.front();
    s.md = v.empty() ? -1 : v[v.size() / 2];
    double a = 0; for (double x : v) a += x;
    s.avg = v.empty() ? -1 : a / v.size();
    return s;
}

static int node_count_prefix(const fg2_rt &R, int p) {
    int n = 0;
    for (int i = 0; i < p && i < (int)R.P.ops.size(); i++) {
        const fg2_op &o = R.P.ops[i];
        if (o.kind == OP_CONV || o.kind == OP_QUANT || o.kind == OP_ACT || o.kind == OP_PAD) n += 1;
        else if (o.kind == OP_GATHER) {
            uint32_t K = (uint32_t)(R.P.tensors[o.p0].bytes / 4);
            n += (int)((K + 65535u) / 65536u);
        } else if (o.kind == OP_CONCAT) {
            n += (o.p1 != 0xFFFFFFFFu) ? 2 : 1;
        } else n += 1;
    }
    return n;
}
static const char *kind_name(uint32_t k) {
    switch (k) { case OP_CONV: return "CONV"; case OP_ACT: return "ACT"; case OP_QUANT: return "QUANT";
        case OP_GATHER: return "GATHER"; case OP_PAD: return "PAD"; case OP_CONCAT: return "CONCAT";
        default: return "?"; }
}

static int stage_input(fg2_rt &R, const char *in_path) {
    const fg2_tensor &tin = R.P.tensors[R.P.input_id];
    uint32_t H = R.P.H, W = R.P.W, Wp0 = 2 * R.P.Wp1;
    size_t want = (size_t)H * W * 16;
    std::vector<uint8_t> inbuf(want);
    FILE *fi = fopen(in_path, "rb");
    if (!fi) { perror(in_path); return -1; }
    size_t got = fread(inbuf.data(), 1, want, fi);
    fclose(fi);
    if (got != want) { fprintf(stderr, "short input %zu/%zu\n", got, want); return -1; }
    buf_t &bin = R.P.bufs[tin.buf_id];
    if (A->mem_cache_start) A->mem_cache_start(bin.mem);
    uint8_t *tp = (uint8_t *)tcpu(R, tin);
    memset(tp, 0, tin.bytes);
    for (uint32_t y = 0; y < H; y++)
        memcpy(tp + (size_t)y * Wp0 * 16, inbuf.data() + (size_t)y * W * 16, (size_t)W * 16);
    if (A->mem_cache_end) A->mem_cache_end(bin.mem);
    return 0;
}

static int verify_output(fg2_rt &R, const char *golden_path, const char *label) {
    const fg2_tensor &tout = R.P.tensors[R.P.output_id];
    uint32_t H = R.P.H, W = R.P.W, Wp0 = 2 * R.P.Wp1;
    size_t want = (size_t)H * W * 16;
    std::vector<uint8_t> gold(want);
    FILE *fi = fopen(golden_path, "rb");
    if (!fi) { perror(golden_path); return -1; }
    size_t got = fread(gold.data(), 1, want, fi); fclose(fi);
    if (got != want) { fprintf(stderr, "short golden %zu/%zu\n", got, want); return -1; }
    std::vector<uint8_t> out(want);
    buf_t &bout = R.P.bufs[tout.buf_id];
    if (A->mem_cache_start) A->mem_cache_start(bout.mem);
    const uint8_t *op = (const uint8_t *)tcpu(R, tout);
    for (uint32_t y = 0; y < H; y++)
        memcpy(out.data() + (size_t)y * W * 16, op + (size_t)y * Wp0 * 16, (size_t)W * 16);
    if (A->mem_cache_end) A->mem_cache_end(bout.mem);
    size_t bad = 0, first = (size_t)-1;
    for (size_t i = 0; i < want; i++) if (out[i] != gold[i]) { if (first == (size_t)-1) first = i; bad++; }
    printf("  verify[%s]: %s bad=%zu/%zu%s", label, bad ? "DIFF" : "OK", bad, want,
           bad ? "" : "\n");
    if (bad) printf(" first=%zu got=%02x exp=%02x\n", first, out[first], gold[first]);
    return bad ? -2 : 0;
}

static int do_launch(fg2_rt &R, double *ms) {
    double t0 = now_ms();
    int lr = launch_exec(R);
    double dt = now_ms() - t0;
    if (ms) *ms = dt;
    return lr;
}

// ---------------------------------------------------------------------------
struct opt { const char *plan = nullptr, *input = nullptr, *golden = nullptr;
    int cu = 4, perf = 2, reps = 5, warm = 1, pmin = 1, pmax = -1, every = 5;
    double seconds = 20; };

// best-effort check that the plan output matches golden after a full run
static int run_full_once(fg2_rt &R, const opt &o, const char *label, int warm, int reps,
                         const char *input, const char *golden, int cu, int perf) {
    char b1[32], b2[32]; snprintf(b1, sizeof b1, "%d", cu); snprintf(b2, sizeof b2, "%d", perf);
    setenv("O3NPU_CU", b1, 1); setenv("O3NPU_PERF", b2, 1);
    if (input) { if (stage_input(R, input)) return -1; }
    if (warm > 0) {
        double t = 0; int lr0 = do_launch(R, &t);
        if (lr0) { printf("  %s warm launch rc=%d\n", label, lr0); return -3; }
    }
    std::vector<double> ts;
    int last = 0;
    for (int i = 0; i < reps; i++) {
        double t = 0; last = do_launch(R, &t);
        if (last) { printf("  %s rep%d launch rc=%d\n", label, i, last); break; }
        ts.push_back(t);
    }
    st s = calc(ts);
    printf("  %s cu=%d perf=%d reps=%d warm=%d: min=%.3f med=%.3f avg=%.3f ms",
           label, cu, perf, reps, warm, s.mn, s.md, s.avg);
    for (double t : ts) printf(" %.3f", t);
    printf("\n");
    if (golden) { if (verify_output(R, golden, label)) return -2; }
    return last ? -3 : 0;
}

static int setup_only(fg2_rt &R, const opt &o, double *t_init, double *ta, double *tr, double *ts,
                      uint64_t *tb) {
    int rc = fg2_setup(R, o.plan, t_init, ta, tr, ts, tb);
    if (rc) { fprintf(stderr, "fg2_setup -> %d\n", rc); return rc; }
    printf("setup: total=%.1f alloc=%.1f re=%.1f sub=%.1f ms bufs=%zu tensors=%zu convs=%zu ops=%zu bytes=%.1f MB blob=%.2f MB\n",
           *t_init, *ta, *tr, *ts, R.P.bufs.size(), R.P.tensors.size(), R.P.convs.size(),
           R.P.ops.size(), *tb / 1e6, R.P.blob.size() / 1e6);
    return 0;
}

static int destroy_sub(fg2_rt &R) {
    if (R.exec) { A->sub_exec_destroy(R.exec); R.exec = nullptr; }
    if (R.sub) { A->sub_destroy(R.sub); R.sub = nullptr; }
    return 0;
}
static int apply_dmasplit(void *sub) {
    const char *e = getenv("XNNLFG_DMASPLIT");
    if (!e) return 0;
    void *h = dlopen("/vendor/lib64/libxnumd.so", RTLD_NOW | RTLD_NOLOAD);
    if (!h) h = dlopen("/vendor/lib64/libxnumd.so", RTLD_NOW | RTLD_GLOBAL);
    int (*fn)(void *, uint32_t) = h ? (int (*)(void *, uint32_t))dlsym(h, "midaSubgraphSetDMASplitMode") : nullptr;
    if (!fn) { fprintf(stderr, "SetDMASplitMode symbol missing (h=%p)\n", h); return -2; }
    int mode = atoi(e);
    int rc = fn(sub, (uint32_t)mode);
    fprintf(stderr, "SetDMASplitMode(%d) -> %d\n", mode, rc);
    return rc;
}

static int apply_nodes(void *sub) {
    const char *eb = getenv("XNNLFG_BARRIER"), *en = getenv("XNNLFG_NOP");
    if (!eb && !en) return 0;
    void *h = dlopen("/vendor/lib64/libxnumd.so", RTLD_NOW | RTLD_NOLOAD);
    if (!h) h = dlopen("/vendor/lib64/libxnumd.so", RTLD_NOW | RTLD_GLOBAL);
    if (!h) { fprintf(stderr, "libxnumd dlopen failed\n"); return -2; }
    if (eb) {
        int (*fn)(void **, void *, uint32_t, void *) = (int (*)(void **, void *, uint32_t, void *))dlsym(h, "midaSubgraphAddBarrierNode");
        if (!fn) { fprintf(stderr, "AddBarrierNode missing\n"); return -2; }
        int n = atoi(eb); uint32_t q = (uint32_t)env_int("XNNLFG_BARRIER_Q", 0), mode = (uint32_t)env_int("XNNLFG_BARRIER_MODE", 1);
        for (int i = 0; i < n; i++) {
            uint32_t m = mode; void *node = nullptr;
            int rc = fn(&node, sub, q, &m);
            if (rc) { fprintf(stderr, "AddBarrierNode[%d] q=%u mode=%u -> rc=%d node=%p\n", i, q, mode, rc, node); return -3; }
        }
        fprintf(stderr, "added %d barrier node(s) q=%u mode=%u\n", n, q, mode);
    }
    if (en) {
        int (*fn)(void **, void *, uint32_t) = (int (*)(void **, void *, uint32_t))dlsym(h, "midaSubgraphAddNopNode");
        if (!fn) { fprintf(stderr, "AddNopNode missing\n"); return -2; }
        int n = atoi(en); uint32_t q = (uint32_t)env_int("XNNLFG_NOP_Q", 0);
        for (int i = 0; i < n; i++) {
            void *node = nullptr;
            int rc = fn(&node, sub, q);
            if (rc) { fprintf(stderr, "AddNopNode[%d] q=%u -> rc=%d node=%p\n", i, q, rc, node); return -3; }
        }
        fprintf(stderr, "added %d nop node(s) q=%u\n", n, q);
    }
    return 0;
}

static int build_sub(fg2_rt &R) {
    if (A->sub_create(&R.sub, R.dev, nullptr) || !R.sub) { fprintf(stderr, "sub_create failed\n"); return -1; }
    if (build_ops(R)) { fprintf(stderr, "build_ops failed\n"); return -1; }
    if (apply_dmasplit(R.sub)) { fprintf(stderr, "apply_dmasplit failed\n"); return -1; }
    if (apply_nodes(R.sub)) { fprintf(stderr, "apply_nodes failed\n"); return -1; }
    midaSubgraphExecParams ep; memset(&ep, 0, sizeof ep);
    ep.l2bSize = (uint32_t)env_int("XNNLFG_L2B", 0);
    ep.vaSize = (uint32_t)env_int("XNNLFG_VA", 0);
    ep.regFenceFlag = (uint32_t)env_int("XNNLFG_FENCE", 0);
    if (A->sub_instantiate(&R.exec, R.sub, &ep) || !R.exec) { fprintf(stderr, "sub_instantiate failed\n"); return -1; }
    return 0;
}

static int mode_full(const opt &o) {
    fg2_rt R; double ti = 0, ta = 0, tr = 0, ts = 0; uint64_t tb = 0;
    if (setup_only(R, o, &ti, &ta, &tr, &ts, &tb)) return 2;
    printf("freq: before=%lld Hz\n", npu_cur_hz());
    int rc = run_full_once(R, o, "full", o.warm, o.reps, o.input, o.golden, o.cu, o.perf);
    printf("freq: after=%lld Hz\n", npu_cur_hz());
    return rc ? 3 : 0;
}

static int mode_prefix(const opt &o) {
    fg2_rt R; double ti = 0, ta = 0, tr = 0, ts = 0; uint64_t tb = 0;
    if (setup_only(R, o, &ti, &ta, &tr, &ts, &tb)) return 2;
    int nops = (int)R.P.ops.size();
    int pmax = (o.pmax < 0 || o.pmax > nops) ? nops : o.pmax;
    printf("prefix sweep: cu=%d perf=%d reps=%d warm=%d pmin=%d pmax=%d nops=%d freq=%lld Hz\n",
           o.cu, o.perf, o.reps, o.warm, o.pmin, pmax, nops, npu_cur_hz());
    char b1[32], b2[32]; snprintf(b1, sizeof b1, "%d", o.cu); snprintf(b2, sizeof b2, "%d", o.perf);
    setenv("O3NPU_CU", b1, 1); setenv("O3NPU_PERF", b2, 1);
    destroy_sub(R);
    std::vector<double> meds(pmax + 1, -1);
    // p=0 baseline (empty subgraph may fail instantiate; skip)
    for (int p = o.pmin; p <= pmax; p++) {
        char pbuf[16]; snprintf(pbuf, sizeof pbuf, "%d", p); setenv("XNNLFG_PREFIX", pbuf, 1);
        double tb0 = now_ms();
        if (build_sub(R)) { printf("PREFIX p=%d build failed\n", p); break; }
        double tbuild = now_ms() - tb0;
        for (int w = 0; w < o.warm; w++) { double t; int lr = do_launch(R, &t); if (lr) printf("  p=%d warm lr=%d\n", p, lr); }
        std::vector<double> ts2;
        int lr = 0;
        for (int i = 0; i < o.reps; i++) { double t = 0; lr = do_launch(R, &t); if (lr) break; ts2.push_back(t); }
        st s = calc(ts2);
        int nodes = node_count_prefix(R, p);
        double d = (p > o.pmin && meds[p - 1] >= 0) ? s.md - meds[p - 1] : 0;
        meds[p] = s.md;
        printf("PREFIX p=%2d last_op=%2d kind=%-6s cum_nodes=%2d build=%.1f ms min=%.3f med=%.3f avg=%.3f delta_med=%.3f lr=%d\n",
               p, p - 1, kind_name(R.P.ops[p - 1].kind), nodes, tbuild, s.mn, s.md, s.avg, d, lr);
        for (size_t i = 0; i < ts2.size(); i++) printf("    rep%zu=%.3f\n", i, ts2[i]);
        destroy_sub(R);
        if (lr) { printf("PREFIX stopped at p=%d lr=%d\n", p, lr); break; }
    }
    printf("freq: after=%lld Hz\n", npu_cur_hz());
    return 0;
}

struct envcfg { const char *key; const char *val; const char *label; };
static int mode_sweep(const opt &o) {
    fg2_rt R; double ti = 0, ta = 0, tr = 0, ts = 0; uint64_t tb = 0;
    if (setup_only(R, o, &ti, &ta, &tr, &ts, &tb)) return 2;
    // make sure PREFIX is full
    unsetenv("XNNLFG_PREFIX");
    const envcfg cfgs[] = {
        {nullptr, nullptr, "base"},
        {"XNNLFG_L2B", "0", "L2B=0"},
        {"XNNLFG_L2B", "65536", "L2B=64K"},
        {"XNNLFG_L2B", "262144", "L2B=256K"},
        {"XNNLFG_L2B", "524288", "L2B=512K"},
        {"XNNLFG_L2B", "1048576", "L2B=1M"},
        {"XNNLFG_L2B", "2097152", "L2B=2M"},
        {"XNNLFG_VA", "65536", "VA=64K"},
        {"XNNLFG_VA", "1048576", "VA=1M"},
        {"XNNLFG_VA", "16777216", "VA=16M"},
        {"XNNLFG_FENCE", "1", "FENCE=1"},
        {"XNNLFG_FENCE", "2", "FENCE=2"},
        {"XNNLFG_FLAT_LAYOUT", "0", "FLAT=LINEAR(0)"},
        {"XNNLFG_DMASPLIT", "0", "DMA=0(128K)"},
        {"XNNLFG_DMASPLIT", "1", "DMA=1(64K)"},
        {"XNNLFG_DMASPLIT", "2", "DMA=2(32K)"},
        {"XNNLFG_DMASPLIT", "3", "DMA=3(invalid)"},
        {nullptr, nullptr, "base2"},
    };
    unsetenv("XNNLFG_L2B"); unsetenv("XNNLFG_VA"); unsetenv("XNNLFG_FENCE"); unsetenv("XNNLFG_FLAT_LAYOUT"); unsetenv("XNNLFG_DMASPLIT");
    destroy_sub(R);
    printf("sweep: cu=%d perf=%d reps=%d warm=%d freq_before=%lld Hz\n", o.cu, o.perf, o.reps, o.warm, npu_cur_hz());
    for (const auto &c : cfgs) {
        unsetenv("XNNLFG_L2B"); unsetenv("XNNLFG_VA"); unsetenv("XNNLFG_FENCE"); unsetenv("XNNLFG_FLAT_LAYOUT"); unsetenv("XNNLFG_DMASPLIT");
        if (c.key) setenv(c.key, c.val, 1);
        double tb0 = now_ms();
        if (build_sub(R)) { printf("CONFIG %-16s build failed\n", c.label); destroy_sub(R); continue; }
        double tbuild = now_ms() - tb0;
        printf("CONFIG %-16s build=%.1f ms\n", c.label, tbuild);
        run_full_once(R, o, c.label, o.warm, o.reps, o.input, o.golden, o.cu, o.perf);
        destroy_sub(R);
    }
    unsetenv("XNNLFG_L2B"); unsetenv("XNNLFG_VA"); unsetenv("XNNLFG_FENCE"); unsetenv("XNNLFG_FLAT_LAYOUT"); unsetenv("XNNLFG_DMASPLIT");
    printf("freq: after=%lld Hz\n", npu_cur_hz());
    return 0;
}

static int mode_cusweep(const opt &o) {
    fg2_rt R; double ti = 0, ta = 0, tr = 0, ts = 0; uint64_t tb = 0;
    if (setup_only(R, o, &ti, &ta, &tr, &ts, &tb)) return 2;
    printf("cusweep: reps=%d warm=%d freq=%lld Hz\n", o.reps, o.warm, npu_cur_hz());
    const int cus[] = {1, 2, 4, 6};
    const int perfs[] = {0, 1, 2};
    for (int cu : cus) for (int perf : perfs) {
        char lab[32]; snprintf(lab, sizeof lab, "cu%d_perf%d", cu, perf);
        int rc = run_full_once(R, o, lab, o.warm, o.reps, nullptr, nullptr, cu, perf);
        if (rc) printf("  %s failed rc=%d\n", lab, rc);
    }
    printf("freq: after=%lld Hz\n", npu_cur_hz());
    return 0;
}

static int mode_settle(const opt &o) {
    fg2_rt R; double ti = 0, ta = 0, tr = 0, ts = 0; uint64_t tb = 0;
    if (setup_only(R, o, &ti, &ta, &tr, &ts, &tb)) return 2;
    char b1[32], b2[32]; snprintf(b1, sizeof b1, "%d", o.cu); snprintf(b2, sizeof b2, "%d", o.perf);
    setenv("O3NPU_CU", b1, 1); setenv("O3NPU_PERF", b2, 1);
    const char *vals[] = {"0", "100", "500", "1000"};
    printf("settle sweep: cu=%d perf=%d freq=%lld Hz\n", o.cu, o.perf, npu_cur_hz());
    for (const char *v : vals) {
        setenv("XNNLFG_SETTLE_US", v, 1);
        double t; int lr = do_launch(R, &t);   // warm
        std::vector<double> ts2;
        for (int i = 0; i < 5; i++) { lr = do_launch(R, &t); if (lr) break; ts2.push_back(t); }
        st s = calc(ts2);
        printf("  settle_us=%-4s lr=%d min=%.3f med=%.3f avg=%.3f\n", v, lr, s.mn, s.md, s.avg);
    }
    unsetenv("XNNLFG_SETTLE_US");
    return 0;
}

static int mode_spin(const opt &o) {
    fg2_rt R; double ti = 0, ta = 0, tr = 0, ts = 0; uint64_t tb = 0;
    if (setup_only(R, o, &ti, &ta, &tr, &ts, &tb)) return 2;
    char b1[32], b2[32]; snprintf(b1, sizeof b1, "%d", o.cu); snprintf(b2, sizeof b2, "%d", o.perf);
    setenv("O3NPU_CU", b1, 1); setenv("O3NPU_PERF", b2, 1);
    double t0 = now_ms();
    printf("spin: cu=%d perf=%d seconds=%.1f freq_start=%lld Hz\n", o.cu, o.perf, o.seconds, npu_cur_hz());
    int n = 0, lr = 0; double iter_max = 0, iter_min = 1e9, iter_sum = 0;
    while (now_ms() - t0 < o.seconds * 1000.0) {
        double t = 0; lr = do_launch(R, &t);
        if (lr) { printf("spin: launch lr=%d at n=%d\n", lr, n); break; }
        n++; iter_sum += t; iter_max = std::max(iter_max, t); iter_min = std::min(iter_min, t);
        if (n % o.every == 0 || n <= 3) {
            printf("spin n=%4d t=%.1f ms cur=%lld Hz last=%.2f\n", n, now_ms() - t0, npu_cur_hz(), t);
            fflush(stdout);
        }
    }
    printf("spin done: n=%d avg=%.3f min=%.3f max=%.3f freq_end=%lld Hz\n", n,
           n ? iter_sum / n : -1, iter_min, iter_max, npu_cur_hz());
    return lr ? 3 : 0;
}

static int mode_info(const opt &o) {
    fg2_rt R; double ti = 0, ta = 0, tr = 0, ts = 0; uint64_t tb = 0;
    if (setup_only(R, o, &ti, &ta, &tr, &ts, &tb)) return 2;
    printf("info: nops=%zu total_nodes=%d freq=%lld Hz\n", R.P.ops.size(),
           node_count_prefix(R, (int)R.P.ops.size()), npu_cur_hz());
    return 0;
}

static int mode_solo(const opt &o) {
    fg2_rt R; double ti = 0, ta = 0, tr = 0, ts = 0; uint64_t tb = 0;
    if (setup_only(R, o, &ti, &ta, &tr, &ts, &tb)) return 2;
    std::vector<fg2_op> all = R.P.ops;
    char b1[32], b2[32]; snprintf(b1, sizeof b1, "%d", o.cu); snprintf(b2, sizeof b2, "%d", o.perf);
    setenv("O3NPU_CU", b1, 1); setenv("O3NPU_PERF", b2, 1);
    unsetenv("XNNLFG_PREFIX");
    printf("solo: cu=%d perf=%d reps=%d warm=%d nops=%zu freq=%lld Hz\n",
           o.cu, o.perf, o.reps, o.warm, all.size(), npu_cur_hz());
    destroy_sub(R);
    for (int pass = 0; pass < 2; pass++) {
        // pass 0: empty subgraph baseline (if driver accepts 0 nodes)
        if (pass == 0) {
            R.P.ops.clear();
            double tb0 = now_ms();
            int brc = build_sub(R);
            double tb_ms = now_ms() - tb0;
            printf("SOLO empty nodes=0 build=%.1f ms brc=%d", tb_ms, brc);
            if (brc == 0) {
                for (int w = 0; w < o.warm; w++) { double t; do_launch(R, &t); }
                std::vector<double> tv; int lr = 0;
                for (int r = 0; r < o.reps; r++) { double t = 0; lr = do_launch(R, &t); if (lr) break; tv.push_back(t); }
                st s = calc(tv);
                printf(" lr=%d min=%.3f med=%.3f avg=%.3f\n", lr, s.mn, s.md, s.avg);
            } else printf("\n");
            destroy_sub(R);
        }
        // per-op solo subgraphs; pass 1 repeats (checks drift)
        for (int rev = 0; rev < 1; rev++) {
            for (size_t j = 0; j < all.size(); j++) {
                size_t i = (pass & 1) ? (all.size() - 1 - j) : j;
                R.P.ops.clear(); R.P.ops.push_back(all[i]);
                int nd = (all[i].kind == OP_CONCAT && all[i].p1 != 0xFFFFFFFFu) ? 2 : 1;
                double tb0 = now_ms();
                int brc = build_sub(R);
                double tb_ms = now_ms() - tb0;
                printf("SOLO pass=%d op=%2zu kind=%-6s nodes=%d build=%.1f ms brc=%d",
                       pass, i, kind_name(all[i].kind), nd, tb_ms, brc);
                if (brc == 0) {
                    for (int w = 0; w < o.warm; w++) { double t; do_launch(R, &t); }
                    std::vector<double> tv; int lr = 0;
                    for (int r = 0; r < o.reps; r++) { double t = 0; lr = do_launch(R, &t); if (lr) break; tv.push_back(t); }
                    st s = calc(tv);
                    printf(" lr=%d min=%.3f med=%.3f avg=%.3f\n", lr, s.mn, s.md, s.avg);
                } else printf("\n");
                destroy_sub(R);
            }
        }
    }
    R.P.ops = all;
    printf("freq: after=%lld Hz\n", npu_cur_hz());
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s full|prefix|sweep|cusweep|settle|spin|info|solo --plan P ...\n", argv[0]); return 2; }
    opt o; const char *mode = argv[1];
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--plan") && i + 1 < argc) o.plan = argv[++i];
        else if (!strcmp(argv[i], "--input") && i + 1 < argc) o.input = argv[++i];
        else if (!strcmp(argv[i], "--golden") && i + 1 < argc) o.golden = argv[++i];
        else if (!strcmp(argv[i], "--cu") && i + 1 < argc) o.cu = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--perf") && i + 1 < argc) o.perf = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--reps") && i + 1 < argc) o.reps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--warm") && i + 1 < argc) o.warm = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--pmin") && i + 1 < argc) o.pmin = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--pmax") && i + 1 < argc) o.pmax = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--every") && i + 1 < argc) o.every = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--seconds") && i + 1 < argc) o.seconds = atof(argv[++i]);
        else { fprintf(stderr, "unknown arg %s\n", argv[i]); return 2; }
    }
    if (!o.plan) { fprintf(stderr, "missing --plan\n"); return 2; }
    if (!strcmp(mode, "full")) return mode_full(o);
    if (!strcmp(mode, "prefix")) return mode_prefix(o);
    if (!strcmp(mode, "sweep")) return mode_sweep(o);
    if (!strcmp(mode, "cusweep")) return mode_cusweep(o);
    if (!strcmp(mode, "settle")) return mode_settle(o);
    if (!strcmp(mode, "spin")) return mode_spin(o);
    if (!strcmp(mode, "info")) return mode_info(o);
    if (!strcmp(mode, "solo")) return mode_solo(o);
    fprintf(stderr, "unknown mode %s\n", mode);
    return 2;
}
