// xnnl_matmul_conv_probe.cpp - V4 1x1 conv -> xnnlMatmulCreateGraph probe.
// Offline-prepped for the V4 graph optimization study (lead task, 2026-12-16).
//
// Modes:
//   syn  : synthetic INT8 conv-like GEMM (per-channel shift+bias) vs CPU ref
//   v4 <plan.xfg4> [conv_name|all1x1] [reps]
//          run each 1x1 conv node in isolation and the same GEMM via
//          xnnlMatmulCreateGraph (chunked M<=32768, raw weights TW=1,
//          SDP from xnnlMatmulDataReorder), compare bitwise, time both.
//
// Env knobs (all optional):
//   PROBE_HOLD_HZ   hold /dev/npu_freq_qos_min at this Hz for the process (0=off)
//   O3NPU_CU        launch config CU (default 4)
//   O3NPU_PERF      launch perf level (default 2)
//   O3NPU_DEFPERF   midaDeviceSetDefaultPerformance mode (default 5)
//   XNNLFG_L2B      l2b passed to conv_create (default 0x100000)
//   MM_CHUNK        matmul rows per node (default auto: divisor of M <= 32768)
//   MM_EW           1=dummy HALF ewDesc/ewPtr (default), 0=null
//   MM_EA           0=conv-like epl modes {2,2,0,0,1,1,1,0,1,1} (default)
//                   1=ew modes off  {2,2,0,0,0,0,1,0,1,1}
//   MM_USE_SDP      1=pass SDP ptr as arg9 (default), 0=null
//   REPLICATE       timing reps (default 5)
//   XNNLFG_TIMEOUT  fw timeout ms (default 10000)
//   SYN_M SYN_K SYN_N SYN_SHIFT SYN_PEROC SYN_EA SYN_EW SYN_TW SYN_USE_SDP SYN_REPS

#define XNNLFG2_NO_MAIN
#include "xnnl_fg4_rt.cpp"

#include <algorithm>
#include <fcntl.h>
#include <sys/stat.h>

typedef int (*mm_size_fn)(void *, void *, void *, void *, void *, uint32_t *, uint32_t *, bool);
typedef int (*mm_reorder_fn)(void *, void *, void *, void *, void *, void *, const void *,
                             void *, void *, bool);
typedef int (*mm_create_fn)(void *, void *, void *, const void *, void *, const void *,
                            void *, const void *, const void *, const void *, void *,
                            void *, void *, bool, uint32_t);

static mm_size_fn g_mm_size;
static mm_reorder_fn g_mm_reorder;
static mm_create_fn g_mm_create;

static void bind_mm() {
    need(g_hxnnl, g_mm_size, "xnnlMatmulGetDataReorderSize");
    need(g_hxnnl, g_mm_reorder, "xnnlMatmulDataReorder");
    need(g_hxnnl, g_mm_create, "xnnlMatmulCreateGraph");
}

static int g_hold_fd = -1;
static long long read_cur_freq() {
    FILE *f = fopen("/sys/class/devfreq/npu_freq/cur_freq", "r");
    if (!f) return -1;
    long long v = -1;
    if (fscanf(f, "%lld", &v) != 1) v = -1;
    fclose(f);
    return v;
}
static void hold_freq(long long hz) {
    if (hz <= 0) return;
    int fd = open("/dev/npu_freq_qos_min", O_RDWR);
    if (fd < 0) { fprintf(stderr, "hold open errno=%d\n", errno); return; }
    int32_t v = (int32_t)hz;
    if (write(fd, &v, 4) != 4) { fprintf(stderr, "hold write errno=%d\n", errno); close(fd); return; }
    g_hold_fd = fd;
    usleep(120 * 1000);
    printf("[freq] hold=%lld cur=%lld\n", hz, read_cur_freq());
    fflush(stdout);
}
static void release_freq() {
    if (g_hold_fd >= 0) {
        close(g_hold_fd);
        g_hold_fd = -1;
        usleep(350 * 1000);
        printf("[freq] released cur=%lld\n", read_cur_freq());
        fflush(stdout);
    }
}

static int base_init(fg2_rt &R) {
    load_libs();
    bind_api();
    bind_mm();
    if (const char *lv = getenv("XNNL_LOG")) {
        void (*setll)(int) = (void (*)(int))dlsym(g_hxnnl, "_ZN10XNNLLogger13set_log_levelE12XNNLLogLevel");
        if (setll) setll(atoi(lv));
        printf("[log] XNNLLogger level -> %s\n", lv);
    }
    midaDeviceConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    int rc = A->device_get(&R.dev, 0, &cfg);
    if (rc || !R.dev) { fprintf(stderr, "device_get -> %d\n", rc); return -1; }
    int pm = env_int("O3NPU_DEFPERF", 5);
    if (pm >= 0) {
        int pr = apply_default_perf(R.dev, pm);
        if (pr) fprintf(stderr, "set_default_perf(%d) -> %d\n", pm, pr);
    }
    rc = A->xcreate(&R.xh, R.dev);
    if (rc || !R.xh) { fprintf(stderr, "xcreate -> %d\n", rc); return -1; }
    midaStreamConfig sc;
    memset(&sc, 0, sizeof sc);
    sc.type = 1;
    rc = A->stream_create(&R.stream, R.dev, &sc);
    if (rc || !R.stream) { fprintf(stderr, "stream_create -> %d\n", rc); return -1; }
    return 0;
}

static int launch_run(void *exec, void *stream, const char *tag, uint32_t cu, uint32_t perf,
                      uint32_t timeout, double *ms_out) {
    midaLaunchConfig lc;
    memset(&lc, 0, sizeof lc);
    lc.cu_num = cu;
    lc.performance_level = perf;
    lc.ddr_ratio = 1.0f;
    lc.fw_timeout = timeout;
    lc.name = tag;
    double t0 = now_ms();
    int lr = A->stream_launch(exec, &lc, stream);
    int sr = lr == 0 ? A->stream_sync(stream) : lr;
    double dt = now_ms() - t0;
    if (ms_out) *ms_out = dt;
    if (lr || sr) fprintf(stderr, "  [%s] launch=%d sync=%d dt=%.3fms\n", tag, lr, sr, dt);
    return lr ? lr : sr;
}

struct timing_t { double min_ms, med_ms, avg_ms; int ok; };

static timing_t timed_run(void *exec, void *stream, const char *tag, uint32_t cu, uint32_t perf,
                          uint32_t timeout, int warm, int reps) {
    timing_t t;
    t.min_ms = 1e9; t.med_ms = 0; t.avg_ms = 0; t.ok = 1;
    for (int i = 0; i < warm; i++) {
        int r = launch_run(exec, stream, tag, cu, perf, timeout, nullptr);
        if (r) { t.ok = 0; t.min_ms = -1; t.med_ms = -1; return t; }
    }
    std::vector<double> v;
    for (int i = 0; i < reps; i++) {
        double dt = 0;
        int r = launch_run(exec, stream, tag, cu, perf, timeout, &dt);
        if (r) { t.ok = 0; t.min_ms = -1; t.med_ms = -1; t.avg_ms = dt; return t; }
        v.push_back(dt);
    }
    std::sort(v.begin(), v.end());
    t.min_ms = v.front();
    t.med_ms = v[v.size() / 2];
    double s = 0;
    for (double x : v) s += x;
    t.avg_ms = s / (double)v.size();
    return t;
}

static uint16_t f2h(float f) {
    _Float16 h = (_Float16)f;
    uint16_t u; memcpy(&u, &h, 2); return u;
}

static uint64_t fnv1a(const void *p, size_t n) {
    const uint8_t *b = (const uint8_t *)p;
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}

// ---------------------------------------------------------------------------
// Synthetic mode
// ---------------------------------------------------------------------------
static int run_syn() {
    int M = env_int("SYN_M", 64), K = env_int("SYN_K", 16), N = env_int("SYN_N", 16);
    int peroc = env_int("SYN_PEROC", 1);
    int shift = env_int("SYN_SHIFT", 5);
    int ea_mode = env_int("SYN_EA", 0);
    int ew_mode = env_int("SYN_EW", 1);
    int tw = env_int("SYN_TW", 1);
    int use_sdp = env_int("SYN_USE_SDP", 1);
    int outdt = env_int("SYN_OUTDT", DT_INT8);
    int reps = env_int("SYN_REPS", 3);
    int reorder_ew = env_int("SYN_REORDER_EW", 0);
    int chunk = env_int("MM_CHUNK", 0);
    uint32_t cu = (uint32_t)env_int("O3NPU_CU", 4);
    uint32_t perf = (uint32_t)env_int("O3NPU_PERF", 2);
    uint32_t timeout = (uint32_t)env_int("XNNLFG_TIMEOUT", 10000);
    printf("== syn M=%d K=%d N=%d peroc=%d shift=%d ea=%d ew=%d tw=%d sdp=%d outdt=%d chunk=%d\n",
           M, K, N, peroc, shift, ea_mode, ew_mode, tw, use_sdp, outdt, chunk);
    if (M > 32768 || K > 32768 || N > 32768) { printf("dims exceed 32768\n"); return 2; }

    fg2_rt R;
    if (base_init(R)) return 2;

    std::vector<int8_t> x((size_t)M * K), w((size_t)N * K);
    uint32_t st = 123456789u;
    auto rnd = [&]() { st ^= st << 13; st ^= st >> 17; st ^= st << 5; return (int8_t)((int)(st >> 24) - 128); };
    for (auto &v : x) v = rnd();
    for (auto &v : w) v = rnd();
    std::vector<int32_t> bias(N);
    std::vector<int> sh(N);
    for (int n = 0; n < N; n++) {
        bias[n] = (int)rnd() * 2;       // modest int32 bias
        sh[n] = peroc ? (2 + (n % 6)) : shift;
    }

    int out_sz = (outdt == DT_HALF) ? 2 : 1;
    buf_t in_buf, w_buf, out_buf, sdp_buf, gw_buf, ew_buf;
    if (buf_alloc(R.dev, &in_buf, (uint64_t)M * K, "syn_in")) return 2;
    if (buf_alloc(R.dev, &w_buf, (uint64_t)N * K, "syn_w")) return 2;
    if (buf_alloc(R.dev, &out_buf, (uint64_t)M * N * out_sz, "syn_out")) return 2;
    buf_write(in_buf, x.data(), x.size());
    buf_write(w_buf, w.data(), w.size());

    void *sub = nullptr;
    if (A->sub_create(&sub, R.dev, nullptr) || !sub) { printf("sub_create fail\n"); return 2; }

    std::vector<float> wscale(N), xs(N), xb(N);
    for (int n = 0; n < N; n++) {
        float ws = ldexpf(1.0f, -sh[n]);
        wscale[n] = ws; xs[n] = ws; xb[n] = (float)bias[n] * ws;
    }
    float one = 1.0f, ews = 1.0f, ewb = 0.0f, acts = 1.0f, cs = 1.0f, cb = 0.0f;

    int dims_w[4] = {1, 1, N, K};
    void *dw = mkdesc(R, dims_w, 4, LAYOUT_NHWC, DT_INT8, "syn_w");
    if (!dw) return 2;
    A->set_quant(dw, true, false, wscale.data(), nullptr, DT_FLOAT, DT_FLOAT);

    int nb = 1, chunk0 = M;
    if (M > 32768) {
        nb = (M + 32767) / 32768;
        chunk0 = (M % nb == 0) ? M / nb : 32768;
    }
    if (chunk && M > chunk) { chunk0 = chunk; nb = (M + chunk - 1) / chunk; }
    printf("   chunks=%d chunk0=%d\n", nb, chunk0);

    std::vector<void *> dis, douts, ewds;
    std::vector<int> starts, mcs;
    for (int c = 0; c < nb; c++) {
        int start = c * chunk0;
        int mc = std::min(chunk0, M - start);
        starts.push_back(start); mcs.push_back(mc);
        int di_dims[4] = {1, 1, mc, K};
        int do_dims[4] = {1, 1, mc, N};
        void *di = mkdesc(R, di_dims, 4, LAYOUT_NHWC, DT_INT8, "syn_i");
        void *dout = mkdesc(R, do_dims, 4, LAYOUT_NHWC, outdt, "syn_o");
        if (!di || !dout) return 2;
        A->set_quant(di, false, false, &one, nullptr, DT_FLOAT, DT_FLOAT);
        A->set_quant(dout, false, false, &one, nullptr, DT_FLOAT, DT_FLOAT);
        dis.push_back(di); douts.push_back(dout);
        if (ew_mode) {
            int ew_dims[4] = {1, 1, mc, N};
            void *ed = mkdesc(R, ew_dims, 4, LAYOUT_NHWC, DT_HALF, "syn_ew");
            if (!ed) return 2;
            ewds.push_back(ed);
        } else ewds.push_back(nullptr);
    }
    {
        auto dump = [](const char *nm, void *d) {
            uint64_t shp = *(uint64_t *)d;
            int rank = *(int *)((char *)d + 8), layout = *(int *)((char *)d + 0xc), dtype = *(int *)((char *)d + 0x10);
            int s[4] = {-1,-1,-1,-1};
            if (shp) memcpy(s, (void *)(uintptr_t)shp, 16);
            printf("   [desc %s] shapeptr=%llx rank=%d layout=%d dtype=%d shape=%d,%d,%d,%d\n",
                   nm, (unsigned long long)shp, rank, layout, dtype, s[0], s[1], s[2], s[3]);
        };
        dump("w", dw);
        for (int c = 0; c < nb; c++) { dump("in", dis[c]); dump("out", douts[c]); if (ew_mode) dump("ew", ewds[c]); }
    }
    if (ew_mode) {
        uint64_t ewb_bytes = (uint64_t)chunk0 * N * 2;
        if (buf_alloc(R.dev, &ew_buf, ewb_bytes, "syn_ew")) return 2;
        std::vector<uint8_t> z(ewb_bytes, 0);
        buf_write(ew_buf, z.data(), z.size());
    }

    // epl desc/params
    void *epl = nullptr, *epp = nullptr;
    if (A->create_epl_desc(&epl) || !epl) { printf("create_epl_desc fail\n"); return 2; }
    if (A->create_epl_params(&epp) || !epp) { printf("create_epl_params fail\n"); return 2; }
    // matmul ParamCheck requires actScaleMode (ea[6]) == 0 (conv uses 1)
    int ea[10] = {2, 2, 0, 0, 1, 1, 0, 0, 1, 1};
    if (ea_mode == 1) { ea[4] = 0; ea[5] = 0; }
    if (ea_mode == 2) { ea[4] = 0; ea[5] = 0; ea[6] = 0; }
    A->set_epl_desc(epl, ea[0], ea[1], ea[2], ea[3], ea[4], ea[5], ea[6], ea[7], ea[8], ea[9]);
    A->set_epl_params(epp, xs.data(), xb.data(), &ews, &ewb, &acts, &cs, &cb);

    uint32_t sdp_bytes = 0, gw_bytes = 0;
    int rsz = g_mm_size(dis[0], dw, reorder_ew ? ewds[0] : nullptr, epl, douts[0],
                        &sdp_bytes, &gw_bytes, (bool)tw);
    printf("   mm_size rc=%d sdp_bytes=%u gw_bytes=%u\n", rsz, sdp_bytes, gw_bytes);
    int rc_sdp = -1;
    uint64_t sdp_va = 0;
    if (use_sdp && rsz == 0 && sdp_bytes > 0) {
        uint64_t need = (uint64_t)sdp_bytes + 128;
        void *raw = nullptr;
        if (posix_memalign(&raw, 64, (size_t)((need + 63) & ~63ull))) { printf("posix_memalign fail\n"); return 2; }
        memset(raw, 0, (size_t)need);
        uint64_t al = ((uint64_t)(uintptr_t)raw + 63) & ~63ull;
        uint8_t *dst = (uint8_t *)(uintptr_t)al;
        std::vector<uint8_t> gw_host;
        void *gw_ptr = nullptr;
        if (gw_bytes) {
            gw_host.assign(gw_bytes + 128, 0);
            gw_ptr = gw_host.data() + ((64 - ((uintptr_t)gw_host.data() & 63)) & 63);
        }
        rc_sdp = g_mm_reorder(dis[0], dw, reorder_ew ? ewds[0] : nullptr, epl, epp, douts[0],
                              nullptr, dst, gw_ptr, (bool)tw);
        printf("   mm_reorder rc=%d hash=0x%llx\n", rc_sdp, (unsigned long long)fnv1a(dst, sdp_bytes));
        if (rc_sdp == 0 && buf_alloc(R.dev, &sdp_buf, std::max<uint64_t>(sdp_bytes, 64), "syn_sdp") == 0) {
            buf_write(sdp_buf, dst, sdp_bytes);
            sdp_va = sdp_buf.va;
        }
        free(raw);
    } else if (rsz != 0) {
        printf("   [skip sdp: mm_size rc=%d]\n", rsz);
    }

    // create nodes
    uint64_t w_va = w_buf.va, in_va = in_buf.va, out_va = out_buf.va;
    std::vector<int> crcs;
    for (int c = 0; c < nb; c++) {
        const void *inp = (const void *)(in_va + (uint64_t)starts[c] * K);
        void *outp = (void *)(out_va + (uint64_t)starts[c] * N * out_sz);
        const void *sdp = (const void *)(uintptr_t)(sdp_va ? sdp_va : 0);
        const void *ewp = ew_mode ? (const void *)ew_buf.va : nullptr;
        int r = g_mm_create(R.xh, sub, dis[c], inp, dw, (const void *)w_va,
                            ewds[c], ewp, sdp, nullptr, douts[c], outp, epl, (bool)tw, 0);
        crcs.push_back(r);
        if (r) printf("   chunk%d mm_create rc=%d\n", c, r);
    }
    midaSubgraphExecParams ep;
    memset(&ep, 0, sizeof ep);
    ep.l2bSize = (uint32_t)env_int("XNNLFG_L2B", 0);
    void *exec = nullptr;
    int ir = A->sub_instantiate(&exec, sub, &ep);
    printf("   instantiate rc=%d\n", ir);
    int launch_rc = -99;
    if (!ir && exec) {
        timing_t t = timed_run(exec, R.stream, "syn", cu, perf, timeout, 1, reps);
        launch_rc = t.ok ? 0 : -1;
        printf("   time ok=%d min=%.3f med=%.3f avg=%.3f ms (cu=%u perf=%u)\n",
               t.ok, t.min_ms, t.med_ms, t.avg_ms, cu, perf);
    }
    std::vector<uint8_t> out((size_t)M * N * out_sz);
    if (!launch_rc) {
        if (A->mem_cache_start) A->mem_cache_start(out_buf.mem);
        memcpy(out.data(), out_buf.cpu, out.size());
        if (A->mem_cache_end) A->mem_cache_end(out_buf.mem);
    }
    // CPU reference
    int mism = 0, shown = 0;
    double maxerr = 0;
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            int64_t acc = 0;
            for (int k = 0; k < K; k++) acc += (int)x[(size_t)m * K + k] * (int)w[(size_t)n * K + k];
            float f = (float)acc * xs[n] + xb[n];
            if (outdt == DT_HALF) {
                uint16_t h = f2h(f);
                uint16_t got;
                memcpy(&got, &out[((size_t)m * N + n) * 2], 2);
                if (got != h) { mism++; if (shown < 8) { printf("   mismatch m=%d n=%d exp=0x%04x got=0x%04x\n", m, n, h, got); shown++; } }
            } else {
                float rf = nearbyintf(f);
                int32_t exp = (int32_t)rf; if (exp < -128) exp = -128; if (exp > 127) exp = 127;
                int32_t got = (int8_t)out[(size_t)m * N + n];
                if (got != exp) { mism++; double e = fabs((double)got - (double)exp); if (e > maxerr) maxerr = e;
                    if (shown < 8) { printf("   mismatch m=%d n=%d acc=%lld exp=%d got=%d\n", m, n, (long long)acc, exp, got); shown++; } }
            }
        }
    }
    printf("   RESULT sync_rc=%d mism=%d/%d maxerr=%.0f\n", launch_rc, mism, M * N, maxerr);
    return (launch_rc == 0 && mism == 0) ? 0 : 1;
}

// ---------------------------------------------------------------------------
// V4 plan mode
// ---------------------------------------------------------------------------
struct mm_build_res {
    int rc = -1;
    int nb = 0, chunk = 0, k = 0, n = 0;
    uint32_t sdp_bytes = 0, gw_bytes = 0;
    int reorder_rc = -1;
    void *sub = nullptr;
    std::vector<buf_t *> bufs;
    std::vector<void *> keep;
    std::vector<void *> ewds;
    buf_t ew_buf, sdp_buf;
};

static void build_mm_for_conv(fg2_rt &R, int ci, int chunk_opt, int ew_mode, int ea_mode,
                              int use_sdp, mm_build_res &B) {
    const fg2_conv &cv = R.P.convs[ci];
    const cplan &pl = R.cp[ci];
    const fg2_tensor &tin = R.P.tensors[cv.in_t], &tout = R.P.tensors[cv.out_t];
    int M = (int)tin.H * (int)tin.W;
    int K = cv.ic, N = cv.oc;
    int out_sz = (cv.out_dtype == DT_HALF) ? 2 : 1;
    int chunk = chunk_opt;
    if (!chunk) {
        if (M <= 32768) chunk = M;
        else {
            int nb0 = (M + 32767) / 32768;
            chunk = (M % nb0 == 0) ? M / nb0 : 32768;
        }
    }
    int nb = (M + chunk - 1) / chunk;
    B.nb = nb; B.chunk = chunk; B.k = K; B.n = N;
    if (A->sub_create(&B.sub, R.dev, nullptr) || !B.sub) { B.rc = -2; return; }

    float one = 1.0f;
    int dw_dims[4] = {1, 1, N, K};
    void *dw = mkdesc(R, dw_dims, 4, LAYOUT_NHWC, DT_INT8, "mm_w");
    if (!dw) { B.rc = -3; return; }
    A->set_quant(dw, true, false, (void *)pl.wscale.data(), nullptr, DT_FLOAT, DT_FLOAT);
    B.keep.push_back(dw);

    // matmul needs its own eplDesc: ParamCheck requires actScaleMode == DISABLE (0),
    // while the V4 conv plan uses actScaleMode=1.  Keep all other conv modes.
    void *epl = nullptr, *epp = nullptr;
    {
        void *e2 = nullptr, *p2 = nullptr;
        if (A->create_epl_desc(&e2) || A->create_epl_params(&p2)) { B.rc = -4; return; }
        int ea[10];
        memcpy(ea, pl.ea, sizeof ea);
        ea[6] = 0;
        if (ea_mode == 1) { ea[4] = 0; ea[5] = 0; }
        if (ea_mode == 2) { ea[4] = 0; ea[5] = 0; }
        A->set_epl_desc(e2, ea[0], ea[1], ea[2], ea[3], ea[4], ea[5], ea[6], ea[7], ea[8], ea[9]);
        float ews = pl.ews, ewb = pl.ewb, acts = pl.acts, cs = pl.cs, cb = pl.cb;
        A->set_epl_params(p2, (void *)pl.xs.data(), (void *)pl.xb.data(), &ews, &ewb,
                          &acts, &cs, &cb);
        epl = e2; epp = p2;
        B.keep.push_back(e2); B.keep.push_back(p2);
    }

    std::vector<void *> dis, douts;
    for (int c = 0; c < nb; c++) {
        int start = c * chunk;
        int mc = std::min(chunk, M - start);
        int di_dims[4] = {1, 1, mc, K};
        int do_dims[4] = {1, 1, mc, N};
        void *di = mkdesc(R, di_dims, 4, LAYOUT_NHWC, DT_INT8, "mm_i");
        void *dout = mkdesc(R, do_dims, 4, LAYOUT_NHWC, cv.out_dtype, "mm_o");
        if (!di || !dout) { B.rc = -5; return; }
        A->set_quant(di, false, false, &one, nullptr, DT_FLOAT, DT_FLOAT);
        A->set_quant(dout, false, false, &one, nullptr, DT_FLOAT, DT_FLOAT);
        dis.push_back(di); douts.push_back(dout);
        B.keep.push_back(di); B.keep.push_back(dout);
        if (ew_mode) {
            int ew_dims[4] = {1, 1, mc, N};
            void *ed = mkdesc(R, ew_dims, 4, LAYOUT_NHWC, DT_HALF, "mm_ew");
            if (!ed) { B.rc = -6; return; }
            B.keep.push_back(ed);
            B.ewds.push_back(ed);
        } else B.ewds.push_back(nullptr);
    }
    if (ew_mode) {
        uint64_t ew_bytes = (uint64_t)chunk * N * 2;
        if (buf_alloc(R.dev, &B.ew_buf, ew_bytes, "mm_ew_buf")) { B.rc = -7; return; }
        std::vector<uint8_t> z((size_t)ew_bytes, 0);
        buf_write(B.ew_buf, z.data(), z.size());
    }

    int rsz = g_mm_size(dis[0], dw, nullptr, epl, douts[0], &B.sdp_bytes, &B.gw_bytes, true);
    if (rsz != 0) {
        printf("  %s: mm_size rc=%d\n", cv.name.c_str(), rsz);
        B.rc = 10 + rsz;
        return;
    }
    uint64_t sdp_va = 0;
    if (use_sdp && B.sdp_bytes > 0) {
        uint64_t need = (uint64_t)B.sdp_bytes + 128;
        void *raw = nullptr;
        if (posix_memalign(&raw, 64, (size_t)((need + 63) & ~63ull))) { B.rc = -8; return; }
        memset(raw, 0, (size_t)need);
        uint8_t *dst = (uint8_t *)(uintptr_t)(((uint64_t)(uintptr_t)raw + 63) & ~63ull);
        B.reorder_rc = g_mm_reorder(dis[0], dw, nullptr, epl, epp, douts[0], nullptr, dst,
                                    nullptr, true);
        if (B.reorder_rc == 0) {
            if (buf_alloc(R.dev, &B.sdp_buf, std::max<uint64_t>(B.sdp_bytes, 64), "mm_sdp")) {
                free(raw); B.rc = -9; return;
            }
            buf_write(B.sdp_buf, dst, B.sdp_bytes);
            sdp_va = B.sdp_buf.va;
        } else {
            printf("  %s: mm_reorder rc=%d\n", cv.name.c_str(), B.reorder_rc);
        }
        free(raw);
    }

    uint64_t w_va = R.P.bufs[0].va + cv.woff;
    const uint8_t *in_base = (const uint8_t *)tva(R, tin);
    uint8_t *out_base = (uint8_t *)tva(R, tout);
    int bad = 0;
    for (int c = 0; c < nb; c++) {
        int start = c * chunk;
        int mc = std::min(chunk, M - start);
        const void *inp = (const void *)(in_base + (uint64_t)start * K);
        void *outp = (void *)(out_base + (uint64_t)start * N * out_sz);
        const void *sdp = (const void *)(uintptr_t)sdp_va;
        const void *ewp = ew_mode ? (const void *)B.ew_buf.va : nullptr;
        int r = g_mm_create(R.xh, B.sub, dis[c], inp, dw, (const void *)w_va,
                            B.ewds[c], ewp, sdp, nullptr, douts[c], outp, epl, true, 0);
        if (r) {
            printf("  %s: chunk%d mm_create rc=%d\n", cv.name.c_str(), c, r);
            bad++;
        }
    }
    B.rc = bad ? -10 : 0;
}

static int run_v4(const char *plan_path, const char *which, int reps) {
    fg2_rt R;
    double t_init = 0;
    // fg2_setup loads plan, allocates all buffers, runs init_conv for all convs,
    // builds the full op subgraph (unused here) and instantiates it.
    int rc = fg2_setup(R, plan_path, &t_init, nullptr, nullptr, nullptr, nullptr);
    if (rc) { fprintf(stderr, "fg2_setup(%s) -> %d\n", plan_path, rc); return 2; }
    bind_mm();
    uint32_t cu = (uint32_t)env_int("O3NPU_CU", 4);
    uint32_t perf = (uint32_t)env_int("O3NPU_PERF", 2);
    uint32_t timeout = (uint32_t)env_int("XNNLFG_TIMEOUT", 10000);
    int l2b = env_int("XNNLFG_L2B", R.l2b);
    int ew_mode = env_int("MM_EW", 1);
    int ea_mode = env_int("MM_EA", 0);
    int use_sdp = env_int("MM_USE_SDP", 1);
    int chunk_opt = env_int("MM_CHUNK", 0);
    printf("== v4 plan=%s H=%u W=%u H0=%u convs=%zu cu=%u perf=%u reps=%d ew=%d ea=%d sdp=%d init=%.1fms\n",
           plan_path, R.P.H, R.P.W, (R.P.H + 3) & ~3u, R.P.convs.size(), cu, perf, reps,
           ew_mode, ea_mode, use_sdp, t_init);
    fflush(stdout);
    // choose convs
    for (size_t ci = 0; ci < R.P.convs.size(); ci++) {
        const fg2_conv &cv = R.P.convs[ci];
        if (cv.kh != 1 || cv.kw != 1 || cv.stride != 1 || cv.pad != 0) continue;
        if (strcmp(which, "all1x1") != 0 && strcmp(which, "all") != 0 &&
            strcmp(which, cv.name.c_str()) != 0) continue;
        const cplan &pl = R.cp[ci];
        const fg2_tensor &tin = R.P.tensors[cv.in_t], &tout = R.P.tensors[cv.out_t];
        int H = (int)tin.H, W = (int)tin.W;
        int M = H * W, K = cv.ic, N = cv.oc;
        int out_sz = (cv.out_dtype == DT_HALF) ? 2 : 1;
        uint64_t nbytes = (uint64_t)tin.H * tin.W * tin.C;
        // fill input deterministically
        std::vector<uint8_t> fill((size_t)nbytes);
        uint32_t st = 0x9e3779b9u ^ (uint32_t)(ci * 2654435761u);
        for (size_t i = 0; i < fill.size(); i++) {
            st ^= st << 13; st ^= st >> 17; st ^= st << 5;
            fill[i] = (uint8_t)(st >> 24);
        }
        buf_t &ib = R.P.bufs[tin.buf_id];
        if (A->mem_cache_start) A->mem_cache_start(ib.mem);
        memcpy((uint8_t *)ib.cpu + tin.off, fill.data(), fill.size());
        if (A->mem_cache_end) A->mem_cache_end(ib.mem);

        // -------- conv node solo --------
        void *subc = nullptr;
        if (A->sub_create(&subc, R.dev, nullptr) || !subc) { printf("sub_create fail\n"); return 2; }
        int ccr = A->conv_create(R.xh, subc, (uint32_t)l2b, pl.cd, pl.di, tva(R, tin),
                                 pl.dw, (void *)pl.w_buf.va, pl.epl, (void *)pl.sdp_buf.va,
                                 pl.dout, tva(R, tout));
        midaSubgraphExecParams ep;
        memset(&ep, 0, sizeof ep);
        ep.l2bSize = (uint32_t)env_int("XNNLFG_L2B", 0);
        void *execc = nullptr;
        int cir = ccr ? ccr : A->sub_instantiate(&execc, subc, &ep);
        timing_t tc;
        memset(&tc, 0, sizeof tc);
        if (!cir && execc) tc = timed_run(execc, R.stream, "conv", cu, perf, timeout, 1, reps);
        std::vector<uint8_t> conv_out((size_t)tout.H * tout.W * tout.C * out_sz);
        if (tc.ok) {
            buf_t &ob = R.P.bufs[tout.buf_id];
            if (A->mem_cache_start) A->mem_cache_start(ob.mem);
            memcpy(conv_out.data(), (uint8_t *)ob.cpu + tout.off, conv_out.size());
            if (A->mem_cache_end) A->mem_cache_end(ob.mem);
        }
        // -------- matmul group --------
        mm_build_res B;
        build_mm_for_conv(R, (int)ci, chunk_opt, ew_mode, ea_mode, use_sdp, B);
        void *execm = nullptr;
        int mir = B.rc ? B.rc : A->sub_instantiate(&execm, B.sub, &ep);
        timing_t tm;
        memset(&tm, 0, sizeof tm);
        if (!mir && execm) tm = timed_run(execm, R.stream, "mm", cu, perf, timeout, 1, reps);
        // -------- compare --------
        int mism = 0, shown = 0;
        std::vector<uint8_t> mm_out(conv_out.size());
        if (tm.ok) {
            buf_t &ob = R.P.bufs[tout.buf_id];
            if (A->mem_cache_start) A->mem_cache_start(ob.mem);
            memcpy(mm_out.data(), (uint8_t *)ob.cpu + tout.off, mm_out.size());
            if (A->mem_cache_end) A->mem_cache_end(ob.mem);
            for (size_t i = 0; i < conv_out.size(); i++) {
                if (conv_out[i] != mm_out[i]) {
                    mism++;
                    if (shown < 6) {
                        size_t el = (out_sz == 2) ? (i / 2) : i;
                        if (out_sz == 2) {
                            uint16_t a, b; memcpy(&a, &conv_out[i & ~1ull], 2); memcpy(&b, &mm_out[i & ~1ull], 2);
                            if ((i & 1) == 0) { printf("    mm[%zu] exp=0x%04x got=0x%04x\n", i / 2, a, b); shown++; }
                        } else {
                            printf("    byte[%zu] (m=%zu oc=%zu) conv=%d mm=%d\n", i, el / N, el % N,
                                   (int8_t)conv_out[i], (int8_t)mm_out[i]);
                            shown++;
                        }
                    }
                }
            }
        }
        printf("  conv#%zu %-12s in=%dx%dx%d out=%dx%dx%d outdt=%d M=%d K=%d N=%d chunk=%d nodes=%d "
               "sdp=%u gw=%u reorder=%d | conv_rc=%d mm_rc=%d sync_rc=%d | conv %.3f/%.3f ms | mm %.3f/%.3f ms | mism=%d/%zu\n",
               ci, cv.name.c_str(), H, W, (int)tin.C, (int)tout.H, (int)tout.W, (int)tout.C,
               cv.out_dtype, M, K, N, B.chunk, B.nb, B.sdp_bytes, B.gw_bytes, B.reorder_rc,
               cir, B.rc, mir, tc.ok ? tc.med_ms : -1.0, tc.ok ? tc.min_ms : -1.0,
               tm.ok ? tm.med_ms : -1.0, tm.ok ? tm.min_ms : -1.0, mism, conv_out.size());
        fflush(stdout);
    }
    return 0;
}

int main(int argc, char **argv) {
    long long holdhz = 0;
    { const char *s = getenv("PROBE_HOLD_HZ"); if (s && *s) holdhz = atoll(s); }
    const char *mode = argc > 1 ? argv[1] : "help";
    int rc = 0;
    if (!strcmp(mode, "syn")) {
        hold_freq(holdhz);
        rc = run_syn();
    } else if (!strcmp(mode, "v4")) {
        if (argc < 3) { printf("usage: %s v4 <plan.xfg4> [conv|all1x1] [reps]\n", argv[0]); return 2; }
        const char *which = argc > 3 ? argv[3] : "all1x1";
        int reps = argc > 4 ? atoi(argv[4]) : env_int("REPLICATE", 5);
        hold_freq(holdhz);
        rc = run_v4(argv[2], which, reps);
    } else {
        printf("usage: %s syn | v4 <plan.xfg4> [conv|all1x1] [reps]\n", argv[0]);
        return 2;
    }
    release_freq();
    return rc;
}
