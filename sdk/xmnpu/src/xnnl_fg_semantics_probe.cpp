// xnnl_fg_semantics_probe.cpp - O3 NPU (bellv100) real-device probe for the
// remaining semantics needed by the single-subgraph fullgraph (fg) plan:
//   A) int8->HALF identity cast conv (1x1, I, bias=0) and producer-style conv
//      (1x1, shift=9, nonzero bias) HALF output rounding semantics.
//   B) ScatterNd rank2 LINEAR in-place / partial / two-step chain / ->conv via
//      rank4 NHWC descriptor re-view; Gather rank2 LINEAR int8 axis=0 with
//      non-monotonic indices -> conv via rank4 NHWC descriptor re-view.
//   C) single midaSubgraph multi-node dependency/order:
//      C1 two identity convs (A->B->C), C2 4-node chain
//      conv(HALF) -> Activation(RELU HALF) -> Quantize(HALF->INT8) -> conv,
//      C3 N-node rotation-conv chain (8/12/15/16) in one subgraph,
//      C4 launch+sync timing: one subgraph vs per-node subgraphs.
//   Q) Quantize scale desc dtype/layout combos (HALF/FLOAT, NHWC/LINEAR).
//
// Build (NDK r27c):
//   tools/android-ndk-r27c/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android35-clang++ \
//     -std=c++17 -O2 -fPIE -pie -Wl,--dynamic-linker=/system/bin/linker64 \
//     -Wl,--allow-shlib-undefined -Wl,-rpath,/vendor/lib64:/system/lib64 -ldl \
//     tools/npu/src/xnnl_fg_semantics_probe.cpp -o tools/npu/out/xnnl_fg_semantics_probe
// Push / run on tablet:
//   adb -s 192.168.233.158:5555 push tools/npu/out/xnnl_fg_semantics_probe /data/local/tmp/fsr4_npu/fg/
//   adb -s 192.168.233.158:5555 shell \
//     'LD_LIBRARY_PATH=/vendor/lib64:/system/lib64 timeout 30 \
//      /data/local/tmp/fsr4_npu/fg/xnnl_fg_semantics_probe [cast|scatter|gather|chain|time|quant|all]'

#include <dlfcn.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// mirrored ABI structs
// ---------------------------------------------------------------------------
struct midaDeviceConfig {
    uint32_t type, reserved04, mode, flag, count, dsmem_large, power_policy;
};
struct midaStreamConfig {
    uint32_t priority, type;
    uint8_t drm_protect, pad[3];
};
struct midaSubgraphStackInfo {
    uint64_t stack_size;
    void *stack_mem;
};
struct midaSubgraphExecParams {
    uint32_t l2bSize, vaSize, regFenceFlag, regNum;
    midaSubgraphStackInfo stackInfo;
};
struct midaLaunchConfig {
    uint32_t cu_num, performance_level;
    float ddr_ratio;
    uint32_t fw_timeout;
    const char *name;
    char stripe_names[32][5];
};

enum {
    DT_FLOAT = 0,
    DT_HALF = 1,
    DT_INT8 = 4,
    DT_UINT8 = 5,
    DT_INT32 = 8,
    LAYOUT_LINEAR = 0,
    LAYOUT_NHWC = 2,
    MEM_DDR = 0,
};

struct api_t {
    // libxnumd
    int (*device_get)(void **, uint32_t, midaDeviceConfig *);
    int (*device_release)(void *);
    int (*mem_alloc)(void **, void *, uint64_t, uint32_t, uint32_t, const char *);
    int (*mem_free)(void *);
    void *(*mem_ptr)(void *);
    uint64_t (*mem_va)(void *);
    int (*mem_cache_start)(void *);
    int (*mem_cache_end)(void *);
    int (*sub_create)(void **, void *, void *);
    int (*sub_destroy)(void *);
    int (*sub_instantiate)(void **, void *, midaSubgraphExecParams *);
    int (*sub_exec_destroy)(void *);
    int (*stream_create)(void **, void *, midaStreamConfig *);
    int (*stream_destroy)(void *);
    int (*stream_launch)(void *, midaLaunchConfig *, void *);
    int (*stream_sync)(void *);
    // libxnnl
    int (*xcreate)(void **, void *);
    int (*xdestroy)(void *);
    int (*create_desc)(void **);
    int (*destroy_desc)(void *);
    int (*set_desc)(void *, const int *, unsigned, int, int, int, std::string);
    int (*set_quant)(void *, bool, bool, const void *, const void *, int, int);
    int (*create_conv_desc)(void **);
    int (*destroy_conv_desc)(void *);
    int (*set_conv_desc)(void *, int, const int *, const int *, const int *, const int *,
                         int, int, int, int);
    int (*create_epl_desc)(void **);
    int (*destroy_epl_desc)(void *);
    int (*set_epl_desc)(void *, int, int, int, int, int, int, int, int, int, int);
    int (*create_epl_params)(void **);
    int (*destroy_epl_params)(void *);
    int (*set_epl_params)(void *, void *, void *, void *, void *, void *, void *, void *);
    int (*conv_create)(void *, void *, uint32_t, void *, void *, void *, void *, void *,
                       void *, void *, void *, void *);
    int (*conv_reorder_size)(void *, void *, void *, void *, void *, void *, uint32_t *,
                             uint32_t *);
    int (*conv_reorder)(void *, void *, void *, void *, void *, void *, void *, void *,
                        void *, void *, void *);
    int (*activation)(void *, void *, int, void *, void *, void *, void *, int, int);
    int (*quantize)(void *, void *, int, int, int, void *, void *, void *, void *, void *,
                    void *, void *, void *);
    int (*gather)(void *, void *, int, void *, void *, void *, void *, void *, void *);
    int (*scatternd)(void *, void *, void *, void *, void *, void *, void *, void *,
                     void *, void *, int);
    int (*pad_create)(void *, void *, void *, void *, void *, void *, void *);
    int (*create_pad_desc)(void **);
    int (*set_pad_desc)(void *, const int64_t *, int, const int64_t *, int, const void *, int, int);
    int (*destroy_pad_desc)(void *);
};

static api_t *A = nullptr;
static void *g_dev = nullptr, *g_xh = nullptr, *g_stream = nullptr;

template <typename T>
static void need(void *lib, T &fn, const char *name) {
    fn = reinterpret_cast<T>(dlsym(lib, name));
    if (!fn) { fprintf(stderr, "missing symbol %s\n", name); exit(2); }
}

static void load_libs() {
    const char *pnumd = getenv("XNUMD_LIB"); if (!pnumd) pnumd = "/vendor/lib64/libxnumd.so";
    const char *pxnnl = getenv("XNNL_LIB"); if (!pxnnl) pxnnl = "/vendor/lib64/libxnnl.so";
    void *h1 = dlopen(pnumd, RTLD_NOW | RTLD_GLOBAL);
    if (!h1) { fprintf(stderr, "dlopen %s: %s\n", pnumd, dlerror()); exit(2); }
    void *h2 = dlopen(pxnnl, RTLD_NOW | RTLD_GLOBAL);
    if (!h2) { fprintf(stderr, "dlopen %s: %s\n", pxnnl, dlerror()); exit(2); }
    A = (api_t *)calloc(1, sizeof(api_t));
    need(h1, A->device_get, "midaDeviceGet");
    A->device_release = reinterpret_cast<int (*)(void *)>(dlsym(h1, "midaDeviceRelease"));
    need(h1, A->mem_alloc, "midaMemoryAlloc");
    need(h1, A->mem_free, "midaMemoryFree");
    need(h1, A->mem_ptr, "midaMemoryGetPtr");
    need(h1, A->mem_va, "midaMemoryGetDeviceVa");
    A->mem_cache_start = reinterpret_cast<int (*)(void *)>(dlsym(h1, "midaMemoryCacheStart"));
    A->mem_cache_end = reinterpret_cast<int (*)(void *)>(dlsym(h1, "midaMemoryCacheEnd"));
    need(h1, A->sub_create, "midaSubgraphCreate");
    need(h1, A->sub_destroy, "midaSubgraphDestroy");
    need(h1, A->sub_instantiate, "midaSubgraphInstantiate");
    need(h1, A->sub_exec_destroy, "midaSubgraphExecDestroy");
    need(h1, A->stream_create, "midaStreamCreate");
    need(h1, A->stream_destroy, "midaStreamDestroy");
    need(h1, A->stream_launch, "midaStreamLaunchSubgraphAsync");
    need(h1, A->stream_sync, "midaStreamSynchronize");

    if (const char *le = getenv("FG_LOG")) {
        int (*setll)(int) = (int (*)(int))dlsym(h2, "_ZN10XNNLLogger13set_log_levelE12XNNLLogLevel");
        int (*getll)() = (int (*)())dlsym(h2, "_ZN10XNNLLogger13get_log_levelEv");
        if (setll) { setll(atoi(le)); fprintf(stderr, "xnnl log level set -> %d\n", getll ? getll() : -1); }
    }
    need(h2, A->xcreate, "xnnlCreate");
    A->xdestroy = reinterpret_cast<int (*)(void *)>(dlsym(h2, "xnnlDestroy"));
    need(h2, A->create_desc, "xnnlCreateTensorDescriptor");
    need(h2, A->destroy_desc, "xnnlDestroyTensorDescriptor");
    need(h2, A->set_desc, "xnnlSetTensorDescriptor");
    need(h2, A->set_quant, "xnnlSetTensorDescriptorQuantParam");
    need(h2, A->create_conv_desc, "xnnlCreateConvDescriptor");
    need(h2, A->destroy_conv_desc, "xnnlDestroyConvDescriptor");
    need(h2, A->set_conv_desc, "xnnlSetConvDescriptor");
    need(h2, A->create_epl_desc, "xnnlCreateEpilogueDescriptor");
    need(h2, A->destroy_epl_desc, "xnnlDestroyEpilogueDescriptor");
    need(h2, A->set_epl_desc, "xnnlSetEpilogueDescriptor");
    need(h2, A->create_epl_params, "xnnlCreateEpilogueParams");
    need(h2, A->destroy_epl_params, "xnnlDestroyEpilogueParams");
    need(h2, A->set_epl_params, "xnnlSetEpilogueParams");
    need(h2, A->conv_create, "xnnlConvCreateGraph");
    need(h2, A->conv_reorder_size, "xnnlConvGetDataReorderSize");
    need(h2, A->conv_reorder, "xnnlConvDataReorder");
    need(h2, A->activation, "xnnlActivationCreateGraph");
    need(h2, A->quantize, "xnnlQuantizeCreateGraph");
    need(h2, A->gather, "xnnlGatherCreateGraph");
    need(h2, A->scatternd, "xnnlScatterNdCreateGraph");
    need(h2, A->pad_create, "xnnlPadCreateGraph");
    need(h2, A->create_pad_desc, "xnnlCreatePadDescriptor");
    need(h2, A->set_pad_desc, "xnnlSetPadDescriptor");
    A->destroy_pad_desc =
        reinterpret_cast<int (*)(void *)>(dlsym(h2, "xnnlDestroyPadDescriptor"));
}

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------
static double now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}
static int env_int(const char *k, int d) {
    const char *s = getenv(k);
    return s && *s ? atoi(s) : d;
}

struct buf_t {
    void *mem = nullptr;
    void *cpu = nullptr;
    uint64_t va = 0;
    uint64_t bytes = 0;
};

static int buf_alloc(void *dev, buf_t *b, uint64_t bytes, const char *name) {
    uint64_t want = (bytes + 0xfff) & ~0xfffull;
    if (want == 0) want = 0x1000;
    int flag = env_int("O3NPU_MEM_FLAG", 5);
    int rc = A->mem_alloc(&b->mem, dev, want, (uint32_t)flag, 0, name);
    if (rc != 0 || !b->mem) {
        fprintf(stderr, "midaMemoryAlloc(%s,%llu) -> %d\n", name, (unsigned long long)want, rc);
        return -1;
    }
    b->cpu = A->mem_ptr(b->mem);
    b->va = A->mem_va(b->mem);
    b->bytes = bytes;
    if (!b->cpu || b->va == 0) { fprintf(stderr, "alloc %s: bad cpu/va\n", name); return -1; }
    // Flush dirty cache lines left by the dmabuf allocator before NPU use.
    if (env_int("XNNLC_ALLOC_CLEAN", 1)) {
        if (A->mem_cache_start) A->mem_cache_start(b->mem);
        if (A->mem_cache_end) A->mem_cache_end(b->mem);
    }
    return 0;
}
static void buf_free(buf_t &b) {
    if (b.mem && A->mem_free) A->mem_free(b.mem);
    b.mem = nullptr; b.cpu = nullptr; b.va = 0; b.bytes = 0;
}
static void buf_write(buf_t &b, const void *data, size_t n) {
    if (A->mem_cache_start) A->mem_cache_start(b.mem);
    memcpy(b.cpu, data, n);
    if (A->mem_cache_end) A->mem_cache_end(b.mem);
}
static void buf_zero(buf_t &b, uint8_t fill, size_t n) {
    if (A->mem_cache_start) A->mem_cache_start(b.mem);
    memset(b.cpu, fill, n);
    if (A->mem_cache_end) A->mem_cache_end(b.mem);
}
static void buf_read(buf_t &b, void *out, size_t n) {
    if (A->mem_cache_start) A->mem_cache_start(b.mem);
    memcpy(out, b.cpu, n);
    if (A->mem_cache_end) A->mem_cache_end(b.mem);
}

// allocate data_bytes + 512 canary, fill everything with `fill`
static int alloc_canary(buf_t &b, size_t data_bytes, uint8_t fill, const char *name) {
    if (buf_alloc(g_dev, &b, data_bytes + 512, name) != 0) return -1;
    buf_zero(b, fill, (size_t)b.bytes);
    return 0;
}
static bool canary_ok(const std::vector<uint8_t> &got, size_t data_bytes) {
    for (size_t i = data_bytes; i < got.size(); i++) if (got[i] != 0xCD) return false;
    return true;
}

static int64_t rne_div_pow2(int64_t x, int k) {
    if (k <= 0) return (int64_t)((uint64_t)x << (-k));
    int64_t p = 1LL << k;
    int64_t q = x / p, r = x % p;
    if (r < 0) { q -= 1; r += p; }
    int64_t half = p >> 1;
    if (r > half) return q + 1;
    if (r < half) return q;
    return q + (q & 1);
}
static int64_t rha_div_pow2(int64_t x, int k) {
    if (x == 0) return 0;
    int sgn = x < 0 ? -1 : 1;
    int64_t ax = x < 0 ? -x : x;
    if (k <= 0) return (int64_t)((uint64_t)x << (-k));
    int64_t p = 1LL << k;
    int64_t q = ax / p, r = ax % p;
    if (r * 2 >= p) q += 1;
    return sgn * q;
}
static int clamp_i8(int64_t v) {
    if (v > 127) return 127;
    if (v < -128) return -128;
    return (int)v;
}
static uint16_t f2h(float f) {
    _Float16 h = (_Float16)f;
    uint16_t u; memcpy(&u, &h, 2); return u;
}
static float h2f(uint16_t u) {
    _Float16 h; memcpy(&h, &u, 2); return (float)h;
}

static void *mkdesc(const int *dims, int rank, int layout, int dtype, const char *name) {
    // xnnl stores the dims pointer (no copy) -> keep a private copy alive
    int *keep = nullptr;
    if (rank > 0 && dims) { keep = new int[rank]; memcpy(keep, dims, sizeof(int) * rank); }
    void *d = nullptr;
    int rc = A->create_desc(&d);
    if (rc != 0 || !d) { printf("  create_desc(%s) -> %d\n", name, rc); return nullptr; }
    rc = A->set_desc(d, keep ? keep : dims, (unsigned)rank, layout, dtype, MEM_DDR, std::string(name));
    if (rc != 0) printf("  set_desc(%s) -> %d\n", name, rc);
    return d;
}

static void *new_sub(const char *label) {
    void *s = nullptr;
    int rc = A->sub_create(&s, g_dev, nullptr);
    if (rc != 0 || !s) { printf("[%s] sub_create -> rc=%d\n", label, rc); return nullptr; }
    return s;
}

static int launch_sync(void *exec, const char *name, double *ms_out = nullptr) {
    midaLaunchConfig lc;
    memset(&lc, 0, sizeof lc);
    lc.cu_num = (uint32_t)env_int("FG_CU", 1);
    lc.performance_level = (uint32_t)env_int("FG_PERF", 0);
    lc.ddr_ratio = 1.0f;
    lc.fw_timeout = 10000;
    lc.name = name;
    double t0 = now_ms();
    int rc = A->stream_launch(exec, &lc, g_stream);
    if (rc == 0) rc = A->stream_sync(g_stream);
    if (ms_out) *ms_out = now_ms() - t0;
    return rc;
}

static int launch_cfg(void *exec, const char *name, int cu, int perf, double *ms_out) {
    midaLaunchConfig lc;
    memset(&lc, 0, sizeof lc);
    lc.cu_num = (uint32_t)cu;
    lc.performance_level = (uint32_t)perf;
    lc.ddr_ratio = 1.0f;
    lc.fw_timeout = 10000;
    lc.name = name;
    double t0 = now_ms();
    int rc = A->stream_launch(exec, &lc, g_stream);
    if (rc == 0) rc = A->stream_sync(g_stream);
    if (ms_out) *ms_out = now_ms() - t0;
    return rc;
}

static int run_sub(void *sub, const char *label, double *ins_ms = nullptr,
                   double *run_ms = nullptr) {
    midaSubgraphExecParams ep;
    memset(&ep, 0, sizeof ep);
    void *exec = nullptr;
    double t0 = now_ms();
    int rc = A->sub_instantiate(&exec, sub, &ep);
    if (ins_ms) *ins_ms = now_ms() - t0;
    if (rc != 0 || !exec) {
        printf("[%s] instantiate -> rc=%d\n", label, rc);
        return rc ? rc : -1;
    }
    rc = launch_sync(exec, label, run_ms);
    if (rc != 0) printf("[%s] launch/sync -> rc=%d\n", label, rc);
    A->sub_exec_destroy(exec);
    return rc;
}

// ---------------------------------------------------------------------------
// conv instance (mirrors tools/npu/src/xnnl_rt.cpp init_conv)
// ---------------------------------------------------------------------------
struct conv_inst {
    int H = 0, W = 0, IC = 0, OC = 0, KH = 0, KW = 0, S = 1, P = 0, shift = 0;
    int Hp = 0, Wp = 0, OH = 0, OW = 0, OHp = 0, OWp = 0;
    int out_dt = DT_INT8;
    int in_bytes = 0, out_bytes = 0;
    void *cd = nullptr, *di = nullptr, *dw = nullptr, *dout = nullptr, *epl = nullptr,
         *ep = nullptr;
    float in_scale = 1.0f, out_scale = 1.0f, ews = 1.0f, ewb = 0.0f, acts = 1.0f, cs = 1.0f,
          cb = 0.0f;
    int ea[10] = {2, 2, 0, 0, 1, 1, 1, 0, 1, 1};
    std::vector<float> wscale, xs, xb;
    buf_t wbuf, sdpbuf;
    int sdp_sz = 0;
};

static void conv_free_desc(conv_inst &c) {
    if (c.di) { A->destroy_desc(c.di); c.di = nullptr; }
    if (c.dw) { A->destroy_desc(c.dw); c.dw = nullptr; }
    if (c.dout) { A->destroy_desc(c.dout); c.dout = nullptr; }
    if (c.cd) { A->destroy_conv_desc(c.cd); c.cd = nullptr; }
    if (c.epl) { A->destroy_epl_desc(c.epl); c.epl = nullptr; }
    if (c.ep) { A->destroy_epl_params(c.ep); c.ep = nullptr; }
}
static void conv_release(conv_inst &c) {
    conv_free_desc(c);
    buf_free(c.wbuf);
    buf_free(c.sdpbuf);
}

// weights w layout: [OC][KH][KW][IC]; bias [OC] (acc-scale int32, may be empty)
static int conv_prepare(conv_inst &c, int H, int W, int IC, int OC, int KH, int KW, int S,
                        int P, int shift, const std::vector<int8_t> &w,
                        const std::vector<int32_t> &bias, int out_dt, bool out_quant,
                        const char *name) {
    c = conv_inst();
    c.H = H; c.W = W; c.IC = IC; c.OC = OC; c.KH = KH; c.KW = KW; c.S = S; c.P = P;
    c.shift = shift; c.out_dt = out_dt;
    if ((int)w.size() != OC * KH * KW * IC) {
        printf("[%s] conv_prepare bad w size %zu != %d\n", name, w.size(), OC * KH * KW * IC);
        return -1;
    }
    float ws = ldexpf(1.0f, -shift);
    if (const char *e = getenv("FG_WS")) ws = atof(e);
    if (const char *e = getenv("FG_IS")) c.in_scale = atof(e);
    if (const char *e = getenv("FG_OS")) c.out_scale = atof(e);
    c.wscale.assign(OC, ws);
    c.xs.assign(OC, (getenv("FG_XS") ? atof(getenv("FG_XS")) : ws));
    c.xb.resize(OC);
    for (int oc = 0; oc < OC; oc++)
        c.xb[oc] = (oc < (int)bias.size() ? (float)bias[oc] : 0.0f) * ws;
    if ((H + 2 * P - KH) < 0 || (H + 2 * P - KH) % S != 0 ||
        (W + 2 * P - KW) < 0 || (W + 2 * P - KW) % S != 0) {
        printf("[%s] conv_prepare bad shape H=%d W=%d k=%dx%d s=%d p=%d\n", name, H, W, KH, KW, S, P);
        return -1;
    }
    c.OH = (H + 2 * P - KH) / S + 1;
    c.OW = (W + 2 * P - KW) / S + 1;
    static int ksize[4], strv[4], padv[4], dilv[4];
    static int ds_in[4], ds_w[4], ds_out[4];
    ksize[0] = KH; ksize[1] = KW; ksize[2] = 1; ksize[3] = 1;
    strv[0] = S; strv[1] = S; strv[2] = 1; strv[3] = 1;
    padv[0] = padv[1] = padv[2] = padv[3] = P;
    dilv[0] = dilv[1] = dilv[2] = dilv[3] = 1;
    int found = 0, last_rr = -999;
    uint32_t last_s1 = 0, last_s2 = 0;
    for (int dh = 0; dh <= 16 && !found; dh++) {
        for (int dx = 0; dx <= 16 && !found; dx++) {
            int Hp = H + dh, Wp = W + dx;
            if ((Hp + 2 * P - KH) < 0 || (Hp + 2 * P - KH) % S != 0) continue;
            if ((Wp + 2 * P - KW) < 0 || (Wp + 2 * P - KW) % S != 0) continue;
            int OHp = (Hp + 2 * P - KH) / S + 1, OWp = (Wp + 2 * P - KW) / S + 1;
            void *cd = nullptr, *di = nullptr, *dw = nullptr, *dout = nullptr, *epl = nullptr,
                 *ep = nullptr;
            A->create_conv_desc(&cd);
            A->create_desc(&di);
            A->create_desc(&dw);
            A->create_desc(&dout);
            A->set_conv_desc(cd, 4, ksize, padv, strv, dilv, 1, 0, 0, 0);
            int *in_dims = ds_in, *w_dims = ds_w, *out_dims = ds_out;
            in_dims[0] = 1; in_dims[1] = Hp; in_dims[2] = Wp; in_dims[3] = IC;
            w_dims[0] = OC; w_dims[1] = KH; w_dims[2] = KW; w_dims[3] = IC;
            out_dims[0] = 1; out_dims[1] = OHp; out_dims[2] = OWp; out_dims[3] = OC;
            int r1 = A->set_desc(di, in_dims, 4, LAYOUT_NHWC, DT_INT8, MEM_DDR, std::string("in"));
            int r2 = A->set_desc(dw, w_dims, 4, LAYOUT_NHWC, DT_INT8, MEM_DDR, std::string("w"));
            int r3 = A->set_desc(dout, out_dims, 4, LAYOUT_NHWC, out_dt, MEM_DDR,
                                 std::string("out"));
            int q1 = A->set_quant(di, false, false, &c.in_scale, nullptr, DT_FLOAT, DT_FLOAT);
            int q2 = A->set_quant(dw, true, false, c.wscale.data(), nullptr, DT_FLOAT, DT_FLOAT);
            int q3 = out_quant
                         ? A->set_quant(dout, false, false, &c.out_scale, nullptr, DT_FLOAT,
                                        DT_FLOAT)
                         : 0;
            A->create_epl_desc(&epl);
            A->create_epl_params(&ep);
            int r4 = A->set_epl_desc(epl, c.ea[0], c.ea[1], c.ea[2], c.ea[3], c.ea[4], c.ea[5],
                                     c.ea[6], c.ea[7], c.ea[8], c.ea[9]);
            int r5 = A->set_epl_params(ep, c.xs.data(), c.xb.data(), &c.ews, &c.ewb, &c.acts,
                                       &c.cs, &c.cb);
            uint32_t s1 = 0, s2 = 0;
            int rr = A->conv_reorder_size(cd, di, dw, nullptr, dout, epl, &s1, &s2);
            last_rr = rr; last_s1 = s1; last_s2 = s2;
            if (rr == 0 && s1 > 0 && r1 == 0 && r2 == 0 && r3 == 0 && r4 == 0 && r5 == 0) {
                printf("[%s] prep found: Hp=%d Wp=%d q=%d,%d,%d r=%d,%d,%d epl=%d,%d rr=%d s1=%u s2=%u wsize=%zu IC=%d OC=%d\n",
                       name, Hp, Wp, q1, q2, q3, r1, r2, r3, r4, r5, rr, s1, s2, w.size(), IC, OC);
                c.cd = cd; c.di = di; c.dw = dw; c.dout = dout; c.epl = epl; c.ep = ep;
                c.Hp = Hp; c.Wp = Wp; c.OHp = OHp; c.OWp = OWp;
                c.sdp_sz = (int)s2;
                c.wbuf = buf_t(); c.sdpbuf = buf_t();
                found = 1;
                break;
            }
            if (dh == 0 && dx == 0)
                printf("[%s] conv_prepare try0: setdesc=%d,%d,%d q=%d,%d,%d epl=%d,%d reorder_size rr=%d s1=%u s2=%u\n",
                       name, r1, r2, r3, q1, q2, q3, r4, r5, rr, s1, s2);
            A->destroy_desc(di); A->destroy_desc(dw); A->destroy_desc(dout);
            A->destroy_conv_desc(cd); A->destroy_epl_desc(epl); A->destroy_epl_params(ep);
        }
    }
    if (!found) {
        printf("[%s] conv_prepare FAILED (last rr=%d s1=%u s2=%u)\n", name, last_rr, last_s1, last_s2);
        return -1;
    }
    int ss = c.sdp_sz ? c.sdp_sz : 1024;
    c.sdp_sz = ss;
    std::vector<uint8_t> wdst((size_t)last_s1, 0xAA), sdp((size_t)ss, 0xBB);
    if (getenv("FG_DUMPD")) {
        void *objs[5] = {c.cd, c.di, c.dw, c.dout, c.epl};
        const char *on[5] = {"cd", "di", "dw", "dout", "epl"};
        for (int q = 0; q < 5; q++) {
            printf("[%s] dump %s: ", name, on[q]);
            uint64_t *u = (uint64_t *)objs[q];
            for (int k = 0; k < 16; k++) printf("%016llx ", (unsigned long long)u[k]);
            printf("\n");
        }
        void *obs[2] = {c.ep, (void *)(&c)};
        (void)obs;
    }
    if (getenv("FG_DUMPD")) {
        auto psh = [&](const char *nm, void *d) {
            if (!d) { printf(" %s=null", nm); return; }
            int *sh = *(int **)d;
            int *ks = *(int **)((char *)d + 8);
            printf(" %s(rank=%d shape=%d,%d,%d,%d ks=%d,%d)", nm, ((int *)d)[2],
                   sh ? sh[0] : -1, sh ? sh[1] : -1, sh ? sh[2] : -1, sh ? sh[3] : -1,
                   ks ? ks[0] : -1, ks ? ks[1] : -1);
        };
        printf("[%s] shapes:", name);
        { int *ks = *(int **)((char *)c.cd + 8);
          printf(" cd(nbDims=%d ks=%d,%d)", ((int *)c.cd)[0], ks ? ks[0] : -1, ks ? ks[1] : -1); }
        psh("di", c.di); psh("dw", c.dw); psh("dout", c.dout);
        printf("\n");
    }
    int rd = A->conv_reorder(c.cd, c.di, c.dw, (void *)w.data(), nullptr, nullptr, c.dout,
                             c.epl, c.ep, wdst.data(), sdp.data());
    if (rd != 0) {
        printf("[%s] conv_reorder -> %d (cd=%p di=%p dw=%p dout=%p epl=%p ep=%p s1=%u s2=%d w=%p ea=%d,%d,%d,%d,%d,%d,%d,%d,%d,%d in_scale=%g out_scale=%g ews=%g ewb=%g acts=%g cs=%g cb=%g nw=%zu)\n",
               name, rd, c.cd, c.di, c.dw, c.dout, c.epl, c.ep, last_s1, c.sdp_sz, (void *)w.data(),
               c.ea[0], c.ea[1], c.ea[2], c.ea[3], c.ea[4], c.ea[5], c.ea[6], c.ea[7], c.ea[8], c.ea[9],
               c.in_scale, c.out_scale, c.ews, c.ewb, c.acts, c.cs, c.cb, w.size());
        return -1;
    }
    if (buf_alloc(g_dev, &c.wbuf, last_s1, (std::string(name) + "_w").c_str()) != 0) return -1;
    if (buf_alloc(g_dev, &c.sdpbuf, (uint64_t)ss, (std::string(name) + "_sdp").c_str()) != 0)
        return -1;
    buf_write(c.wbuf, wdst.data(), last_s1);
    buf_write(c.sdpbuf, sdp.data(), (size_t)ss);
    c.in_bytes = (int)((size_t)c.Hp * c.Wp * IC);
    c.out_bytes = (int)((size_t)c.OHp * c.OWp * OC * (out_dt == DT_HALF ? 2 : 1));
    float hdr[8] = {0};
    if (ss >= 32) memcpy(hdr, sdp.data(), 32);
    printf("[%s] conv_prepare ok: Hp=%d Wp=%d OHp=%d OWp=%d OH=%d OW=%d out_dt=%d outq=%d wsize=%u sdp=%d xs0=%.6g xb0=%.6g hdr=[%.6g %.6g %.6g %.6g %.6g %.6g %.6g %.6g]\n",
           name, c.Hp, c.Wp, c.OHp, c.OWp, c.OH, c.OW, out_dt, (int)out_quant, last_s1, ss,
           c.xs[0], c.xb[0], hdr[0], hdr[1], hdr[2], hdr[3], hdr[4], hdr[5], hdr[6], hdr[7]);
    return 0;
}

static int conv_add_node(conv_inst &c, void *sub, void *in_va, void *out_va, const char *label) {
    int rc = A->conv_create(g_xh, sub, 0x100000, c.cd, c.di, in_va, c.dw, (void *)c.wbuf.va,
                            c.epl, (void *)c.sdpbuf.va, c.dout, out_va);
    printf("[%s] xnnlConvCreateGraph -> rc=%d\n", label, rc);
    return rc;
}

static std::vector<uint8_t> pack_i8_input(const conv_inst &c, const std::vector<int8_t> &logical) {
    std::vector<uint8_t> b((size_t)c.Hp * c.Wp * c.IC, 0);
    for (int y = 0; y < c.H; y++)
        for (int x = 0; x < c.W; x++)
            for (int ch = 0; ch < c.IC; ch++)
                b[((size_t)y * c.Wp + x) * c.IC + ch] =
                    (uint8_t)logical[((size_t)y * c.W + x) * c.IC + ch];
    return b;
}
static std::vector<int8_t> unpack_i8(const conv_inst &c, const uint8_t *raw) {
    std::vector<int8_t> out((size_t)c.OH * c.OW * c.OC);
    for (int y = 0; y < c.OH; y++)
        for (int x = 0; x < c.OW; x++)
            for (int ch = 0; ch < c.OC; ch++)
                out[((size_t)y * c.OW + x) * c.OC + ch] =
                    (int8_t)raw[((size_t)y * c.OWp + x) * c.OC + ch];
    return out;
}
static std::vector<uint16_t> unpack_h(const conv_inst &c, const uint8_t *raw) {
    std::vector<uint16_t> out((size_t)c.OH * c.OW * c.OC);
    for (int y = 0; y < c.OH; y++)
        for (int x = 0; x < c.OW; x++)
            for (int ch = 0; ch < c.OC; ch++) {
                size_t off = (((size_t)y * c.OWp + x) * c.OC + ch) * 2;
                uint16_t u; memcpy(&u, raw + off, 2);
                out[((size_t)y * c.OW + x) * c.OC + ch] = u;
            }
    return out;
}

static std::vector<int8_t> make_identity_w(int C) {
    std::vector<int8_t> w((size_t)C * C, 0);
    for (int i = 0; i < C; i++) w[(size_t)i * C + i] = 1;
    return w;
}

// ===========================================================================
// A) conv int8 -> HALF identity cast + producer style
// ===========================================================================
static void run_identity_cast(const char *label, int C, int H, int W, bool out_quant) {
    conv_inst c;
    std::vector<int8_t> w = make_identity_w(C);
    std::vector<int32_t> bias(C, 0);
    if (conv_prepare(c, H, W, C, C, 1, 1, 1, 0, 0, w, bias, DT_HALF, out_quant, label) != 0) {
        return;
    }
    void *sub = new_sub(label);
    if (!sub) { conv_release(c); return; }
    if (c.Hp != H || c.Wp != W || c.OH != H || c.OW != W)
        printf("[%s] NOTE padded Hp=%d Wp=%d OHp=%d OWp=%d\n", label, c.Hp, c.Wp, c.OHp, c.OWp);
    size_t n = (size_t)H * W * C;
    std::vector<int8_t> inlog(n);
    for (size_t i = 0; i < n; i++) inlog[i] = (int8_t)(((int)(i % 256)) - 128);
    std::vector<uint8_t> packed = pack_i8_input(c, inlog);
    buf_t bi, bo;
    if (alloc_canary(bi, packed.size(), 0xCD, "ac_in") != 0) { A->sub_destroy(sub); conv_release(c); return; }
    buf_write(bi, packed.data(), packed.size());
    if (alloc_canary(bo, c.out_bytes, 0xCD, "ac_out") != 0) { A->sub_destroy(sub); conv_release(c); buf_free(bi); return; }
    double ins_ms = 0, run_ms = 0;
    int rc = conv_add_node(c, sub, (void *)bi.va, (void *)bo.va, label);
    int lr = rc == 0 ? run_sub(sub, label, &ins_ms, &run_ms) : -99;
    printf("[%s] ins=%.2fms run=%.2fms\n", label, ins_ms, run_ms);
    if (lr == 0) {
        std::vector<uint8_t> raw(bo.bytes);
        buf_read(bo, raw.data(), raw.size());
        bool can = canary_ok(raw, c.out_bytes);
        auto outh = unpack_h(c, raw.data());
        size_t match = 0, shown = 0;
        for (size_t i = 0; i < outh.size(); i++) {
            uint16_t exp = f2h((float)inlog[i]);
            if (outh[i] == exp) match++;
            else if (shown < 6) {
                printf("  mismatch i=%zu in=%d got=0x%04x(%.6g) exp=0x%04x(%.6g)\n", i,
                       (int)inlog[i], outh[i], h2f(outh[i]), exp, h2f(exp));
                shown++;
            }
        }
        printf("[%s] identity_cast HALF match=%zu/%zu canary_ok=%d\n", label, match, outh.size(), can);
    }
    buf_free(bi); buf_free(bo);
    A->sub_destroy(sub);
    conv_release(c);
}

static void run_producer_case(const char *label, bool out_quant) {
    const int H = 8, W = 8, IC = 16, OC = 32, SH = 9;
    void *sub = new_sub(label);
    if (!sub) return;
    conv_inst c;
    std::vector<int8_t> w((size_t)OC * IC);
    for (int oc = 0; oc < OC; oc++)
        for (int ic = 0; ic < IC; ic++)
            w[(size_t)oc * IC + ic] = (int8_t)(((oc * 7 + ic * 13 + 3) % 255) - 127);
    std::vector<int32_t> bias(OC);
    for (int oc = 0; oc < OC; oc++) bias[oc] = ((oc * 37) % 701) - 350;
    if (conv_prepare(c, H, W, IC, OC, 1, 1, 1, 0, SH, w, bias, DT_HALF, out_quant, label) != 0) {
        A->sub_destroy(sub);
        return;
    }
    size_t npix = (size_t)H * W;
    std::vector<int8_t> inlog(npix * IC);
    for (size_t pix = 0; pix < npix; pix++)
        for (int ic = 0; ic < IC; ic++)
            inlog[pix * IC + ic] = (int8_t)((((int)((pix * 16 + ic) * 5 + 3) % 256)) - 128);
    std::vector<uint8_t> packed = pack_i8_input(c, inlog);
    buf_t bi, bo;
    if (alloc_canary(bi, packed.size(), 0xCD, "pr_in") != 0) { A->sub_destroy(sub); conv_release(c); return; }
    buf_write(bi, packed.data(), packed.size());
    if (alloc_canary(bo, c.out_bytes, 0xCD, "pr_out") != 0) { A->sub_destroy(sub); conv_release(c); buf_free(bi); return; }
    int rc = conv_add_node(c, sub, (void *)bi.va, (void *)bo.va, label);
    int lr = rc == 0 ? run_sub(sub, label) : -99;
    if (lr == 0) {
        std::vector<uint8_t> raw(bo.bytes);
        buf_read(bo, raw.data(), raw.size());
        bool can = canary_ok(raw, c.out_bytes);
        auto outh = unpack_h(c, raw.data());
        size_t nout = npix * OC;
        size_t cnt_raw = 0, cnt_rne_clamp = 0, cnt_rne_raw = 0, cnt_rha_clamp = 0, cnt_rha_raw = 0;
        size_t cnt_f32_rne_clamp = 0;
        long long max_sum = -(1LL << 60), min_sum = (1LL << 60);
        size_t shown = 0, n_clamp_lo = 0, n_clamp_hi = 0;
        for (size_t pix = 0; pix < npix; pix++) {
            for (int oc = 0; oc < OC; oc++) {
                int64_t acc = 0;
                for (int ic = 0; ic < IC; ic++)
                    acc += (int)inlog[pix * IC + ic] * (int)w[(size_t)oc * IC + ic];
                int64_t sum = acc + bias[oc];
                if (sum > max_sum) max_sum = sum;
                if (sum < min_sum) min_sum = sum;
                if (sum < -128LL * 512) n_clamp_lo++;
                if (sum > 127LL * 512) n_clamp_hi++;
                float real = (float)((double)sum / 512.0);
                uint16_t got = outh[pix * OC + oc];
                if (got == f2h(real)) cnt_raw++;
                int64_t qr = rne_div_pow2(sum, SH);
                if (got == f2h((float)clamp_i8(qr))) cnt_rne_clamp++;
                if (got == f2h((float)qr)) cnt_rne_raw++;
                int64_t qh = rha_div_pow2(sum, SH);
                if (got == f2h((float)clamp_i8(qh))) cnt_rha_clamp++;
                if (got == f2h((float)qh)) cnt_rha_raw++;
                // alternative: float(real) -> RNE to int -> clamp
                long long fr = (long long)nearbyintf(real);
                if (got == f2h((float)clamp_i8(fr))) cnt_f32_rne_clamp++;
                if (got != f2h((float)clamp_i8(qr)) && got != f2h(real) && shown < 8) {
                    printf("  sample pix=%zu oc=%d sum=%lld real=%.9g got=0x%04x(%.9g) raw=0x%04x rne_clamp=%d rha_clamp=%d\n",
                           pix, oc, (long long)sum, real, got, h2f(got), f2h(real),
                           clamp_i8(qr), clamp_i8(qh));
                    shown++;
                }
            }
        }
        printf("[%s] producer HALF: outputs=%zu sum=[%lld,%lld] clamp_lo=%zu clamp_hi=%zu canary_ok=%d\n",
               label, nout, max_sum, min_sum, n_clamp_lo, n_clamp_hi, can);
        printf("[%s] cand raw_f16=%zu  f16(clamp_rne)=%zu  f16(rne_unclamped)=%zu  f16(clamp_rha)=%zu  f16(rha_unclamped)=%zu  f16(f32_nearbyint_clamp)=%zu\n",
               label, cnt_raw, cnt_rne_clamp, cnt_rne_raw, cnt_rha_clamp, cnt_rha_raw,
               cnt_f32_rne_clamp);
    }
    buf_free(bi); buf_free(bo);
    A->sub_destroy(sub);
    conv_release(c);
}

static void test_A() {
    printf("\n===== A) conv int8 -> HALF semantics =====\n");
    run_identity_cast("A1_c16_noq", 16, 16, 16, false);
    run_identity_cast("A1_c16_q", 16, 16, 16, true);
    run_identity_cast("A1b_c32_q", 32, 8, 8, true);
    run_producer_case("A2_prod_noq", false);
    run_producer_case("A2_prod_q", true);
}

// ===========================================================================
// B) ScatterNd / Gather rank2 LINEAR + chain + conv view
// ===========================================================================
struct sdesc_set {
    void *id = nullptr, *od = nullptr, *indd = nullptr, *ud = nullptr;
};
static void sdesc_free(sdesc_set &s) {
    if (s.id) { A->destroy_desc(s.id); s.id = nullptr; }
    if (s.od) { A->destroy_desc(s.od); s.od = nullptr; }
    if (s.indd) { A->destroy_desc(s.indd); s.indd = nullptr; }
    if (s.ud) { A->destroy_desc(s.ud); s.ud = nullptr; }
}
// data/out dims [rows,cols] rank2 layout; indices [K,1] rank2 LINEAR int32; updates [K,cols] rank2 layout
static int sdesc_make(sdesc_set &s, int rows, int cols, int K, int layout) {
    int dd[2] = {rows, cols}, idd[2] = {K, 1}, udd[2] = {K, cols};
    s.id = mkdesc(dd, 2, layout, DT_INT8, "s_in");
    s.od = mkdesc(dd, 2, layout, DT_INT8, "s_out");
    s.indd = mkdesc(idd, 2, LAYOUT_LINEAR, DT_INT32, "s_ind");
    s.ud = mkdesc(udd, 2, layout, DT_INT8, "s_upd");
    return (s.id && s.od && s.indd && s.ud) ? 0 : -1;
}

static void fill_pat(std::vector<uint8_t> &v, int mul, int add, int bias) {
    for (size_t i = 0; i < v.size(); i++) v[i] = (uint8_t)(int8_t)(((int)((i * mul + add) % 256)) - bias);
}

// single scatter, either in-place (out_va == in_va) or separate out buffer
static void scatter_single(const char *label, int rows, int cols, int K,
                           const std::vector<int32_t> &ind, const std::vector<uint8_t> &base,
                           const std::vector<uint8_t> &upd, int layout, bool inplace) {
    void *sub = new_sub(label);
    if (!sub) return;
    sdesc_set d;
    if (sdesc_make(d, rows, cols, K, layout) != 0) { A->sub_destroy(sub); return; }
    buf_t bin, bind, bupd, bout;
    alloc_canary(bin, base.size(), 0xCD, "sc_in");
    buf_write(bin, base.data(), base.size());
    buf_alloc(g_dev, &bind, (uint64_t)ind.size() * 4, "sc_ind");
    buf_write(bind, ind.data(), ind.size() * 4);
    buf_alloc(g_dev, &bupd, upd.size(), "sc_upd");
    buf_write(bupd, upd.data(), upd.size());
    size_t out_alloc = base.size() + 512;
    buf_t &o = inplace ? bin : bout;
    if (!inplace) alloc_canary(bout, base.size(), 0xCD, "sc_out");
    buf_t &outw = inplace ? bin : bout;
    int rc = A->scatternd(g_xh, sub, d.id, (void *)bin.va, d.indd, (void *)bind.va, d.ud,
                          (void *)bupd.va, d.od, (void *)o.va, 0);
    printf("[%s] scatternd(rank2 layout=%d inplace=%d rows=%d cols=%d K=%d) rc=%d\n", label, layout,
           (int)inplace, rows, cols, K, rc);
    if (rc == 0) {
        int lr = run_sub(sub, label);
        if (lr == 0) {
            std::vector<uint8_t> got(out_alloc);
            buf_read(outw, got.data(), out_alloc);
            std::vector<uint8_t> ref = base;
            for (int i = 0; i < K; i++) {
                if (ind[i] >= 0 && ind[i] < rows)
                    memcpy(&ref[(size_t)ind[i] * cols], &upd[(size_t)i * cols], cols);
            }
            size_t m = 0;
            for (size_t i = 0; i < ref.size(); i++) if (got[i] == ref[i]) m++;
            printf("[%s] match=%zu/%zu canary_ok=%d\n", label, m, ref.size(), canary_ok(got, base.size()));
            if (!inplace) {
                std::vector<uint8_t> ingot(base.size());
                buf_read(bin, ingot.data(), base.size());
                int ing = memcmp(ingot.data(), base.data(), base.size()) == 0;
                printf("[%s] input_unchanged=%d\n", label, ing);
            }
        }
    }
    buf_free(bin); buf_free(bind); buf_free(bupd);
    if (!inplace) buf_free(bout);
    sdesc_free(d);
    A->sub_destroy(sub);
}

static void scatter_two_chain(const char *label, int rows, int cols, int K, int layout,
                              bool inplace) {
    // node1: even rows (2p) updated with upd1; node2: odd rows (2p+1) updated with upd2
    void *sub = new_sub(label);
    if (!sub) return;
    int N = K;
    if (2 * N > rows) { printf("[%s] bad K\n", label); A->sub_destroy(sub); return; }
    std::vector<int32_t> ind1(N), ind2(N);
    for (int i = 0; i < N; i++) { ind1[i] = 2 * i; ind2[i] = 2 * i + 1; }
    size_t sz = (size_t)rows * cols;
    std::vector<uint8_t> base(sz, 0x11);
    std::vector<uint8_t> upd1((size_t)N * cols), upd2((size_t)N * cols);
    for (size_t i = 0; i < upd1.size(); i++) upd1[i] = (uint8_t)(int8_t)(((int)((i * 29 + 7) % 200)) - 90);
    for (size_t i = 0; i < upd2.size(); i++) upd2[i] = (uint8_t)(int8_t)(((int)((i * 53 + 11) % 200)) - 80 + 50);
    std::vector<uint8_t> ref = base;
    for (int i = 0; i < N; i++) memcpy(&ref[(size_t)ind1[i] * cols], &upd1[(size_t)i * cols], cols);
    std::vector<uint8_t> mid_ref = ref;
    for (int i = 0; i < N; i++) memcpy(&ref[(size_t)ind2[i] * cols], &upd2[(size_t)i * cols], cols);

    sdesc_set d1, d2;
    sdesc_make(d1, rows, cols, N, layout);
    sdesc_make(d2, rows, cols, N, layout);
    buf_t b0, bmid, bfin, bind1, bind2, bupd1, bupd2;
    alloc_canary(b0, sz, 0xCD, "c0");
    buf_write(b0, base.data(), sz);
    alloc_canary(bmid, sz, 0xCD, "cmid");
    alloc_canary(bfin, sz, 0xCD, "cfin");
    buf_alloc(g_dev, &bind1, (uint64_t)N * 4, "ci1"); buf_write(bind1, ind1.data(), N * 4);
    buf_alloc(g_dev, &bind2, (uint64_t)N * 4, "ci2"); buf_write(bind2, ind2.data(), N * 4);
    buf_alloc(g_dev, &bupd1, upd1.size(), "cu1"); buf_write(bupd1, upd1.data(), upd1.size());
    buf_alloc(g_dev, &bupd2, upd2.size(), "cu2"); buf_write(bupd2, upd2.data(), upd2.size());

    int rc1, rc2;
    if (!inplace) {
        rc1 = A->scatternd(g_xh, sub, d1.id, (void *)b0.va, d1.indd, (void *)bind1.va, d1.ud,
                           (void *)bupd1.va, d1.od, (void *)bmid.va, 0);
        rc2 = A->scatternd(g_xh, sub, d2.id, (void *)bmid.va, d2.indd, (void *)bind2.va, d2.ud,
                           (void *)bupd2.va, d2.od, (void *)bfin.va, 0);
    } else {
        rc1 = A->scatternd(g_xh, sub, d1.id, (void *)b0.va, d1.indd, (void *)bind1.va, d1.ud,
                           (void *)bupd1.va, d1.od, (void *)b0.va, 0);
        rc2 = A->scatternd(g_xh, sub, d2.id, (void *)b0.va, d2.indd, (void *)bind2.va, d2.ud,
                           (void *)bupd2.va, d2.od, (void *)b0.va, 0);
    }
    printf("[%s] scatternd chain(rank2 layout=%d inplace=%d) rc1=%d rc2=%d\n", label, layout,
           (int)inplace, rc1, rc2);
    if (rc1 == 0 && rc2 == 0) {
        int lr = run_sub(sub, label);
        if (lr == 0) {
            size_t out_alloc = sz + 512;
            std::vector<uint8_t> got(out_alloc);
            buf_read(inplace ? b0 : bfin, got.data(), out_alloc);
            size_t m = 0; for (size_t i = 0; i < sz; i++) if (got[i] == ref[i]) m++;
            printf("[%s] final match=%zu/%zu canary_ok=%d\n", label, m, sz, canary_ok(got, sz));
            if (!inplace) {
                std::vector<uint8_t> mgot(out_alloc);
                buf_read(bmid, mgot.data(), out_alloc);
                size_t mm = 0; for (size_t i = 0; i < sz; i++) if (mgot[i] == mid_ref[i]) mm++;
                printf("[%s] mid match=%zu/%zu canary_ok=%d\n", label, mm, sz, canary_ok(mgot, sz));
            }
        }
    }
    buf_free(b0); buf_free(bmid); buf_free(bfin); buf_free(bind1); buf_free(bind2);
    buf_free(bupd1); buf_free(bupd2);
    sdesc_free(d1); sdesc_free(d2);
    A->sub_destroy(sub);
}

// scatter in-place [rows,16] then same VA re-viewed as [1,H,W,32] NHWC feeding 1x1 conv(32->32 I)
static void scatter_then_conv(const char *label, bool same_subgraph, int layout) {
    const int rows = 16, cols = 16, K = 8;
    const int H = 2, W = 4, C = 32; // H*W*C = 256 == rows*cols
    int N = K;
    void *sub = new_sub(label);
    if (!sub) return;
    std::vector<int32_t> ind(2 * N);
    for (int i = 0; i < N; i++) { ind[2 * i] = 2 * i; ind[2 * i + 1] = 2 * i + 1; }
    // Actually indices for this test: K=8 rows {0,2,...,14}; indices [K,1]
    std::vector<int32_t> inds(K); for (int i = 0; i < K; i++) inds[i] = 2 * i;
    size_t sz = (size_t)rows * cols;
    std::vector<uint8_t> base(sz, 0x11);
    std::vector<uint8_t> upd((size_t)K * cols);
    fill_pat(upd, 29, 7, 128); // int8 values
    std::vector<uint8_t> ref = base;
    for (int i = 0; i < K; i++) memcpy(&ref[(size_t)inds[i] * cols], &upd[(size_t)i * cols], cols);

    sdesc_set d;
    sdesc_make(d, rows, cols, K, layout);
    buf_t bbase, bind, bupd, bconv;
    alloc_canary(bbase, sz, 0xCD, "sb_in");
    buf_write(bbase, base.data(), sz);
    buf_alloc(g_dev, &bind, (uint64_t)K * 4, "sb_ind"); buf_write(bind, inds.data(), K * 4);
    buf_alloc(g_dev, &bupd, upd.size(), "sb_upd"); buf_write(bupd, upd.data(), upd.size());
    alloc_canary(bconv, sz, 0xCD, "sb_convout");

    conv_inst c;
    std::vector<int8_t> w = make_identity_w(C);
    std::vector<int32_t> bias(C, 0);
    if (conv_prepare(c, H, W, C, C, 1, 1, 1, 0, 0, w, bias, DT_INT8, true, label) != 0) {
        A->sub_destroy(sub);
        buf_free(bbase); buf_free(bind); buf_free(bupd); buf_free(bconv); sdesc_free(d);
        return;
    }
    printf("[%s] conv view dims [1,%d,%d,%d] bytes=%zu in_bytes=%d\n", label, H, W, C, sz, c.in_bytes);
    int rc1 = A->scatternd(g_xh, sub, d.id, (void *)bbase.va, d.indd, (void *)bind.va, d.ud,
                           (void *)bupd.va, d.od, (void *)bbase.va, 0);
    int rc2 = conv_add_node(c, sub, (void *)bbase.va, (void *)bconv.va, label);
    printf("[%s] create rc scatter=%d conv=%d (same_subgraph=%d)\n", label, rc1, rc2, (int)same_subgraph);
    if (rc1 == 0 && rc2 == 0) {
        int lr = run_sub(sub, label);
        if (lr == 0) {
            // expected conv output: base_after[2p + ch/16][ch%16]
            size_t m = 0, n = (size_t)H * W * C;
            std::vector<uint8_t> raw(c.out_bytes + 512);
            buf_read(bconv, raw.data(), raw.size());
            for (int p = 0; p < H * W; p++)
                for (int ch = 0; ch < C; ch++) {
                    uint8_t exp = ref[(size_t)(2 * p + (ch >= 16 ? 1 : 0)) * cols + (ch % 16)];
                    if (raw[(size_t)p * C + ch] == exp) m++;
                }
            printf("[%s] conv_view match=%zu/%zu canary_ok=%d\n", label, m, n, canary_ok(raw, c.out_bytes));
            std::vector<uint8_t> braw(sz + 512);
            buf_read(bbase, braw.data(), braw.size());
            size_t sm = 0; for (size_t i = 0; i < sz; i++) if (braw[i] == ref[i]) sm++;
            printf("[%s] scatter base match=%zu/%zu canary_ok=%d\n", label, sm, sz, canary_ok(braw, sz));
        }
    }
    (void)N; (void)ind;
    buf_free(bbase); buf_free(bind); buf_free(bupd); buf_free(bconv);
    sdesc_free(d);
    A->sub_destroy(sub);
    conv_release(c);
}

static void test_scatter() {
    printf("\n===== B) SCATTERND rank2 =====\n");
    {
        const int rows = 16, cols = 16, K = 8;
        std::vector<uint8_t> base((size_t)rows * cols, 0x11);
        std::vector<uint8_t> upd((size_t)K * cols); fill_pat(upd, 29, 7, 128);
        std::vector<int32_t> ind(K); for (int i = 0; i < K; i++) ind[i] = 2 * i;
        scatter_single("B1_inplace_line", rows, cols, K, ind, base, upd, LAYOUT_LINEAR, true);
        scatter_single("B1b_inplace_nhwc", rows, cols, K, ind, base, upd, LAYOUT_NHWC, true);
        scatter_single("B1c_separate_line", rows, cols, K, ind, base, upd, LAYOUT_LINEAR, false);
    }
    {   // partial update: K<Np rows, non-sorted indices, separate out
        const int rows = 16, cols = 16, K = 4;
        std::vector<uint8_t> base((size_t)rows * cols);
        for (size_t i = 0; i < base.size(); i++) base[i] = (uint8_t)(int8_t)(((int)((i * 13 + 5) % 200)) - 100);
        std::vector<uint8_t> upd((size_t)K * cols); fill_pat(upd, 53, 11, 128);
        std::vector<int32_t> ind = {15, 0, 7, 3};
        scatter_single("B2_partial_K4of16", rows, cols, K, ind, base, upd, LAYOUT_LINEAR, false);
        scatter_single("B2b_partial_inplace", rows, cols, K, ind, base, upd, LAYOUT_LINEAR, true);
    }
    scatter_two_chain("B3_chain_sep", 16, 16, 8, LAYOUT_LINEAR, false);
    scatter_two_chain("B3b_chain_inplace", 16, 16, 8, LAYOUT_LINEAR, true);
    scatter_then_conv("B4_scatter_conv_same_sub", true, LAYOUT_LINEAR);
}

// ---------------------------------------------------------------------------
// Gather rank2 LINEAR int8 axis=0 non-monotonic -> conv via [1,H,W,16]
// ---------------------------------------------------------------------------
static void gather_then_conv(const char *label, bool same_subgraph, int layout) {
    const int D = 16, cols = 16, K = 16; // data [16,16], indices [16], out [16,16]
    const int H = 4, W = 4, C = 16;      // H*W*C == 256
    void *sub = new_sub(label);
    if (!sub) return;
    std::vector<uint8_t> data((size_t)D * cols);
    fill_pat(data, 17, 5, 128);
    std::vector<int32_t> idx(K);
    for (int i = 0; i < K; i++) idx[i] = (i & 1) * 8 + (i >> 1); // {0,8,1,9,2,10,...} D2S-like
    std::vector<uint8_t> ref((size_t)K * cols);
    for (int i = 0; i < K; i++) memcpy(&ref[(size_t)i * cols], &data[(size_t)idx[i] * cols], cols);

    int dd[2] = {D, cols}, idd[1] = {K}, od[2] = {K, cols};
    void *did = mkdesc(dd, 2, layout, DT_INT8, "g_data");
    void *iid = mkdesc(idd, 1, LAYOUT_LINEAR, DT_INT32, "g_ind");
    void *oid = mkdesc(od, 2, layout, DT_INT8, "g_out");
    buf_t bdata, bidx, bgout, bconv;
    alloc_canary(bdata, data.size(), 0xCD, "g_data"); buf_write(bdata, data.data(), data.size());
    buf_alloc(g_dev, &bidx, (uint64_t)K * 4, "g_ind"); buf_write(bidx, idx.data(), K * 4);
    alloc_canary(bgout, ref.size(), 0xCD, "g_out");
    alloc_canary(bconv, ref.size(), 0xCD, "g_conv");

    conv_inst c;
    std::vector<int8_t> w = make_identity_w(C);
    std::vector<int32_t> bias(C, 0);
    if (conv_prepare(c, H, W, C, C, 1, 1, 1, 0, 0, w, bias, DT_INT8, true, label) != 0) {
        A->sub_destroy(sub);
        buf_free(bdata); buf_free(bidx); buf_free(bgout); buf_free(bconv);
        A->destroy_desc(did); A->destroy_desc(iid); A->destroy_desc(oid);
        return;
    }
    int rc1 = A->gather(g_xh, sub, 0, did, (void *)bdata.va, iid, (void *)bidx.va, oid, (void *)bgout.va);
    int rc2 = conv_add_node(c, sub, (void *)bgout.va, (void *)bconv.va, label);
    printf("[%s] gather(layout=%d axis=0 D=%d K=%d) rc=%d conv rc=%d same_sub=%d\n", label, layout, D, K, rc1, rc2, (int)same_subgraph);
    if (rc1 == 0 && rc2 == 0) {
        int lr = run_sub(sub, label);
        if (lr == 0) {
            std::vector<uint8_t> gout(ref.size() + 512);
            buf_read(bgout, gout.data(), gout.size());
            size_t gm = 0; for (size_t i = 0; i < ref.size(); i++) if (gout[i] == ref[i]) gm++;
            printf("[%s] gather out match=%zu/%zu canary_ok=%d\n", label, gm, ref.size(), canary_ok(gout, ref.size()));
            std::vector<uint8_t> craw(c.out_bytes + 512);
            buf_read(bconv, craw.data(), craw.size());
            size_t cm = 0; for (size_t i = 0; i < ref.size(); i++) if (craw[i] == ref[i]) cm++;
            printf("[%s] conv(view [1,%d,%d,%d]) out match=%zu/%zu canary_ok=%d\n", label, H, W, C, cm, ref.size(), canary_ok(craw, c.out_bytes));
        }
    }
    buf_free(bdata); buf_free(bidx); buf_free(bgout); buf_free(bconv);
    A->destroy_desc(did); A->destroy_desc(iid); A->destroy_desc(oid);
    A->sub_destroy(sub);
    conv_release(c);
}

static void test_gather() {
    printf("\n===== B5) GATHER rank2 int8 axis=0 -> conv view =====\n");
    gather_then_conv("B5a_gather_conv_line", true, LAYOUT_LINEAR);
    gather_then_conv("B5b_gather_conv_nhwc", true, LAYOUT_NHWC);
}

// ===========================================================================
// Q) quantize desc dtype/layout combos
// ===========================================================================
static void qtest(const char *label, int in_dt, int scale_dt, int scale_layout, int zp_layout) {
    const int N = 8;
    void *sub = new_sub(label);
    if (!sub) return;
    int in_dims[4] = {1, 1, 1, N}, out_dims[4] = {1, 1, 1, N}, sdims[1] = {1};
    double vals[8] = {-3.5, -1.0, -0.5, 0.0, 0.25, 1.0, 1.5, 2.5};
    std::vector<uint8_t> inb;
    for (int i = 0; i < N; i++) {
        if (in_dt == DT_HALF) { uint16_t u = f2h((float)vals[i]); inb.push_back(u & 0xff); inb.push_back(u >> 8); }
        else { float f = (float)vals[i]; uint8_t t[4]; memcpy(t, &f, 4); inb.insert(inb.end(), t, t + 4); }
    }
    std::vector<uint8_t> sb;
    if (scale_dt == DT_HALF) { uint16_t u = f2h(1.0f); sb.push_back(u & 0xff); sb.push_back(u >> 8); }
    else { float f = 1.0f; uint8_t t[4]; memcpy(t, &f, 4); sb.insert(sb.end(), t, t + 4); }
    uint8_t zb = 0;
    void *ind = mkdesc(in_dims, 4, LAYOUT_NHWC, in_dt, "q_in");
    void *sd = mkdesc(sdims, 1, scale_layout, scale_dt, "q_scale");
    void *zd = mkdesc(sdims, 1, zp_layout, DT_INT8, "q_zp");
    void *od = mkdesc(out_dims, 4, LAYOUT_NHWC, DT_INT8, "q_out");
    buf_t bi, bs, bz, bo;
    alloc_canary(bi, inb.size(), 0xCD, "q_in"); buf_write(bi, inb.data(), inb.size());
    alloc_canary(bs, sb.size(), 0xCD, "q_sc"); buf_write(bs, sb.data(), sb.size());
    alloc_canary(bz, 1, 0xCD, "q_zp"); buf_write(bz, &zb, 1);
    alloc_canary(bo, N, 0xCD, "q_out");
    int rc = A->quantize(g_xh, sub, 3, 1, 0, ind, (void *)bi.va, sd, (void *)bs.va, zd,
                         (void *)bz.va, od, (void *)bo.va);
    printf("[%s] quantize(in=%d scale=%d slay=%d zlay=%d) rc=%d\n", label, in_dt, scale_dt,
           scale_layout, zp_layout, rc);
    if (rc == 0) {
        int lr = run_sub(sub, label);
        if (lr == 0) {
            std::vector<uint8_t> got(N + 512);
            buf_read(bo, got.data(), got.size());
            size_t m = 0, shown = 0;
            for (int i = 0; i < N; i++) {
                double xd = (in_dt == DT_HALF) ? (double)h2f(f2h((float)vals[i])) : (double)(float)vals[i];
                int64_t q = xd >= 0 ? (int64_t)floor(xd + 0.5) : (int64_t)ceil(xd - 0.5);
                int exp = clamp_i8(q);
                int8_t g = (int8_t)got[i];
                if (g == exp) m++;
                else if (shown < 4) { printf("  mismatch i=%d x=%.6g got=%d exp=%d\n", i, xd, (int)g, exp); shown++; }
            }
            printf("[%s] match=%zu/%d canary_ok=%d\n", label, m, N, canary_ok(got, N));
        }
    }
    buf_free(bi); buf_free(bs); buf_free(bz); buf_free(bo);
    A->destroy_desc(ind); A->destroy_desc(sd); A->destroy_desc(zd); A->destroy_desc(od);
    A->sub_destroy(sub);
}

static void test_quant() {
    printf("\n===== Q) Quantize scaleDesc/descriptor combos =====\n");
    qtest("Qm1_half_in_half_scale_nhwc", DT_HALF, DT_HALF, LAYOUT_NHWC, LAYOUT_NHWC);
    qtest("Qm2_half_in_float_scale_nhwc", DT_HALF, DT_FLOAT, LAYOUT_NHWC, LAYOUT_NHWC);
    qtest("Qm3_half_in_half_scale_linear", DT_HALF, DT_HALF, LAYOUT_LINEAR, LAYOUT_LINEAR);
    qtest("Qm4_half_in_float_scale_linear", DT_HALF, DT_FLOAT, LAYOUT_LINEAR, LAYOUT_LINEAR);
    qtest("Qm5_float_in_float_scale_nhwc", DT_FLOAT, DT_FLOAT, LAYOUT_NHWC, LAYOUT_NHWC);
    qtest("Qm6_float_in_half_scale_err", DT_FLOAT, DT_HALF, LAYOUT_NHWC, LAYOUT_NHWC);
}

// ===========================================================================
// C) single-subgraph multi-node dependency / order
// ===========================================================================
static void test_C1() {
    printf("\n===== C1) two convs in one subgraph (A->B->C) =====\n");
    const int H = 4, W = 4, C = 16;
    void *sub = new_sub("C1");
    if (!sub) return;
    std::vector<int8_t> w = make_identity_w(C);
    std::vector<int32_t> b1(C, 1), b2(C, -1);
    conv_inst c1, c2;
    if (conv_prepare(c1, H, W, C, C, 1, 1, 1, 0, 0, w, b1, DT_INT8, true, "C1_conv1") != 0 ||
        conv_prepare(c2, H, W, C, C, 1, 1, 1, 0, 0, w, b2, DT_INT8, true, "C1_conv2") != 0) {
        A->sub_destroy(sub);
        conv_release(c1); conv_release(c2);
        return;
    }
    size_t n = (size_t)H * W * C;
    std::vector<int8_t> a(n), bref(n), cref(n);
    for (size_t i = 0; i < n; i++) a[i] = (int8_t)(((int)((i * 7 + 11) % 256)) - 128);
    for (size_t i = 0; i < n; i++) { bref[i] = (int8_t)clamp_i8((int)a[i] + 1); cref[i] = (int8_t)clamp_i8((int)bref[i] - 1); }
    std::vector<uint8_t> pack = pack_i8_input(c1, a);
    buf_t ba, bb, bc;
    alloc_canary(ba, pack.size(), 0xCD, "c1_a"); buf_write(ba, pack.data(), pack.size());
    alloc_canary(bb, c1.out_bytes, 0xCD, "c1_b");
    alloc_canary(bc, c2.out_bytes, 0xCD, "c1_c");
    int r1 = conv_add_node(c1, sub, (void *)ba.va, (void *)bb.va, "C1_node1");
    int r2 = conv_add_node(c2, sub, (void *)bb.va, (void *)bc.va, "C1_node2");
    double ins = 0, run = 0, run2 = 0;
    int lr = (r1 == 0 && r2 == 0) ? run_sub(sub, "C1", &ins, &run) : -99;
    printf("[C1] create rc=%d,%d ins=%.2fms run=%.2fms launch_rc=%d\n", r1, r2, ins, run, lr);
    if (lr == 0) {
        std::vector<uint8_t> rawb(c1.out_bytes + 512), rawc(c2.out_bytes + 512);
        buf_read(bb, rawb.data(), rawb.size());
        buf_read(bc, rawc.data(), rawc.size());
        auto gotb = unpack_i8(c1, rawb.data()), gotc = unpack_i8(c2, rawc.data());
        size_t mb = 0, mc = 0, shown = 0;
        for (size_t i = 0; i < n; i++) {
            if (gotb[i] == bref[i]) mb++;
            if (gotc[i] == cref[i]) mc++;
            else if (shown < 6) { printf("  C mismatch i=%zu a=%d got=%d ref=%d\n", i, (int)a[i], (int)gotc[i], (int)cref[i]); shown++; }
        }
        printf("[C1] B match=%zu/%zu (canary=%d)  C match=%zu/%zu (canary=%d)\n", mb, n,
               canary_ok(rawb, c1.out_bytes), mc, n, canary_ok(rawc, c2.out_bytes));
        // re-launch the same exec? (not kept in run_sub; skip)
    }
    buf_free(ba); buf_free(bb); buf_free(bc);
    A->sub_destroy(sub);
    conv_release(c1); conv_release(c2);
}

static void run_chain4(const char *label, int scale_dt) {
    printf("\n===== C2) 4-node chain conv(HALF)->RELU->Quant->conv (%s, scale_dt=%d) =====\n", label, scale_dt);
    const int H = 4, W = 4, C = 16;
    void *sub = new_sub(label);
    if (!sub) return;
    std::vector<int8_t> w = make_identity_w(C);
    std::vector<int32_t> bias(C, 0);
    conv_inst c1, c2;
    if (conv_prepare(c1, H, W, C, C, 1, 1, 1, 0, 0, w, bias, DT_HALF, true, "C2_conv1") != 0) {
        A->sub_destroy(sub); return;
    }
    if (conv_prepare(c2, H, W, C, C, 1, 1, 1, 0, 0, w, bias, DT_INT8, true, "C2_conv2") != 0) {
        A->sub_destroy(sub); conv_release(c1); return;
    }
    if (c1.Hp != H || c1.Wp != W || c2.Hp != H || c2.Wp != W) {
        printf("[%s] WARNING padded dims c1 %dx%d c2 %dx%d\n", label, c1.Hp, c1.Wp, c2.Hp, c2.Wp);
    }
    size_t n = (size_t)H * W * C;
    std::vector<int8_t> a(n);
    for (size_t i = 0; i < n; i++) a[i] = (int8_t)(((int)((i * 5 + 9) % 256)) - 128);
    std::vector<uint8_t> pack = pack_i8_input(c1, a);
    int dd[4] = {1, H, W, C}, sdims[1] = {1};
    void *ain = mkdesc(dd, 4, LAYOUT_NHWC, DT_HALF, "c2_ain");
    void *aout = mkdesc(dd, 4, LAYOUT_NHWC, DT_HALF, "c2_aout");
    void *qin = mkdesc(dd, 4, LAYOUT_NHWC, DT_HALF, "c2_qin");
    void *qout = mkdesc(dd, 4, LAYOUT_NHWC, DT_INT8, "c2_qout");
    void *sdesc = mkdesc(sdims, 1, LAYOUT_NHWC, scale_dt, "c2_scale");
    void *zdesc = mkdesc(sdims, 1, LAYOUT_NHWC, DT_INT8, "c2_zp");

    buf_t bin, bh1, bh2, bd, bout, bscale, bzp;
    alloc_canary(bin, pack.size(), 0xCD, "c2_in"); buf_write(bin, pack.data(), pack.size());
    alloc_canary(bh1, c1.out_bytes, 0xCD, "c2_h1");
    alloc_canary(bh2, c1.out_bytes, 0xCD, "c2_h2");
    alloc_canary(bd, c2.in_bytes, 0xCD, "c2_d");
    alloc_canary(bout, c2.out_bytes, 0xCD, "c2_out");
    buf_alloc(g_dev, &bscale, 8, "c2_sc"); buf_alloc(g_dev, &bzp, 8, "c2_zp");
    if (scale_dt == DT_HALF) { uint16_t u = f2h(1.0f); buf_write(bscale, &u, 2); }
    else { float f = 1.0f; buf_write(bscale, &f, 4); }
    uint8_t zb = 0; buf_write(bzp, &zb, 1);

    int r1 = conv_add_node(c1, sub, (void *)bin.va, (void *)bh1.va, "C2_conv1(int8->half)");
    int r2 = A->activation(g_xh, sub, 0x100000, ain, (void *)bh1.va, aout, (void *)bh2.va, 4, 0);
    printf("[C2] activation(RELU in-first unary=4 last=0) rc=%d\n", r2);
    int r3 = A->quantize(g_xh, sub, 3, 1, 0, qin, (void *)bh2.va, sdesc, (void *)bscale.va, zdesc,
                         (void *)bzp.va, qout, (void *)bd.va);
    printf("[C2] quantize(axis=3 group=1 w4=0 in=HALF scale_dt=%d zp=INT8 out=INT8) rc=%d\n", scale_dt, r3);
    int r4 = conv_add_node(c2, sub, (void *)bd.va, (void *)bout.va, "C2_conv2(int8->int8)");
    int lr = (r1 == 0 && r2 == 0 && r3 == 0 && r4 == 0) ? run_sub(sub, label) : -99;
    printf("[%s] create rc=%d,%d,%d,%d launch_rc=%d\n", label, r1, r2, r3, r4, lr);
    if (lr == 0) {
        std::vector<uint8_t> r_h1(c1.out_bytes + 512), r_h2(c1.out_bytes + 512),
            r_d(c2.in_bytes + 512), r_o(c2.out_bytes + 512);
        buf_read(bh1, r_h1.data(), r_h1.size());
        buf_read(bh2, r_h2.data(), r_h2.size());
        buf_read(bd, r_d.data(), r_d.size());
        buf_read(bout, r_o.data(), r_o.size());
        auto h1 = unpack_h(c1, r_h1.data()), h2 = unpack_h(c1, r_h2.data());
        auto d = unpack_i8(c2, r_d.data()), o = unpack_i8(c2, r_o.data());
        size_t m1 = 0, m2 = 0, md = 0, mo = 0;
        for (size_t i = 0; i < n; i++) {
            int8_t x = a[i];
            uint16_t eh1 = f2h((float)x);
            uint16_t eh2 = f2h((float)(x > 0 ? x : 0));
            int8_t ed = (int8_t)(x > 0 ? x : 0);
            if (h1[i] == eh1) m1++;
            if (h2[i] == eh2) m2++;
            if (d[i] == ed) md++;
            if (o[i] == ed) mo++;
        }
        printf("[%s] stage matches: conv1_half=%zu/%zu act_relu_half=%zu/%zu quant_int8=%zu/%zu conv2_out=%zu/%zu canary_out=%d\n",
               label, m1, n, m2, n, md, n, mo, n, canary_ok(r_o, c2.out_bytes));
        if (mo != n) {
            int shown = 0;
            for (size_t i = 0; i < n && shown < 8; i++) {
                if (o[i] != (int8_t)(a[i] > 0 ? a[i] : 0)) {
                    printf("  mismatch i=%zu a=%d h1=0x%04x(%.6g) h2=0x%04x d=%d o=%d\n", i, (int)a[i],
                           h1[i], h2f(h1[i]), h2[i], (int)d[i], (int)o[i]);
                    shown++;
                }
            }
        }
    }
    buf_free(bin); buf_free(bh1); buf_free(bh2); buf_free(bd); buf_free(bout);
    buf_free(bscale); buf_free(bzp);
    A->destroy_desc(ain); A->destroy_desc(aout); A->destroy_desc(qin); A->destroy_desc(qout);
    A->destroy_desc(sdesc); A->destroy_desc(zdesc);
    A->sub_destroy(sub);
    conv_release(c1); conv_release(c2);
}

// N-node rotation conv chain in one subgraph: each node y[oc]=x[(oc+1)%C]
static void chain_rotation(const char *label, int N, int C) {
    const int H = 4, W = 4;
    void *sub = new_sub(label);
    if (!sub) return;
    std::vector<int8_t> w((size_t)C * C, 0);
    for (int oc = 0; oc < C; oc++) w[(size_t)oc * C + ((oc + 1) % C)] = 1;
    std::vector<int32_t> bias(C, 0);
    size_t n = (size_t)H * W * C;
    std::vector<int8_t> a(n);
    for (size_t i = 0; i < n; i++) a[i] = (int8_t)(((int)((i * 7 + 13) % 256)) - 128);
    std::vector<conv_inst> cs(N);
    std::vector<buf_t> bs(N + 1);
    std::vector<uint8_t> pack0;
    if (conv_prepare(cs[0], H, W, C, C, 1, 1, 1, 0, 0, w, bias, DT_INT8, true, "cr0") != 0) {
        A->sub_destroy(sub); return;
    }
    pack0 = pack_i8_input(cs[0], a);
    alloc_canary(bs[0], pack0.size(), 0xCD, "cr_in");
    buf_write(bs[0], pack0.data(), pack0.size());
    for (int i = 1; i <= N; i++) alloc_canary(bs[i], n, 0xCD, "cr_mid");
    int fail = -1;
    double ins = 0, run = 0;
    for (int i = 0; i < N; i++) {
        if (i > 0) {
            if (conv_prepare(cs[i], H, W, C, C, 1, 1, 1, 0, 0, w, bias, DT_INT8, true, "cr") != 0) {
                fail = i; break;
            }
        }
        int rc = conv_add_node(cs[i], sub, (void *)bs[i].va, (void *)bs[i + 1].va, "cr_node");
        if (rc != 0) { fail = i; printf("[%s] node %d conv_create failed rc=%d\n", label, i, rc); break; }
    }
    int lr = -99;
    if (fail < 0) {
        lr = run_sub(sub, label, &ins, &run);
    }
    printf("[%s] N=%d build_fail=%d ins=%.2fms run=%.2fms launch_rc=%d\n", label, N, fail, ins, run, lr);
    if (lr == 0) {
        std::vector<uint8_t> raw(n + 512);
        buf_read(bs[N], raw.data(), raw.size());
        size_t m = 0;
        for (int p = 0; p < H * W; p++)
            for (int oc = 0; oc < C; oc++) {
                int8_t exp = a[(size_t)p * C + ((oc + N) % C)];
                if ((int8_t)raw[(size_t)p * C + oc] == exp) m++;
            }
        printf("[%s] rotation match=%zu/%zu canary_ok=%d\n", label, m, n, canary_ok(raw, n));
    }
    for (int i = 0; i < N; i++) if (i <= (fail < 0 ? N - 1 : fail)) conv_release(cs[i]);
    for (int i = 0; i <= N; i++) buf_free(bs[i]);
    A->sub_destroy(sub);
}

static void test_C3() {
    printf("\n===== C3) N-node rotation chain in one subgraph =====\n");
    int ns[] = {8, 12, 15, 16};
    for (int N : ns) { char lab[32]; snprintf(lab, sizeof lab, "C3_N%d", N); chain_rotation(lab, N, 16); }
}

// C4 timing: 8-node chain in one subgraph vs 8 single-node subgraphs
static void test_C4() {
    printf("\n===== C4) launch+sync timing: single subgraph vs per-node subgraphs =====\n");
    const int N = 8, C = 16, H = 4, W = 4;
    size_t n = (size_t)H * W * C;
    std::vector<int8_t> w((size_t)C * C, 0);
    for (int oc = 0; oc < C; oc++) w[(size_t)oc * C + ((oc + 1) % C)] = 1;
    std::vector<int32_t> bias(C, 0);
    std::vector<int8_t> a(n);
    for (size_t i = 0; i < n; i++) a[i] = (int8_t)(((int)((i * 7 + 13) % 256)) - 128);

    // ---- single subgraph with N nodes ----
    {
        void *sub = new_sub("C4_single");
        if (!sub) return;
        std::vector<conv_inst> cs(N);
        std::vector<buf_t> bs(N + 1);
        for (int i = 0; i < N; i++) {
            if (conv_prepare(cs[i], H, W, C, C, 1, 1, 1, 0, 0, w, bias, DT_INT8, true, "C4s") != 0) {
                A->sub_destroy(sub); return;
            }
        }
        std::vector<uint8_t> pack = pack_i8_input(cs[0], a);
        alloc_canary(bs[0], pack.size(), 0xCD, "c4s_in"); buf_write(bs[0], pack.data(), pack.size());
        for (int i = 1; i <= N; i++) alloc_canary(bs[i], n, 0xCD, "c4s_mid");
        for (int i = 0; i < N; i++) {
            int rc = conv_add_node(cs[i], sub, (void *)bs[i].va, (void *)bs[i + 1].va, "c4s_node");
            if (rc != 0) { printf("[C4_single] node %d rc=%d\n", i, rc); return; }
        }
        midaSubgraphExecParams ep; memset(&ep, 0, sizeof ep);
        void *exec = nullptr;
        double t0 = now_ms();
        int rc = A->sub_instantiate(&exec, sub, &ep);
        double t_ins = now_ms() - t0;
        printf("[C4_single] instantiate rc=%d %.3fms\n", rc, t_ins);
        if (rc == 0 && exec) {
            // warmup + correctness
            int wrc = launch_sync(exec, "C4s_warm");
            int lr = launch_sync(exec, "C4s");
            std::vector<uint8_t> raw(n + 512);
            buf_read(bs[N], raw.data(), raw.size());
            size_t m = 0;
            for (int p = 0; p < H * W; p++)
                for (int oc = 0; oc < C; oc++)
                    if ((int8_t)raw[(size_t)p * C + oc] == a[(size_t)p * C + ((oc + N) % C)]) m++;
            printf("[C4_single] warm launch rc=%d  launch#2 rc=%d match=%zu/%zu (reuse_exec)\n", wrc, lr, m, n);
            const int K = 20;
            double best = 1e9, sum = 0;
            for (int k = 0; k < K; k++) {
                double dt = 0;
                int r = launch_sync(exec, "C4s_t", &dt);
                if (r != 0) { printf("[C4_single] iter %d launch rc=%d\n", k, r); break; }
                if (dt < best) best = dt;
                sum += dt;
            }
            printf("[C4_single] N=%d launch+sync avg=%.3f ms min=%.3f ms over %d iters\n", N, sum / K, best, K);
            A->sub_exec_destroy(exec);
        }
        for (int i = 0; i < N; i++) conv_release(cs[i]);
        for (int i = 0; i <= N; i++) buf_free(bs[i]);
        A->sub_destroy(sub);
    }

    // ---- per-node subgraphs ----
    {
        std::vector<conv_inst> cs(N);
        std::vector<void *> subs(N, nullptr), execs(N, nullptr);
        std::vector<buf_t> bs(N + 1);
        for (int i = 0; i < N; i++) {
            if (conv_prepare(cs[i], H, W, C, C, 1, 1, 1, 0, 0, w, bias, DT_INT8, true, "C4p") != 0)
                return;
        }
        std::vector<uint8_t> pack = pack_i8_input(cs[0], a);
        alloc_canary(bs[0], pack.size(), 0xCD, "c4p_in"); buf_write(bs[0], pack.data(), pack.size());
        for (int i = 1; i <= N; i++) alloc_canary(bs[i], n, 0xCD, "c4p_mid");
        double t0 = now_ms();
        int ok = 1;
        for (int i = 0; i < N; i++) {
            subs[i] = new_sub("C4p");
            if (!subs[i]) { ok = 0; break; }
            int rc = conv_add_node(cs[i], subs[i], (void *)bs[i].va, (void *)bs[i + 1].va, "c4p_node");
            if (rc != 0) { ok = 0; break; }
        }
        double t_create = now_ms() - t0;
        double t_ins = 0;
        if (ok) {
            for (int i = 0; i < N; i++) {
                midaSubgraphExecParams ep; memset(&ep, 0, sizeof ep);
                double s = now_ms();
                int rc = A->sub_instantiate(&execs[i], subs[i], &ep);
                t_ins += now_ms() - s;
                if (rc != 0 || !execs[i]) { printf("[C4_pernode] instantiate %d rc=%d\n", i, rc); ok = 0; break; }
            }
        }
        printf("[C4_pernode] create=%.3fms instantiate_total=%.3fms ok=%d\n", t_create, t_ins, ok);
        if (ok) {
            int lr = 0;
            for (int i = 0; i < N; i++) { lr = launch_sync(execs[i], "C4p_warm"); if (lr) break; }
            std::vector<uint8_t> raw(n + 512);
            buf_read(bs[N], raw.data(), raw.size());
            size_t m = 0;
            for (int p = 0; p < H * W; p++)
                for (int oc = 0; oc < C; oc++)
                    if ((int8_t)raw[(size_t)p * C + oc] == a[(size_t)p * C + ((oc + N) % C)]) m++;
            printf("[C4_pernode] warm launch rc=%d match=%zu/%zu\n", lr, m, n);
            const int K = 10;
            double sum_seq = 0, best_seq = 1e9;
            for (int k = 0; k < K; k++) {
                double t = 0;
                for (int i = 0; i < N; i++) {
                    double dt = 0;
                    int r = launch_sync(execs[i], "C4p_t", &dt);
                    if (r != 0) { printf("[C4_pernode] seq launch %d rc=%d\n", i, r); break; }
                    t += dt;
                }
                if (t < best_seq) best_seq = t;
                sum_seq += t;
            }
            printf("[C4_pernode] seq launch+sync (per-node, sync each): per-iter avg=%.3fms min=%.3fms (per-node avg=%.3fms)\n",
                   sum_seq / K, best_seq, sum_seq / K / N);
            // queued: launch all N then one sync per iteration
            double sum_q = 0, best_q = 1e9;
            for (int k = 0; k < K; k++) {
                midaLaunchConfig lc; memset(&lc, 0, sizeof lc);
                lc.cu_num = (uint32_t)env_int("FG_CU", 1);
                lc.performance_level = (uint32_t)env_int("FG_PERF", 0);
                lc.ddr_ratio = 1.0f; lc.fw_timeout = 10000; lc.name = "C4p_q";
                double t = now_ms();
                int rc = 0;
                for (int i = 0; i < N && rc == 0; i++) rc = A->stream_launch(execs[i], &lc, g_stream);
                if (rc == 0) rc = A->stream_sync(g_stream);
                double dt = now_ms() - t;
                if (rc != 0) { printf("[C4_pernode] queue iter %d rc=%d\n", k, rc); break; }
                if (dt < best_q) best_q = dt;
                sum_q += dt;
            }
            // verify after queued loop: warmup(1 iter)+seq(K iters)+queued(K iters) each rotate by N
            int tot = N * (1 + K + K);
            std::vector<uint8_t> rawq(n + 512);
            buf_read(bs[N], rawq.data(), rawq.size());
            size_t mq = 0;
            for (int p = 0; p < H * W; p++)
                for (int oc = 0; oc < C; oc++)
                    if ((int8_t)rawq[(size_t)p * C + oc] == a[(size_t)p * C + ((oc + tot) % C)]) mq++;
            printf("[C4_pernode] queued (launch all then 1 sync): per-iter avg=%.3fms min=%.3fms final_match=%zu/%zu (rot %d)\n",
                   sum_q / K, best_q, mq, n, tot % C);
        }
        for (int i = 0; i < N; i++) if (execs[i]) A->sub_exec_destroy(execs[i]);
        for (int i = 0; i < N; i++) if (subs[i]) A->sub_destroy(subs[i]);
        for (int i = 0; i < N; i++) conv_release(cs[i]);
        for (int i = 0; i <= N; i++) buf_free(bs[i]);
    }
}

static void test_C() {
    test_C1();
    run_chain4("C2a_scaleHALF", DT_HALF);
    run_chain4("C2b_scaleFLOAT", DT_FLOAT);
    test_C3();
}

// ===========================================================================
// FG2) large Gather / Pad HALF / Quantize HALF->INT8  (lead 18:37 request)
// ===========================================================================
static void md5_block(uint32_t st[4], const uint8_t *p) {
    static const uint32_t K[64] = {
        0xd76aa478u, 0xe8c7b756u, 0x242070dbu, 0xc1bdceeeu, 0xf57c0fafu, 0x4787c62au,
        0xa8304613u, 0xfd469501u, 0x698098d8u, 0x8b44f7afu, 0xffff5bb1u, 0x895cd7beu,
        0x6b901122u, 0xfd987193u, 0xa679438eu, 0x49b40821u, 0xf61e2562u, 0xc040b340u,
        0x265e5a51u, 0xe9b6c7aau, 0xd62f105du, 0x02441453u, 0xd8a1e681u, 0xe7d3fbc8u,
        0x21e1cde6u, 0xc33707d6u, 0xf4d50d87u, 0x455a14edu, 0xa9e3e905u, 0xfcefa3f8u,
        0x676f02d9u, 0x8d2a4c8au, 0xfffa3942u, 0x8771f681u, 0x6d9d6122u, 0xfde5380cu,
        0xa4beea44u, 0x4bdecfa9u, 0xf6bb4b60u, 0xbebfbc70u, 0x289b7ec6u, 0xeaa127fau,
        0xd4ef3085u, 0x04881d05u, 0xd9d4d039u, 0xe6db99e5u, 0x1fa27cf8u, 0xc4ac5665u,
        0xf4292244u, 0x432aff97u, 0xab9423a7u, 0xfc93a039u, 0x655b59c3u, 0x8f0ccc92u,
        0xffeff47du, 0x85845dd1u, 0x6fa87e4fu, 0xfe2ce6e0u, 0xa3014314u, 0x4e0811a1u,
        0xf7537e82u, 0xbd3af235u, 0x2ad7d2bbu, 0xeb86d391u};
    static const uint8_t S[64] = {
        7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22,
        5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20,
        4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
        6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21};
    uint32_t a = st[0], b = st[1], c = st[2], d = st[3], m[16];
    for (int i = 0; i < 16; i++)
        m[i] = (uint32_t)p[i * 4] | ((uint32_t)p[i * 4 + 1] << 8) |
               ((uint32_t)p[i * 4 + 2] << 16) | ((uint32_t)p[i * 4 + 3] << 24);
    for (int i = 0; i < 64; i++) {
        uint32_t f;
        int g;
        if (i < 16) { f = (b & c) | (~b & d); g = i; }
        else if (i < 32) { f = (d & b) | (~d & c); g = (5 * i + 1) & 15; }
        else if (i < 48) { f = b ^ c ^ d; g = (3 * i + 5) & 15; }
        else { f = c ^ (b | ~d); g = (7 * i) & 15; }
        uint32_t tmp = d;
        d = c;
        c = b;
        uint32_t x = a + f + K[i] + m[g];
        b = b + ((x << S[i]) | (x >> (32 - S[i])));
        a = tmp;
    }
    st[0] += a; st[1] += b; st[2] += c; st[3] += d;
}
static void md5_hex(const void *data, size_t n, char out[33]) {
    uint32_t st[4] = {0x67452301u, 0xefcdab89u, 0x98badcfeu, 0x10325476u};
    const uint8_t *p = (const uint8_t *)data;
    size_t i = 0;
    for (; i + 64 <= n; i += 64) md5_block(st, p + i);
    uint8_t tail[128];
    size_t rem = n - i;
    memcpy(tail, p + i, rem);
    tail[rem] = 0x80;
    size_t tot = rem + 1;
    while (tot % 64 != 56) tail[tot++] = 0;
    uint64_t bits = (uint64_t)n * 8;
    for (int k = 0; k < 8; k++) tail[tot++] = (uint8_t)((bits >> (8 * k)) & 0xff);
    md5_block(st, tail);
    if (tot > 64) md5_block(st, tail + 64);
    for (int k = 0; k < 4; k++)
        for (int j = 0; j < 4; j++) sprintf(out + (k * 4 + j) * 2, "%02x", (st[k] >> (8 * j)) & 0xff);
    out[32] = 0;
}

static std::vector<int32_t> idx_interleave(int N) {
    std::vector<int32_t> v((size_t)2 * N);
    for (int i = 0; i < N; i++) { v[2 * i] = i; v[2 * i + 1] = N + i; }
    return v;
}

static void gather_big_case(const char *label, int rows, int cols, int dtype,
                            const std::vector<int32_t> &idx, uint64_t data_off, int iters) {
    if (iters < 1) iters = 1;
    int esz = (dtype == DT_HALF) ? 2 : 1;
    size_t rowbytes = (size_t)cols * esz;
    size_t data_bytes = (size_t)rows * rowbytes;
    size_t K = idx.size();
    size_t out_bytes = K * rowbytes;
    printf("\n===== %s: gather dtype=%d rows=%d cols=%d rowbytes=%zu K=%zu data=%.2fMB out=%.2fMB off=%llu =====\n",
           label, dtype, rows, cols, rowbytes, K, data_bytes / 1048576.0,
           out_bytes / 1048576.0, (unsigned long long)data_off);
    std::vector<uint8_t> data(data_bytes);
    if (dtype == DT_HALF) {
        uint16_t *hp = (uint16_t *)data.data();
        size_t nh = data_bytes / 2;
        for (size_t r = 0; r < (size_t)rows; r++) {
            for (int c = 0; c < cols; c++) {
                size_t e = r * (size_t)cols + (size_t)c;
                if (e >= nh) break;
                if (c < 3) hp[e] = f2h((float)((r >> (10 * c)) & 1023));
                else {
                    float v = (float)((((uint32_t)r * (uint32_t)(c + 1) * 37u) ^ (uint32_t)(c * 101)) & 1023u) * 0.25f;
                    hp[e] = f2h(v);
                }
            }
        }
    } else {
        for (size_t r = 0; r < (size_t)rows; r++) {
            for (int c = 0; c < cols; c++) {
                size_t e = r * (size_t)cols + (size_t)c;
                if (e >= data_bytes) break;
                if (c < 4) data[e] = (uint8_t)((uint32_t)r >> (8 * c));
                else data[e] = (uint8_t)((((uint32_t)r * 2654435761u) >> (8 * ((c - 4) & 3))) ^
                                         (uint32_t)(c * 37) ^ (uint32_t)(r >> 8));
            }
        }
    }
    char md_d[33], md_o[33];
    md5_hex(data.data(), data.size(), md_d);
    buf_t bin, bi, bo;
    memset(&bin, 0, sizeof bin); memset(&bi, 0, sizeof bi); memset(&bo, 0, sizeof bo);
    if (alloc_canary(bin, (size_t)data_off + data_bytes, 0xCD, "gb_data") != 0) return;
    if (A->mem_cache_start) A->mem_cache_start(bin.mem);
    memcpy((uint8_t *)bin.cpu + data_off, data.data(), data_bytes);
    if (A->mem_cache_end) A->mem_cache_end(bin.mem);
    uint64_t data_va = bin.va + data_off;
    if (alloc_canary(bi, K * 4, 0xCD, "gb_idx") != 0) { buf_free(bin); return; }
    buf_write(bi, idx.data(), K * 4);
    if (alloc_canary(bo, out_bytes, 0xCD, "gb_out") != 0) {
        buf_free(bin); buf_free(bi); return;
    }
    int dd_in[2] = {rows, cols}, dd_out[2] = {(int)K, cols}, dd_ind[1] = {(int)K};
    void *in_d = mkdesc(dd_in, 2, LAYOUT_LINEAR, dtype, "gb_in");
    void *out_d = mkdesc(dd_out, 2, LAYOUT_LINEAR, dtype, "gb_out");
    void *ind_d = mkdesc(dd_ind, 1, LAYOUT_LINEAR, DT_INT32, "gb_ind");
    void *sub = new_sub(label);
    int rc = -1;
    if (sub) {
        rc = A->gather(g_xh, sub, 0, in_d, (void *)data_va, ind_d, (void *)bi.va, out_d,
                       (void *)bo.va);
        printf("[%s] gather_create rc=%d data_va=0x%llx out_va=0x%llx ind_va=0x%llx\n", label, rc,
               (unsigned long long)data_va, (unsigned long long)bo.va,
               (unsigned long long)bi.va);
    }
    if (rc == 0) {
        void *exec = nullptr;
        midaSubgraphExecParams ep;
        memset(&ep, 0, sizeof ep);
        double t0 = now_ms();
        int ir = A->sub_instantiate(&exec, sub, &ep);
        double ins = now_ms() - t0;
        printf("[%s] instantiate rc=%d %.3fms\n", label, ir, ins);
        if (ir == 0 && exec) {
            const int cfgs[2][2] = {{2, 2}, {1, 0}};
            for (int ci = 0; ci < 2; ci++) {
                int cu = cfgs[ci][0], perf = cfgs[ci][1];
                double wms = 0;
                int wr = launch_cfg(exec, label, cu, perf, &wms);
                double sum = 0, best = 1e18;
                int allrc = 0, done = 0;
                for (int k = 0; k < iters; k++) {
                    double ms = 0;
                    int lr = launch_cfg(exec, label, cu, perf, &ms);
                    if (lr != 0) { allrc = lr; break; }
                    sum += ms;
                    if (ms < best) best = ms;
                    done++;
                }
                printf("[%s] cfg CU=%d PERF=%d warm_rc=%d warm=%.3fms launch_rc=%d avg=%.3fms min=%.3fms (iters=%d)\n",
                       label, cu, perf, wr, wms, allrc, done ? sum / done : 0.0,
                       done ? best : 0.0, done);
            }
            std::vector<uint8_t> got(out_bytes + 512);
            buf_read(bo, got.data(), got.size());
            bool can = canary_ok(got, out_bytes);
            size_t mrows = 0, first_bad = (size_t)-1;
            for (size_t i = 0; i < K; i++) {
                int ri = idx[i];
                bool ok = ri >= 0 && ri < rows &&
                          memcmp(got.data() + i * rowbytes,
                                 data.data() + (size_t)ri * rowbytes, rowbytes) == 0;
                if (ok) mrows++;
                else if (first_bad == (size_t)-1) first_bad = i;
            }
            md5_hex(got.data(), out_bytes, md_o);
            printf("[%s] match_rows=%zu/%zu canary_ok=%d md5_out=%s md5_data=%s\n", label, mrows,
                   K, can, md_o, md_d);
            if (first_bad != (size_t)-1) {
                printf("[%s] first_bad row=%zu idx=%d got=", label, first_bad, idx[first_bad]);
                for (size_t b = 0; b < rowbytes && b < 16; b++)
                    printf("%02x", got[first_bad * rowbytes + b]);
                printf(" exp=");
                for (size_t b = 0; b < rowbytes && b < 16; b++)
                    printf("%02x", data[(size_t)idx[first_bad] * rowbytes + b]);
                printf("\n");
                auto dec = [&](size_t i) -> long {
                    const uint8_t *b = got.data() + i * rowbytes;
                    if (dtype == DT_HALF) {
                        const uint16_t *hp = (const uint16_t *)b;
                        long c0 = (long)(h2f(hp[0]) + 0.5f), c1 = (long)(h2f(hp[1]) + 0.5f),
                             c2 = (long)(h2f(hp[2]) + 0.5f);
                        return c0 + c1 * 1024 + c2 * 1048576;
                    }
                    uint32_t r = 0;
                    for (int c = 0; c < 4 && c < cols; c++) r |= (uint32_t)b[c] << (8 * c);
                    return (long)r;
                };
                std::vector<long> src(K);
                for (size_t i = 0; i < K; i++) src[i] = dec(i);
                size_t prefix = 0;
                while (prefix < K && src[prefix] == idx[prefix]) prefix++;
                size_t tail = 0;
                while (tail < K && src[K - 1 - tail] == idx[K - 1 - tail]) tail++;
                size_t shifted = 0, shift2 = 0;
                for (size_t i = 0; i + 65536 < K; i++) {
                    if (src[i] == idx[i + 65536]) shifted++;
                    if (i >= 32768 && src[i] == idx[i - 32768]) shift2++;
                }
                printf("[%s] map: prefix_ok=%zu tail_ok=%zu shifted_idx+65536=%zu shifted_idx-32768=%zu\n",
                       label, prefix, tail, shifted, shift2);
                printf("[%s] map_probe:", label);
                size_t pr[] = {0, 1, 2, 16384, 32766, 32767, 32768, 32769, 49152, 65534, 65535,
                               65536, 65537, 65538, 98304, 131070, 131071};
                for (size_t z = 0; z < sizeof(pr) / sizeof(pr[0]); z++) {
                    size_t i = pr[z];
                    if (i < K) printf(" i%zu:%ld", i, src[i]);
                }
                for (size_t i = (K > 3 ? K - 3 : 0); i < K; i++) printf(" i%zu:%ld", i, src[i]);
                printf("\n");
            }
            A->sub_exec_destroy(exec);
        }
    }
    if (sub) A->sub_destroy(sub);
    if (in_d) A->destroy_desc(in_d);
    if (out_d) A->destroy_desc(out_d);
    if (ind_d) A->destroy_desc(ind_d);
    buf_free(bin); buf_free(bi); buf_free(bo);
}

static void fg2_A_lvl1() {
    gather_big_case("A2_lvl1_16B", 2 * 130560, 16, DT_INT8, idx_interleave(130560), 0, 3);
}
static void fg2_A_lvl0() {
    gather_big_case("A1_lvl0_16B", 2 * 522240, 16, DT_INT8, idx_interleave(522240), 0, 3);
}
static void fg2_A_64() {
    gather_big_case("A3_64B_rows", 2 * 130560, 64, DT_INT8, idx_interleave(130560), 0, 3);
}
static void fg2_A_off() {
    gather_big_case("A4_off2088960_lvl0", 2 * 522240, 16, DT_INT8, idx_interleave(522240),
                    2088960, 2);
}
static void fg2_B() {
    std::vector<int32_t> idx(129600);
    for (int i = 0; i < 129600; i++) idx[i] = i;
    gather_big_case("B_gather_half_130560x16", 130560, 16, DT_HALF, idx, 0, 3);
}

static void fg2_scan() {
    int Ns[] = {16, 64, 256, 1024, 4096, 16384, 65536};
    for (int ni = 0; ni < 7; ni++) {
        int N = Ns[ni];
        char lbl[64];
        snprintf(lbl, sizeof lbl, "scan_i8_N%d", N);
        gather_big_case(lbl, 2 * N, 16, DT_INT8, idx_interleave(N), 0, 1);
    }
    std::vector<int32_t> ih(256);
    for (int i = 0; i < 256; i++) ih[i] = i;
    gather_big_case("scan_half_256x16", 256, 16, DT_HALF, ih, 0, 1);
    std::vector<int32_t> ih2(4096);
    for (int i = 0; i < 4096; i++) ih2[i] = i;
    gather_big_case("scan_half_4096x16", 4096, 16, DT_HALF, ih2, 0, 1);
    std::vector<int32_t> idx(261120);
    for (int i = 0; i < 261120; i++) idx[i] = i;
    gather_big_case("scan_i8_iota_261120x16", 261120, 16, DT_INT8, idx, 0, 1);
    std::vector<int32_t> idxh(129600);
    for (int i = 0; i < 129600; i++) idxh[i] = i;
    gather_big_case("scan_half_iota_130560x16", 130560, 16, DT_HALF, idxh, 0, 1);
}

static void fg2_scan2() {
    int Ns[] = {16384, 20000, 24576, 28672, 32768, 40960, 49152, 65536};
    for (int ni = 0; ni < 8; ni++) {
        int N = Ns[ni];
        char lbl[64];
        snprintf(lbl, sizeof lbl, "s2_i8_N%d", N);
        gather_big_case(lbl, 2 * N, 16, DT_INT8, idx_interleave(N), 0, 1);
    }
    int Hs[] = {4096, 8192, 16384, 32768, 65536};
    for (int hi = 0; hi < 5; hi++) {
        int H = Hs[hi];
        std::vector<int32_t> idx(H);
        for (int i = 0; i < H; i++) idx[i] = i;
        char lbl[64];
        snprintf(lbl, sizeof lbl, "s2_half_H%d", H);
        gather_big_case(lbl, H, 16, DT_HALF, idx, 0, 1);
    }
}

static void fg2_scan3() {
    auto iota = [](int n, int start) {
        std::vector<int32_t> v((size_t)n);
        for (int i = 0; i < n; i++) v[i] = start + i;
        return v;
    };
    auto modi = [](int n, int mod) {
        std::vector<int32_t> v((size_t)n);
        for (int i = 0; i < n; i++) v[i] = i % mod;
        return v;
    };
    // rows / K boundary with cols=16 (numel 1M at rows=K=65536)
    gather_big_case("s3_i8_r65536_k65536", 65536, 16, DT_INT8, iota(65536, 0), 0, 1);
    gather_big_case("s3_i8_r65537_k65536", 65537, 16, DT_INT8, iota(65536, 0), 0, 1);
    gather_big_case("s3_i8_r65536_k65537", 65536, 16, DT_INT8, iota(65537, 0), 0, 1);
    gather_big_case("s3_i8_r131072_k65536", 131072, 16, DT_INT8, iota(65536, 0), 0, 1);
    gather_big_case("s3_i8_r65536_k131072", 65536, 16, DT_INT8, modi(131072, 65536), 0, 1);
    gather_big_case("s3_i8_r131072_k65536_hi", 131072, 16, DT_INT8, iota(65536, 65536), 0, 1);
    // cols=4: numel small even with rows>65536
    gather_big_case("s3_i8_c4_r100000_k100000", 100000, 4, DT_INT8, iota(100000, 0), 0, 1);
    gather_big_case("s3_i8_c4_r300000_k300000", 300000, 4, DT_INT8, iota(300000, 0), 0, 1);
    // cols=64: numel 1M at rows=16384
    gather_big_case("s3_i8_c64_r16384_k16384", 16384, 64, DT_INT8, iota(16384, 0), 0, 1);
    gather_big_case("s3_i8_c64_r16400_k16384", 16400, 64, DT_INT8, iota(16384, 0), 0, 1);
    gather_big_case("s3_i8_c64_r16384_k16400", 16384, 64, DT_INT8, modi(16400, 16384), 0, 1);
    gather_big_case("s3_i8_c64_r16400_k16400", 16400, 64, DT_INT8, modi(16400, 16384), 0, 1);
    // half
    gather_big_case("s3_h_r65536_k65536", 65536, 16, DT_HALF, iota(65536, 0), 0, 1);
    gather_big_case("s3_h_r65537_k65536", 65537, 16, DT_HALF, iota(65536, 0), 0, 1);
    gather_big_case("s3_h_r65536_k65537", 65536, 16, DT_HALF, iota(65537, 0), 0, 1);
    gather_big_case("s3_h_r130560_k65536", 130560, 16, DT_HALF, iota(65536, 0), 0, 1);
    gather_big_case("s3_h_r130560_k129600", 130560, 16, DT_HALF, modi(129600, 130560), 0, 1);
}

static void fg2_chunk() {
    // 1) output pointer offset alignment test: node writes 2 rows at out_va + off
    {
        int rows = 16, cols = 16, K = 2;
        size_t rowbytes = 16, out_rows = 16;
        std::vector<uint8_t> data(rows * rowbytes);
        for (size_t r = 0; r < (size_t)rows; r++)
            for (int c = 0; c < cols; c++)
                data[r * rowbytes + c] = (uint8_t)((c < 4) ? ((uint32_t)r >> (8 * c))
                                                           : (r * 37u + c * 11u));
        int32_t idxv[2] = {3, 9};
        buf_t bin, bi, bo;
        memset(&bin, 0, sizeof bin); memset(&bi, 0, sizeof bi); memset(&bo, 0, sizeof bo);
        alloc_canary(bin, data.size(), 0xCD, "ch_data");
        buf_write(bin, data.data(), data.size());
        alloc_canary(bi, 8, 0xCD, "ch_idx");
        buf_write(bi, idxv, 8);
        alloc_canary(bo, out_rows * rowbytes, 0xCD, "ch_out");
        int din[2] = {rows, cols}, dind[1] = {K};
        void *in_d = mkdesc(din, 2, LAYOUT_LINEAR, DT_INT8, "ch_in");
        void *ind_d = mkdesc(dind, 1, LAYOUT_LINEAR, DT_INT32, "ch_ind");
        int offs[] = {16, 32, 48, 64, 128};
        for (int oi = 0; oi < 5; oi++) {
            int off = offs[oi];
            // restore canary
            std::vector<uint8_t> can(out_rows * rowbytes, 0xCD);
            buf_write(bo, can.data(), can.size());
            int dout[2] = {K, cols};
            void *out_d = mkdesc(dout, 2, LAYOUT_LINEAR, DT_INT8, "ch_outd");
            void *sub = new_sub("chalign");
            int rc = A->gather(g_xh, sub, 0, in_d, (void *)bin.va, ind_d, (void *)bi.va, out_d,
                               (void *)(bo.va + off));
            std::vector<uint8_t> got(out_rows * rowbytes);
            int lr = -99;
            if (rc == 0) {
                midaSubgraphExecParams ep;
                memset(&ep, 0, sizeof ep);
                void *exec = nullptr;
                lr = -98;
                if (A->sub_instantiate(&exec, sub, &ep) == 0 && exec) {
                    double ms = 0;
                    lr = launch_cfg(exec, "chalign", 1, 0, &ms);
                    buf_read(bo, got.data(), got.size());
                    A->sub_exec_destroy(exec);
                }
            }
            int row_off = off / (int)rowbytes;
            bool ok0 = (off % rowbytes == 0), okv = false, rest = true;
            if (ok0) {
                okv = memcmp(got.data() + row_off * rowbytes, data.data() + 3 * rowbytes, rowbytes) == 0 &&
                      memcmp(got.data() + (row_off + 1) * rowbytes, data.data() + 9 * rowbytes, rowbytes) == 0;
                for (int r = 0; r < (int)out_rows; r++) {
                    if (r == row_off || r == row_off + 1) continue;
                    for (size_t b = 0; b < rowbytes; b++)
                        if (got[r * rowbytes + b] != 0xCD) rest = false;
                }
            }
            printf("\n[chunk_align] off=%d rc=%d launch_rc=%d row_off=%d aligned=%d vals_ok=%d rest_canary=%d\n",
                   off, rc, lr, row_off, ok0, okv, rest);
            A->sub_destroy(sub);
            A->destroy_desc(out_d);
        }
        A->destroy_desc(in_d);
        A->destroy_desc(ind_d);
        buf_free(bin); buf_free(bi); buf_free(bo);
    }
    // 2) two gather nodes, 131072 rows total (K=65536 each), second writes out+1MB
    {
        int rows = 131072, cols = 16;
        size_t rowbytes = 16, Kper = 65536;
        std::vector<uint8_t> data((size_t)rows * rowbytes);
        for (size_t r = 0; r < (size_t)rows; r++)
            for (int c = 0; c < cols; c++) {
                size_t e = r * rowbytes + c;
                if (c < 4) data[e] = (uint8_t)((uint32_t)r >> (8 * c));
                else data[e] = (uint8_t)((((uint32_t)r * 2654435761u) >> (8 * ((c - 4) & 3))) ^
                                         (uint32_t)(c * 37) ^ (uint32_t)(r >> 8));
            }
        std::vector<int32_t> idx((size_t)2 * Kper);
        for (size_t i = 0; i < idx.size(); i++) idx[i] = (int32_t)i;
        buf_t bin, bi, bo;
        memset(&bin, 0, sizeof bin); memset(&bi, 0, sizeof bi); memset(&bo, 0, sizeof bo);
        alloc_canary(bin, data.size(), 0xCD, "c2_data");
        buf_write(bin, data.data(), data.size());
        alloc_canary(bi, idx.size() * 4, 0xCD, "c2_idx");
        buf_write(bi, idx.data(), idx.size() * 4);
        size_t out_bytes = (size_t)2 * Kper * rowbytes;
        alloc_canary(bo, out_bytes, 0xCD, "c2_out");
        int din[2] = {rows, cols}, dind[1] = {(int)Kper}, dout[2] = {(int)Kper, cols};
        void *in_d = mkdesc(din, 2, LAYOUT_LINEAR, DT_INT8, "c2_in");
        void *ind_d = mkdesc(dind, 1, LAYOUT_LINEAR, DT_INT32, "c2_ind");
        void *out_d = mkdesc(dout, 2, LAYOUT_LINEAR, DT_INT8, "c2_outd");
        void *sub = new_sub("c2_two");
        int rc0 = A->gather(g_xh, sub, 0, in_d, (void *)bin.va, ind_d, (void *)bi.va, out_d,
                            (void *)bo.va);
        int rc1 = A->gather(g_xh, sub, 0, in_d, (void *)bin.va, ind_d,
                            (void *)(bi.va + Kper * 4), out_d,
                            (void *)(bo.va + Kper * rowbytes + 32 * 1024 * 0));
        printf("\n[chunk2] gather rc0=%d rc1=%d out_va=0x%llx out2_va=0x%llx\n", rc0, rc1,
               (unsigned long long)bo.va, (unsigned long long)(bo.va + Kper * rowbytes));
        if (rc0 == 0 && rc1 == 0) {
            midaSubgraphExecParams ep;
            memset(&ep, 0, sizeof ep);
            void *exec = nullptr;
            double t0 = now_ms();
            int ir = A->sub_instantiate(&exec, sub, &ep);
            double ins = now_ms() - t0;
            if (ir == 0 && exec) {
                double ms = 0;
                int lr = launch_cfg(exec, "chunk2", 2, 2, &ms);
                std::vector<uint8_t> got(out_bytes + 64);
                buf_read(bo, got.data(), got.size());
                size_t match = 0;
                for (size_t r = 0; r < (size_t)2 * Kper; r++)
                    if (memcmp(got.data() + r * rowbytes, data.data() + r * rowbytes, rowbytes) == 0)
                        match++;
                char m1[33], m2[33];
                md5_hex(got.data(), out_bytes, m1);
                md5_hex(data.data(), data.size(), m2);
                printf("[chunk2] ins=%.3fms launch_rc=%d ms=%.3f match=%zu/%zu md5_out=%s md5_exp=%s\n",
                       ins, lr, ms, match, (size_t)2 * Kper, m1, m2);
                A->sub_exec_destroy(exec);
            }
        }
        A->sub_destroy(sub);
        A->destroy_desc(in_d); A->destroy_desc(ind_d); A->destroy_desc(out_d);
        buf_free(bin); buf_free(bi); buf_free(bo);
    }
}

static void fg2_diag() {
    auto iota = [](int n) {
        std::vector<int32_t> v((size_t)n);
        for (int i = 0; i < n; i++) v[i] = i;
        return v;
    };
    gather_big_case("d_i8_c16_r65536_k65537", 65536, 16, DT_INT8, iota(65537), 0, 1);
    gather_big_case("d_i8_c16_r65538_k65538", 65538, 16, DT_INT8, iota(65538), 0, 1);
    gather_big_case("d_i8_c16_r70000_k70000", 70000, 16, DT_INT8, iota(70000), 0, 1);
    gather_big_case("d_i8_c16_r100000_k100000", 100000, 16, DT_INT8, iota(100000), 0, 1);
    gather_big_case("d_i8_c16_r200000_k200000", 200000, 16, DT_INT8, iota(200000), 0, 1);
    gather_big_case("d_i8_c4_r100000_k100000", 100000, 4, DT_INT8, iota(100000), 0, 1);
    gather_big_case("d_h_c16_r130560_k129600", 130560, 16, DT_HALF, iota(129600), 0, 1);
}

static void fill_gather_data(std::vector<uint8_t> &data, int rows, int cols, int dtype) {
    if (dtype == DT_HALF) {
        uint16_t *hp = (uint16_t *)data.data();
        size_t nh = data.size() / 2;
        for (size_t r = 0; r < (size_t)rows; r++)
            for (int c = 0; c < cols; c++) {
                size_t e = r * (size_t)cols + (size_t)c;
                if (e >= nh) break;
                if (c < 3) hp[e] = f2h((float)((r >> (10 * c)) & 1023));
                else {
                    float v = (float)((((uint32_t)r * (uint32_t)(c + 1) * 37u) ^ (uint32_t)(c * 101)) & 1023u) * 0.25f;
                    hp[e] = f2h(v);
                }
            }
    } else {
        for (size_t r = 0; r < (size_t)rows; r++)
            for (int c = 0; c < cols; c++) {
                size_t e = r * (size_t)cols + (size_t)c;
                if (e >= data.size()) break;
                if (c < 4) data[e] = (uint8_t)((uint32_t)r >> (8 * c));
                else data[e] = (uint8_t)((((uint32_t)r * 2654435761u) >> (8 * ((c - 4) & 3))) ^
                                         (uint32_t)(c * 37) ^ (uint32_t)(r >> 8));
            }
    }
}

static void quant_big_case(const char *label, int H, int W, int C, int out_dt, int mode,
                           int iters) {
    if (iters < 1) iters = 1;
    int dims[4] = {1, H, W, C}, sdims[1] = {1};
    size_t n = (size_t)H * W * C;
    printf("\n===== %s: Quantize HALF->%s {1,%d,%d,%d} n=%zu (%.2fM) scale=HALF(1.0) zp=0 %s =====\n",
           label, out_dt == DT_INT8 ? "INT8" : "UINT8", H, W, C, n, n / 1048576.0,
           mode == 0 ? "int_pattern(-128..127)" : "frac_pattern(-256..255.5)");
    std::vector<uint8_t> inb(n * 2), exp(n), relu(n);
    uint16_t *hp = (uint16_t *)inb.data();
    for (size_t e = 0; e < n; e++) {
        float f;
        if (mode == 0)
            f = (float)((int)((e * 7u + (e >> 11) * 13u) % 256u) - 128);
        else
            f = (float)((int)((e * 13u + (e >> 11) * 7u) % 512u) - 256) + ((e & 1) ? 0.5f : 0.0f);
        uint16_t hb = f2h(f);
        hp[e] = hb;
        float x = h2f(hb);
        long q = x >= 0 ? (long)floorf(x + 0.5f) : (long)ceilf(x - 0.5f);
        if (out_dt == DT_INT8) {
            if (q < -128) q = -128;
            if (q > 127) q = 127;
        } else {
            if (q < 0) q = 0;
            if (q > 255) q = 255;
        }
        exp[e] = (uint8_t)(q & 0xff);
        relu[e] = (uint8_t)(x > 0 ? (int)f2h(x) == 0 ? 0 : (int)x : 0);
    }
    char md_i[33], md_o[33], md_e[33];
    md5_hex(inb.data(), inb.size(), md_i);
    md5_hex(exp.data(), exp.size(), md_e);
    buf_t bi, bo, bs, bz;
    memset(&bi, 0, sizeof bi); memset(&bo, 0, sizeof bo);
    memset(&bs, 0, sizeof bs); memset(&bz, 0, sizeof bz);
    if (alloc_canary(bi, inb.size(), 0xCD, "q_in") != 0) return;
    buf_write(bi, inb.data(), inb.size());
    if (alloc_canary(bo, n, 0xCD, "q_out") != 0) { buf_free(bi); return; }
    if (alloc_canary(bs, 8, 0xCD, "q_sc") != 0) { buf_free(bi); buf_free(bo); return; }
    if (alloc_canary(bz, 8, 0xCD, "q_zp") != 0) {
        buf_free(bi); buf_free(bo); buf_free(bs); return;
    }
    uint16_t su = f2h(1.0f);
    uint8_t zb = 0;
    buf_write(bs, &su, 2);
    buf_write(bz, &zb, 1);
    void *sub = new_sub(label);
    void *ind = mkdesc(dims, 4, LAYOUT_NHWC, DT_HALF, "q_in");
    void *od = mkdesc(dims, 4, LAYOUT_NHWC, out_dt, "q_out");
    void *sd = mkdesc(sdims, 1, LAYOUT_NHWC, DT_HALF, "q_sc");
    void *zd = mkdesc(sdims, 1, LAYOUT_NHWC, out_dt, "q_zp");
    int rc = A->quantize(g_xh, sub, 3, 1, 0, ind, (void *)bi.va, sd, (void *)bs.va, zd,
                         (void *)bz.va, od, (void *)bo.va);
    printf("[%s] quantize_create rc=%d\n", label, rc);
    if (rc == 0) {
        void *exec = nullptr;
        midaSubgraphExecParams ep;
        memset(&ep, 0, sizeof ep);
        double t0 = now_ms();
        int ir = A->sub_instantiate(&exec, sub, &ep);
        double ins = now_ms() - t0;
        printf("[%s] instantiate rc=%d %.3fms\n", label, ir, ins);
        if (ir == 0 && exec) {
            const int cfgs[2][2] = {{2, 2}, {1, 0}};
            for (int ci = 0; ci < 2; ci++) {
                int cu = cfgs[ci][0], perf = cfgs[ci][1];
                double wms = 0;
                int wr = launch_cfg(exec, label, cu, perf, &wms);
                double sum = 0, best = 1e18;
                int allrc = 0, done = 0;
                for (int k = 0; k < iters; k++) {
                    double ms = 0;
                    int lr = launch_cfg(exec, label, cu, perf, &ms);
                    if (lr != 0) { allrc = lr; break; }
                    sum += ms;
                    if (ms < best) best = ms;
                    done++;
                }
                printf("[%s] cfg CU=%d PERF=%d warm_rc=%d warm=%.3fms launch_rc=%d avg=%.3fms min=%.3fms (iters=%d)\n",
                       label, cu, perf, wr, wms, allrc, done ? sum / done : 0.0,
                       done ? best : 0.0, done);
            }
            std::vector<uint8_t> got(n + 512);
            buf_read(bo, got.data(), got.size());
            size_t match = 0, rmatch = 0, first_bad = (size_t)-1;
            for (size_t e = 0; e < n; e++) {
                if (got[e] == exp[e]) match++;
                else if (first_bad == (size_t)-1) first_bad = e;
                if (got[e] == relu[e]) rmatch++;
            }
            bool can = canary_ok(got, n);
            md5_hex(got.data(), n, md_o);
            printf("[%s] match=%zu/%zu canary_ok=%d md5_out=%s md5_exp=%s md5_in=%s\n", label,
                   match, n, can, md_o, md_e, md_i);
            if (mode == 0)
                printf("[%s] relu_max_match=%zu/%zu\n", label, rmatch, n);
            if (first_bad != (size_t)-1)
                printf("[%s] first_bad e=%zu got=%u exp=%u\n", label, first_bad,
                       (unsigned)got[first_bad], (unsigned)exp[first_bad]);
            A->sub_exec_destroy(exec);
        }
    }
    A->destroy_desc(ind); A->destroy_desc(sd); A->destroy_desc(zd); A->destroy_desc(od);
    A->sub_destroy(sub);
    buf_free(bi); buf_free(bo); buf_free(bs); buf_free(bz);
}

static void act_big_case(const char *label, int H, int W, int C, int unary, int iters) {
    if (iters < 1) iters = 1;
    int dims[4] = {1, H, W, C};
    size_t n = (size_t)H * W * C;
    printf("\n===== %s: Activation(unary=%d) HALF {1,%d,%d,%d} n=%zu (%.2fM) =====\n", label,
           unary, H, W, C, n, n / 1048576.0);
    std::vector<uint8_t> inb(n * 2), expb(n * 2);
    uint16_t *ip = (uint16_t *)inb.data(), *epx = (uint16_t *)expb.data();
    for (size_t e = 0; e < n; e++) {
        float f;
        if (unary == 4) f = (float)((int)((e * 11u + (e >> 11) * 5u) % 2001u) - 1000) * 0.25f;
        else f = ((e & 1) ? -1.0f : 1.0f) * (float)((int)((e * 11u + (e >> 11) * 5u) % 2001u) - 1000) * 0.25f;
        uint16_t hb = f2h(f);
        ip[e] = hb;
        float x = h2f(hb);
        if (unary == 4) epx[e] = (x > 0) ? hb : 0;
        else if (unary == 5) epx[e] = (x >= 0) ? hb : 0;
        else epx[e] = hb;
    }
    char md_i[33], md_o[33];
    md5_hex(inb.data(), inb.size(), md_i);
    buf_t bi, bo;
    memset(&bi, 0, sizeof bi); memset(&bo, 0, sizeof bo);
    if (alloc_canary(bi, inb.size(), 0xCD, "a_in") != 0) return;
    buf_write(bi, inb.data(), inb.size());
    if (alloc_canary(bo, inb.size(), 0xCD, "a_out") != 0) { buf_free(bi); return; }
    printf("[%s] va in=0x%llx out=0x%llx cpu in=%p out=%p names a_in/a_out dims={%d,%d,%d,%d}\n",
           label, (unsigned long long)bi.va, (unsigned long long)bo.va, bi.cpu, bo.cpu,
           dims[0], dims[1], dims[2], dims[3]);
    void *sub = new_sub(label);
    void *ind = mkdesc(dims, 4, LAYOUT_NHWC, DT_HALF, "a_in");
    void *od = mkdesc(dims, 4, LAYOUT_NHWC, DT_HALF, "a_out");
    int rc = A->activation(g_xh, sub, 0x100000, ind, (void *)bi.va, od, (void *)bo.va, unary, 0);
    printf("[%s] activation_create rc=%d\n", label, rc);
    if (rc == 0) {
        void *exec = nullptr;
        midaSubgraphExecParams ep;
        memset(&ep, 0, sizeof ep);
        double t0 = now_ms();
        int ir = A->sub_instantiate(&exec, sub, &ep);
        double ins = now_ms() - t0;
        printf("[%s] instantiate rc=%d %.3fms\n", label, ir, ins);
        if (ir == 0 && exec) {
            const int cfgs[2][2] = {{2, 2}, {1, 0}};
            for (int ci = 0; ci < 2; ci++) {
                int cu = cfgs[ci][0], perf = cfgs[ci][1];
                double wms = 0;
                int wr = launch_cfg(exec, label, cu, perf, &wms);
                printf("[%s] cfg CU=%d PERF=%d warm_rc=%d warm=%.3fms\n", label, cu, perf, wr, wms);
                double sum = 0, best = 1e18;
                int allrc = 0, done = 0;
                for (int k = 0; k < iters; k++) {
                    double ms = 0;
                    int lr = launch_cfg(exec, label, cu, perf, &ms);
                    if (lr != 0) { allrc = lr; break; }
                    sum += ms;
                    if (ms < best) best = ms;
                    done++;
                }
                printf("[%s] launch_rc=%d avg=%.3fms min=%.3fms (iters=%d)\n", label, allrc,
                       done ? sum / done : 0.0, done ? best : 0.0, done);
            }
            std::vector<uint8_t> got(inb.size() + 512);
            buf_read(bo, got.data(), got.size());
            size_t match = 0, first_bad = (size_t)-1;
            const uint16_t *gp = (const uint16_t *)got.data();
            const uint16_t *ip2 = (const uint16_t *)inb.data();
            size_t eq_in = 0;
            for (size_t e = 0; e < n; e++) if (gp[e] == ip2[e]) eq_in++;
            for (size_t e = 0; e < n; e++) {
                if (gp[e] == epx[e]) match++;
                else if (first_bad == (size_t)-1) first_bad = e;
            }
            bool can = canary_ok(got, inb.size());
            std::vector<uint8_t> back(inb.size());
            buf_read(bi, back.data(), back.size());
            size_t chg_in = 0;
            for (size_t k = 0; k < back.size(); k++) if (back[k] != inb[k]) chg_in++;
            printf("[%s] in_changed=%zu/%zu got0=%04x in0=%04x\n", label, chg_in, back.size(),
                   (unsigned)gp[0], (unsigned)ip2[0]);
            md5_hex(got.data(), inb.size(), md_o);
            printf("[%s] match=%zu/%zu eq_in=%zu/%zu canary_ok=%d md5_out=%s md5_in=%s\n", label,
                   match, n, eq_in, n, can, md_o, md_i);
            if (first_bad != (size_t)-1)
                printf("[%s] first_bad e=%zu got=%04x exp=%04x\n", label, first_bad,
                       (unsigned)gp[first_bad], (unsigned)epx[first_bad]);
            A->sub_exec_destroy(exec);
        }
    }
    A->destroy_desc(ind); A->destroy_desc(od);
    A->sub_destroy(sub);
    buf_free(bi); buf_free(bo);
}

static void fg2_qa() { quant_big_case("QA_half_to_uint8_relu", 272, 480, 16, DT_UINT8, 0, 3); }
static void fg2_qb1() { quant_big_case("QB1_272x480x32_i8", 272, 480, 32, DT_INT8, 1, 2); }
static void fg2_qb2() { quant_big_case("QB2_272x480x32_u8", 272, 480, 32, DT_UINT8, 1, 2); }
static void fg2_qb3() { quant_big_case("QB3_136x240x64_i8", 136, 240, 64, DT_INT8, 1, 2); }
static void fg2_qb4() { quant_big_case("QB4_136x240x64_u8", 136, 240, 64, DT_UINT8, 1, 2); }
static void act_big_case2(const char *label, int H, int W, int C, int unary, int mode) {
    int dims[4] = {1, H, W, C};
    size_t n = (size_t)H * W * C;
    std::vector<uint8_t> inb(n * 2), expb(n * 2);
    uint16_t *ip = (uint16_t *)inb.data(), *epx = (uint16_t *)expb.data();
    for (size_t e = 0; e < n; e++) {
        float f = (float)((int)((e * 11u + (e >> 11) * 5u) % 2001u) - 1000) * 0.25f;
        uint16_t hb = f2h(f);
        ip[e] = hb;
        float x = h2f(hb);
        epx[e] = (x > 0) ? hb : 0;
    }
    void *sub = nullptr, *ind = nullptr, *od = nullptr;
    buf_t bi, bo;
    memset(&bi, 0, sizeof bi); memset(&bo, 0, sizeof bo);
    if (mode & 2) {
        alloc_canary(bi, inb.size(), 0xCD, "a_in");
        buf_write(bi, inb.data(), inb.size());
        alloc_canary(bo, inb.size(), 0xCD, "a_out");
        sub = new_sub("LEG2");
        ind = mkdesc(dims, 4, LAYOUT_NHWC, DT_HALF, "a_in");
        od = mkdesc(dims, 4, LAYOUT_NHWC, DT_HALF, "a_out");
    } else {
        sub = new_sub("LEG2");
        ind = mkdesc(dims, 4, LAYOUT_NHWC, DT_HALF, "act_in");
        od = mkdesc(dims, 4, LAYOUT_NHWC, DT_HALF, "act_out");
        buf_alloc(g_dev, &bi, inb.size(), "act_in");
        buf_alloc(g_dev, &bo, inb.size() + 512, "act_out");
        buf_zero(bo, 0xCD, inb.size() + 512);
        buf_write(bi, inb.data(), inb.size());
    }
    int rc = A->activation(g_xh, sub, 0x100000, ind, (void *)bi.va, od, (void *)bo.va, unary, 0);
    printf("[%s] act2 mode=%d rc=%d\n", label, mode, rc);
    if (rc == 0) {
        double ins = 0, run = 0;
        int lr = -99;
        if (mode & 1) {
            midaSubgraphExecParams ep;
            memset(&ep, 0, sizeof ep);
            void *exec = nullptr;
            int ir = A->sub_instantiate(&exec, sub, &ep);
            if (ir == 0 && exec) {
                const int cfgs[2][2] = {{2, 2}, {1, 0}};
                lr = 0;
                for (int ci = 0; ci < 2; ci++) {
                    double wms = 0;
                    launch_cfg(exec, label, cfgs[ci][0], cfgs[ci][1], &wms);
                    for (int k = 0; k < 3; k++) {
                        double ms = 0;
                        lr = launch_cfg(exec, label, cfgs[ci][0], cfgs[ci][1], &ms);
                        if (lr != 0) break;
                    }
                }
                A->sub_exec_destroy(exec);
            } else lr = ir;
        } else {
            lr = run_sub(sub, "LEG2", &ins, &run);
        }
        std::vector<uint8_t> got(inb.size() + 512);
        buf_read(bo, got.data(), got.size());
        const uint16_t *gp = (const uint16_t *)got.data();
        size_t match = 0, eqin = 0;
        for (size_t e = 0; e < n; e++) {
            if (gp[e] == epx[e]) match++;
            if (gp[e] == ip[e]) eqin++;
        }
        printf("[%s] act2 lr=%d run=%.3f match=%zu/%zu eq_in=%zu/%zu got0=%04x in0=%04x\n",
               label, lr, run, match, n, eqin, n, (unsigned)gp[0], (unsigned)ip[0]);
    }
    A->destroy_desc(ind); A->destroy_desc(od);
    A->sub_destroy(sub);
    buf_free(bi); buf_free(bo);
}

static void act_seq(const char *label, int H, int W, int C, int unary, int cu0, int perf0,
                    int n0, int cu1, int perf1, int n1) {
    int dims[4] = {1, H, W, C};
    size_t n = (size_t)H * W * C;
    std::vector<uint8_t> inb(n * 2), expb(n * 2);
    uint16_t *ip = (uint16_t *)inb.data(), *epx = (uint16_t *)expb.data();
    for (size_t e = 0; e < n; e++) {
        float f = (float)((int)((e * 11u + (e >> 11) * 5u) % 2001u) - 1000) * 0.25f;
        uint16_t hb = f2h(f);
        ip[e] = hb;
        float x = h2f(hb);
        epx[e] = (unary == 4) ? ((x > 0) ? hb : 0) : hb;
    }
    void *sub = new_sub(label);
    void *ind = mkdesc(dims, 4, LAYOUT_NHWC, DT_HALF, "act_in");
    void *od = mkdesc(dims, 4, LAYOUT_NHWC, DT_HALF, "act_out");
    buf_t bi, bo;
    memset(&bi, 0, sizeof bi); memset(&bo, 0, sizeof bo);
    buf_alloc(g_dev, &bi, inb.size() + 512, "act_in");
    buf_alloc(g_dev, &bo, inb.size() + 512, "act_out");
    buf_zero(bi, 0xCD, inb.size() + 512);
    buf_zero(bo, 0xCD, inb.size() + 512);
    buf_write(bi, inb.data(), inb.size());
    int rc = A->activation(g_xh, sub, 0x100000, ind, (void *)bi.va, od, (void *)bo.va, unary, 0);
    printf("[%s] act rc=%d\n", label, rc);
    if (rc != 0) return;
    midaSubgraphExecParams ep;
    memset(&ep, 0, sizeof ep);
    void *exec = nullptr;
    int ir = A->sub_instantiate(&exec, sub, &ep);
    printf("[%s] instantiate ir=%d\n", label, ir);
    if (ir != 0 || !exec) return;
    std::vector<uint8_t> got(inb.size() + 512);
    const uint16_t *gp = (const uint16_t *)got.data();
    auto check = [&](const char *tag) {
        buf_read(bo, got.data(), got.size());
        size_t match = 0, eqin = 0;
        for (size_t e = 0; e < n; e++) {
            if (gp[e] == epx[e]) match++;
            if (gp[e] == ip[e]) eqin++;
        }
        printf("[%s] %s match=%zu/%zu eq_in=%zu/%zu got0=%04x\n", label, tag, match, n, eqin, n,
               (unsigned)gp[0]);
    };
    for (int k = 0; k < n0; k++) {
        double ms = 0;
        int lr = launch_cfg(exec, label, cu0, perf0, &ms);
        char tag[64];
        snprintf(tag, sizeof tag, "cfg(%d,%d)#%d lr=%d %.3fms", cu0, perf0, k, lr, ms);
        check(tag);
    }
    for (int k = 0; k < n1; k++) {
        double ms = 0;
        int lr = launch_cfg(exec, label, cu1, perf1, &ms);
        char tag[64];
        snprintf(tag, sizeof tag, "cfg(%d,%d)#%d lr=%d %.3fms", cu1, perf1, k, lr, ms);
        check(tag);
    }
    A->sub_exec_destroy(exec);
    A->destroy_desc(ind); A->destroy_desc(od);
    A->sub_destroy(sub);
    buf_free(bi); buf_free(bo);
}
static void fg2_seq1() { act_seq("SEQ_1_8x", 4, 4, 16, 4, 1, 0, 8, 1, 0, 0); }
static void fg2_seq2() { act_seq("SEQ_2_8x", 4, 4, 16, 4, 2, 2, 8, 2, 2, 0); }
static void fg2_seq3() { act_seq("SEQ_2to1", 4, 4, 16, 4, 2, 2, 2, 1, 0, 2); }
static void fg2_seq4() { act_seq("SEQ_1to2", 4, 4, 16, 4, 1, 0, 2, 2, 2, 2); }
static void fg2_seq5() { act_seq("SEQ_neg", 4, 4, 16, 15, 1, 0, 4, 1, 0, 0); }
static void fg2_seqbig() { act_seq("SEQ_BIG_272x480x32", 272, 480, 32, 4, 2, 2, 1, 1, 0, 0); }

static void fg2_act64() { act_big_case("ACT_64x40x32", 64, 40, 32, 4, 3); }
static void fg2_act2_4x4() { act_big_case2("ACT2_1x4x4x16", 4, 4, 16, 4, 0); }
static void fg2_act2_512() { act_big_case2("ACT2_1x1x1x512", 1, 1, 512, 4, 0); }
static void fg2_act2_loop() { act_big_case2("ACT2_L", 4, 4, 16, 4, 1); }
static void fg2_act2_buf1st() { act_big_case2("ACT2_B", 4, 4, 16, 4, 2); }
static void fg2_act2_both() { act_big_case2("ACT2_LB", 4, 4, 16, 4, 3); }
// Exact copy of xnnl_ops_probe2.cpp act_call A1 flow for bisecting.
static void legacy_act() {
    const int N = 512;
    int d[4] = {1, 1, 1, N};
    std::vector<uint16_t> hin(N);
    for (int i = 0; i < N; i++) {
        float v = (i - 160) * 0.5f;
        if (i == 0) v = -0.0f;
        if (i == 1) v = 0.0f;
        if (i == 2) v = h2f(0x0001);
        if (i == 3) v = h2f(0x8001);
        if (i == 4) v = 65504.0f;
        if (i == 5) v = -65504.0f;
        if (i == 6) v = -1e-7f;
        if (i == 7) v = 1e-7f;
        if (i == 8) v = -1.0f;
        if (i == 9) v = 1.0f;
        hin[i] = f2h(v);
    }
    std::vector<uint8_t> hb(N * 2);
    memcpy(hb.data(), hin.data(), N * 2);
    void *sub = new_sub("LEG");
    void *id = mkdesc(d, 4, LAYOUT_NHWC, DT_HALF, "act_in");
    void *od = mkdesc(d, 4, LAYOUT_NHWC, DT_HALF, "act_out");
    buf_t bi, bo;
    buf_alloc(g_dev, &bi, hb.size(), "act_in");
    buf_alloc(g_dev, &bo, N * 2 + 128, "act_out");
    buf_zero(bo, 0xCD, N * 2 + 128);
    buf_write(bi, hb.data(), hb.size());
    int rc = A->activation(g_xh, sub, 0x100000, id, (void *)bi.va, od, (void *)bo.va, 4, 0);
    printf("[LEG] activation rc=%d va in=0x%llx out=0x%llx\n", rc,
           (unsigned long long)bi.va, (unsigned long long)bo.va);
    if (rc == 0) {
        double ins = 0, run = 0;
        int lr = run_sub(sub, "LEG", &ins, &run);
        printf("[LEG] run_sub lr=%d ins=%.3f run=%.3f\n", lr, ins, run);
        if (lr == 0) {
            std::vector<uint8_t> got(N * 2 + 128);
            buf_read(bo, got.data(), got.size());
            size_t match = 0, eqin = 0;
            const uint16_t *gp = (const uint16_t *)got.data();
            for (int i = 0; i < N; i++) {
                uint16_t exp = (hin[i] & 0x8000) ? 0x0000 : hin[i];
                if (gp[i] == exp) match++;
                if (gp[i] == hin[i]) eqin++;
                if (i < 4) printf("  i=%d in=%04x got=%04x exp=%04x\n", i, hin[i], gp[i], exp);
            }
            printf("[LEG] match=%zu/%d eq_in=%zu/%d\n", match, N, eqin, N);
        }
    }
    A->destroy_desc(id); A->destroy_desc(od);
    A->sub_destroy(sub);
    buf_free(bi); buf_free(bo);
}
static void fg2_act1_512() { act_big_case("ACT_1x1x1x512", 1, 1, 512, 4, 3); }
static void fg2_act4x4() { act_big_case("ACT_1x4x4x16", 4, 4, 16, 4, 3); }
static void fg2_act16k() { act_big_case("ACT_32x32x16", 32, 32, 16, 4, 3); }
static void fg2_act64k() { act_big_case("ACT_64x64x16", 64, 64, 16, 4, 3); }
static void fg2_act128() { act_big_case("ACT_128x128x16", 128, 128, 16, 4, 3); }
static void fg2_act136() { act_big_case("ACT_136x240x32", 136, 240, 32, 4, 2); }
static void fg2_act272_240() { act_big_case("ACT_272x240x32", 272, 240, 32, 4, 2); }
static void fg2_act272_480() { act_big_case("ACT_272x480x32", 272, 480, 32, 4, 2); }

static void gather_chunked_case(const char *label, int rows, int cols, int dtype,
                                const std::vector<int32_t> &idx, uint64_t data_off,
                                int chunk, int iters) {
    if (iters < 1) iters = 1;
    int esz = (dtype == DT_HALF) ? 2 : 1;
    size_t rowbytes = (size_t)cols * esz;
    size_t data_bytes = (size_t)rows * rowbytes;
    size_t K = idx.size();
    size_t out_bytes = K * rowbytes;
    int nnodes = (int)((K + (size_t)chunk - 1) / (size_t)chunk);
    printf("\n===== %s: CHUNKED gather dtype=%d rows=%d cols=%d rowbytes=%zu K=%zu nodes=%d chunk=%d off=%llu data=%.2fMB out=%.2fMB =====\n",
           label, dtype, rows, cols, rowbytes, K, nnodes, chunk,
           (unsigned long long)data_off, data_bytes / 1048576.0, out_bytes / 1048576.0);
    std::vector<uint8_t> data(data_bytes);
    fill_gather_data(data, rows, cols, dtype);
    char md_d[33], md_o[33];
    md5_hex(data.data(), data.size(), md_d);
    buf_t bin, bi, bo;
    memset(&bin, 0, sizeof bin); memset(&bi, 0, sizeof bi); memset(&bo, 0, sizeof bo);
    if (alloc_canary(bin, (size_t)data_off + data_bytes, 0xCD, "gc_data") != 0) return;
    if (A->mem_cache_start) A->mem_cache_start(bin.mem);
    memcpy((uint8_t *)bin.cpu + data_off, data.data(), data_bytes);
    if (A->mem_cache_end) A->mem_cache_end(bin.mem);
    uint64_t data_va = bin.va + data_off;
    if (alloc_canary(bi, K * 4, 0xCD, "gc_idx") != 0) { buf_free(bin); return; }
    buf_write(bi, idx.data(), K * 4);
    if (alloc_canary(bo, out_bytes, 0xCD, "gc_out") != 0) {
        buf_free(bin); buf_free(bi); return;
    }
    int dd_in[2] = {rows, cols};
    void *in_d = mkdesc(dd_in, 2, LAYOUT_LINEAR, dtype, "gc_in");
    void *sub = new_sub(label);
    std::vector<void *> inds, outs;
    int ok = (in_d && sub) ? 1 : 0;
    for (int n = 0; n < nnodes && ok; n++) {
        size_t off = (size_t)n * (size_t)chunk;
        int Kc = (int)((K - off) < (size_t)chunk ? (K - off) : (size_t)chunk);
        int di[1] = {Kc};
        int do_[2] = {Kc, cols};
        void *id = mkdesc(di, 1, LAYOUT_LINEAR, DT_INT32, "gc_ind");
        void *od = mkdesc(do_, 2, LAYOUT_LINEAR, dtype, "gc_outd");
        inds.push_back(id);
        outs.push_back(od);
        if (!id || !od) { ok = 0; break; }
        int rc = A->gather(g_xh, sub, 0, in_d, (void *)data_va, id, (void *)(bi.va + off * 4), od,
                           (void *)(bo.va + off * rowbytes));
        if (rc != 0) {
            printf("[%s] node%d (off=%zu Kc=%d) gather rc=%d\n", label, n, off, Kc, rc);
            ok = 0;
            break;
        }
    }
    printf("[%s] gather_nodes=%d create_ok=%d\n", label, nnodes, ok);
    if (ok) {
        void *exec = nullptr;
        midaSubgraphExecParams ep;
        memset(&ep, 0, sizeof ep);
        double t0 = now_ms();
        int ir = A->sub_instantiate(&exec, sub, &ep);
        double ins = now_ms() - t0;
        printf("[%s] instantiate rc=%d %.3fms\n", label, ir, ins);
        if (ir == 0 && exec) {
            const int cfgs[2][2] = {{2, 2}, {1, 0}};
            for (int ci = 0; ci < 2; ci++) {
                int cu = cfgs[ci][0], perf = cfgs[ci][1];
                double wms = 0;
                int wr = launch_cfg(exec, label, cu, perf, &wms);
                double sum = 0, best = 1e18;
                int allrc = 0, done = 0;
                for (int k = 0; k < iters; k++) {
                    double ms = 0;
                    int lr = launch_cfg(exec, label, cu, perf, &ms);
                    if (lr != 0) { allrc = lr; break; }
                    sum += ms;
                    if (ms < best) best = ms;
                    done++;
                }
                printf("[%s] cfg CU=%d PERF=%d warm_rc=%d warm=%.3fms launch_rc=%d avg=%.3fms min=%.3fms (iters=%d)\n",
                       label, cu, perf, wr, wms, allrc, done ? sum / done : 0.0,
                       done ? best : 0.0, done);
            }
            std::vector<uint8_t> got(out_bytes + 512);
            buf_read(bo, got.data(), got.size());
            bool can = canary_ok(got, out_bytes);
            size_t mrows = 0, first_bad = (size_t)-1;
            for (size_t i = 0; i < K; i++) {
                int ri = idx[i];
                bool good = ri >= 0 && ri < rows &&
                            memcmp(got.data() + i * rowbytes,
                                   data.data() + (size_t)ri * rowbytes, rowbytes) == 0;
                if (good) mrows++;
                else if (first_bad == (size_t)-1) first_bad = i;
            }
            md5_hex(got.data(), out_bytes, md_o);
            printf("[%s] match_rows=%zu/%zu canary_ok=%d md5_out=%s md5_data=%s\n", label, mrows, K, can,
                   md_o, md_d);
            if (first_bad != (size_t)-1) {
                printf("[%s] first_bad row=%zu idx=%d got=", label, first_bad, idx[first_bad]);
                for (size_t b = 0; b < rowbytes && b < 16; b++)
                    printf("%02x", got[first_bad * rowbytes + b]);
                printf(" exp=");
                for (size_t b = 0; b < rowbytes && b < 16; b++)
                    printf("%02x", data[(size_t)idx[first_bad] * rowbytes + b]);
                printf("\n");
            }
            A->sub_exec_destroy(exec);
        }
    }
    for (void *d : inds) if (d) A->destroy_desc(d);
    for (void *d : outs) if (d) A->destroy_desc(d);
    if (sub) A->sub_destroy(sub);
    if (in_d) A->destroy_desc(in_d);
    buf_free(bin); buf_free(bi); buf_free(bo);
}

static void fg2_ac1() {
    gather_chunked_case("A1_chunked_lvl0", 2 * 522240, 16, DT_INT8, idx_interleave(522240),
                        0, 65536, 3);
}
static void fg2_ac2() {
    gather_chunked_case("A2_chunked_lvl1", 2 * 130560, 16, DT_INT8, idx_interleave(130560),
                        0, 65536, 5);
}
static void fg2_ac3() {
    gather_chunked_case("A3_chunked_64B", 2 * 130560, 64, DT_INT8, idx_interleave(130560),
                        0, 65536, 3);
}
static void fg2_ac4() {
    gather_chunked_case("A4_chunked_off2088960", 2 * 522240, 16, DT_INT8, idx_interleave(522240),
                        2088960, 65536, 3);
}
static void fg2_bchunk() {
    std::vector<int32_t> idx(129600);
    for (int i = 0; i < 129600; i++) idx[i] = i;
    gather_chunked_case("B_chunked_half_130560x16", 130560, 16, DT_HALF, idx, 0, 65536, 5);
}

static void pad_half_case(const char *label, int H, int W, int C, int low, int high, int w6,
                          const void *cval) {
    int idims[4] = {1, H, W, C}, odims[4] = {1, H + low + high, W, C};
    size_t nin = (size_t)H * W * C, nout = (size_t)(H + low + high) * W * C;
    size_t in_bytes = nin * 2, out_bytes = nout * 2;
    size_t rowbytes = (size_t)W * C * 2;
    printf("\n===== %s: pad HALF {1,%d,%d,%d}->{1,%d,%d,%d} low=%d high=%d useConst=%d =====\n",
           label, H, W, C, H + low + high, W, C, low, high, w6);
    std::vector<uint8_t> inb(in_bytes);
    uint16_t *hp = (uint16_t *)inb.data();
    for (size_t e = 0; e < nin; e++) hp[e] = f2h((float)((int)(e % 2001) - 1000) * 0.25f);
    char md_i[33], md_o[33];
    md5_hex(inb.data(), inb.size(), md_i);
    buf_t bi, bo;
    memset(&bi, 0, sizeof bi); memset(&bo, 0, sizeof bo);
    if (alloc_canary(bi, in_bytes, 0xCD, "pad_in") != 0) return;
    buf_write(bi, inb.data(), in_bytes);
    if (alloc_canary(bo, out_bytes, 0xCD, "pad_out") != 0) { buf_free(bi); return; }
    void *sub = new_sub(label);
    if (!sub) { buf_free(bi); buf_free(bo); return; }
    void *pd = nullptr;
    int r0 = A->create_pad_desc(&pd);
    static int64_t pads64[16], axes64[8];
    memset(pads64, 0, sizeof pads64);
    memset(axes64, 0, sizeof axes64);
    pads64[0] = low;
    pads64[1] = high;
    axes64[0] = 1;
    int r1 = (r0 == 0 && pd) ? A->set_pad_desc(pd, pads64, 2, axes64, 1, cval, w6, 3) : -1;
    void *id = mkdesc(idims, 4, LAYOUT_NHWC, DT_HALF, "pad_i");
    void *od = mkdesc(odims, 4, LAYOUT_NHWC, DT_HALF, "pad_o");
    int rc = (r0 == 0 && r1 == 0) ? A->pad_create(g_xh, sub, pd, id, (void *)bi.va, od,
                                                  (void *)bo.va)
                                  : -1;
    printf("[%s] create_pad_desc=%d set_pad_desc(npads=2,naxes=1,w6=%d,mode=3)=%d pad_create rc=%d\n",
           label, r0, w6, r1, rc);
    if (rc == 0) {
        double ins = 0, run = 0;
        int lr = run_sub(sub, label, &ins, &run);
        printf("[%s] launch_rc=%d ins=%.3fms run=%.3fms\n", label, lr, ins, run);
        if (lr == 0) {
            std::vector<uint8_t> got(out_bytes + 512);
            buf_read(bo, got.data(), got.size());
            bool can = canary_ok(got, out_bytes);
            bool valid_eq =
                memcmp(got.data() + (size_t)low * rowbytes, inb.data(), (size_t)H * rowbytes) == 0;
            size_t pad_bytes = (size_t)(low + high) * rowbytes, zero_bytes = 0;
            size_t wrap_rows = 0, pad_rows = (size_t)low + high;
            for (int h = 0; h < low + high; h++) {
                int oh = h < low ? h : low + H + (h - low);
                const uint8_t *row = got.data() + (size_t)oh * rowbytes;
                for (size_t b = 0; b < rowbytes; b++) if (row[b] == 0) zero_bytes++;
                int ih = ((oh - low) % H + H) % H;
                if (memcmp(row, inb.data() + (size_t)ih * rowbytes, rowbytes) == 0) wrap_rows++;
            }
            md5_hex(got.data(), out_bytes, md_o);
            printf("[%s] valid_eq=%d canary_ok=%d pad_zero_bytes=%zu/%zu wrap_rows=%zu/%zu rows=%d\n",
                   label, valid_eq, can, zero_bytes, pad_bytes, wrap_rows, pad_rows, low + high);
            int oh = low + H;
            printf("[%s] sampled pad row h=%d halfs: ", label, oh);
            for (int c = 0; c < 4; c++) {
                uint16_t u;
                memcpy(&u, got.data() + (size_t)oh * rowbytes + c * 2, 2);
                printf("%g(0x%04x) ", h2f(u), u);
            }
            printf("\n[%s] md5_in=%s md5_out=%s\n", label, md_i, md_o);
        }
    }
    if (pd && A->destroy_pad_desc) A->destroy_pad_desc(pd);
    if (id) A->destroy_desc(id);
    if (od) A->destroy_desc(od);
    A->sub_destroy(sub);
    buf_free(bi); buf_free(bo);
}
static void fg2_C() {
    static const uint8_t zeros8[8] = {0};
    uint16_t half15 = f2h(1.5f);
    printf("\n===== C) Pad HALF rank4 NHWC bottom padding =====\n");
    pad_half_case("C2a_4to8_zero", 4, 5, 16, 0, 4, 1, zeros8);
    pad_half_case("C2b_4to8_const1.5", 4, 5, 16, 0, 4, 1, &half15);
    pad_half_case("C2c_4to8_useConst0", 4, 5, 16, 0, 4, 0, nullptr);
    pad_half_case("C1_270to272_zero", 270, 480, 16, 0, 2, 1, zeros8);
}

static void fg2_D1() {
    const int D1 = 272, D2 = 480, D3 = 16;
    size_t n = (size_t)D1 * D2 * D3;
    int dims[4] = {1, D1, D2, D3}, sdims[1] = {1};
    printf("\n===== D1 quantize standalone HALF->INT8 {1,272,480,16} scale=HALF(1.0) zp=INT8(0) =====\n");
    std::vector<uint8_t> inb(n * 2), exp(n);
    uint16_t *hp = (uint16_t *)inb.data();
    for (int h = 0; h < D1; h++)
        for (int w = 0; w < D2; w++)
            for (int c = 0; c < D3; c++) {
                size_t e = ((size_t)h * D2 + w) * D3 + c;
                float f = (h >= 270) ? 0.0f
                                     : ((float)((int)((e * 7u + (e >> 11) * 13u) % 2001u) - 1000)) * 0.25f;
                uint16_t hb = f2h(f);
                hp[e] = hb;
                float x = h2f(hb);
                long q = x >= 0 ? (long)floorf(x + 0.5f) : (long)ceilf(x - 0.5f);
                if (q > 127) q = 127;
                if (q < -128) q = -128;
                exp[e] = (uint8_t)(int8_t)q;
            }
    char md_i[33], md_o[33], md_e[33];
    md5_hex(inb.data(), inb.size(), md_i);
    md5_hex(exp.data(), exp.size(), md_e);
    buf_t bi, bo, bs, bz;
    memset(&bi, 0, sizeof bi); memset(&bo, 0, sizeof bo);
    memset(&bs, 0, sizeof bs); memset(&bz, 0, sizeof bz);
    if (alloc_canary(bi, inb.size(), 0xCD, "d1_in") != 0) return;
    buf_write(bi, inb.data(), inb.size());
    if (alloc_canary(bo, n, 0xCD, "d1_out") != 0) { buf_free(bi); return; }
    if (alloc_canary(bs, 8, 0xCD, "d1_sc") != 0) { buf_free(bi); buf_free(bo); return; }
    if (alloc_canary(bz, 8, 0xCD, "d1_zp") != 0) {
        buf_free(bi); buf_free(bo); buf_free(bs); return;
    }
    uint16_t su = f2h(1.0f);
    uint8_t zb = 0;
    buf_write(bs, &su, 2);
    buf_write(bz, &zb, 1);
    void *sub = new_sub("D1");
    void *ind = mkdesc(dims, 4, LAYOUT_NHWC, DT_HALF, "d1_in");
    void *od = mkdesc(dims, 4, LAYOUT_NHWC, DT_INT8, "d1_out");
    void *sd = mkdesc(sdims, 1, LAYOUT_NHWC, DT_HALF, "d1_sc");
    void *zd = mkdesc(sdims, 1, LAYOUT_NHWC, DT_INT8, "d1_zp");
    int rc = A->quantize(g_xh, sub, 3, 1, 0, ind, (void *)bi.va, sd, (void *)bs.va, zd,
                         (void *)bz.va, od, (void *)bo.va);
    printf("[D1] quantize_create rc=%d\n", rc);
    if (rc == 0) {
        double ins = 0, run = 0;
        int lr = run_sub(sub, "D1", &ins, &run);
        printf("[D1] launch_rc=%d ins=%.3fms run=%.3fms\n", lr, ins, run);
        if (lr == 0) {
            std::vector<uint8_t> got(n + 512);
            buf_read(bo, got.data(), got.size());
            size_t match = 0, first_bad = (size_t)-1;
            for (size_t e = 0; e < n; e++) {
                if (got[e] == exp[e]) match++;
                else if (first_bad == (size_t)-1) first_bad = e;
            }
            bool can = canary_ok(got, n);
            md5_hex(got.data(), n, md_o);
            size_t valid_eq = 0, pad_zero = 0;
            size_t valid = (size_t)270 * D2 * D3, pad = (size_t)2 * D2 * D3;
            for (size_t e = 0; e < valid; e++) if (got[e] == (uint8_t)inb[e * 2]) valid_eq++;
            for (size_t e = valid; e < n; e++) if (got[e] == 0) pad_zero++;
            printf("[D1] match=%zu/%zu canary_ok=%d md5_out=%s md5_exp=%s md5_in=%s\n", match, n,
                   can, md_o, md_e, md_i);
            printf("[D1] pad_rows zero=%zu/%zu first_bad=%zu", pad_zero, pad, first_bad);
            if (first_bad != (size_t)-1)
                printf(" got=%u exp=%u", (unsigned)got[first_bad], (unsigned)exp[first_bad]);
            printf("\n");
        }
    }
    A->destroy_desc(ind); A->destroy_desc(sd); A->destroy_desc(zd); A->destroy_desc(od);
    A->sub_destroy(sub);
    buf_free(bi); buf_free(bo); buf_free(bs); buf_free(bz);
}

static void fg2_D2() {
    const int H = 272, W = 480, C = 16;
    size_t n = (size_t)H * W * C;
    printf("\n===== D2 chain conv(int8->HALF identity 1x1) + Quantize(HALF->INT8 scale=1 zp=0) vs original int8 =====\n");
    std::vector<int8_t> in(n);
    for (int h = 0; h < H; h++)
        for (int w = 0; w < W; w++)
            for (int c = 0; c < C; c++) {
                size_t e = ((size_t)h * W + w) * C + c;
                in[e] = (h >= 270)
                            ? (int8_t)0
                            : (int8_t)((int)((e * 131u + (e >> 12) * 17u + 13u) % 256u) - 128);
            }
    char md_i[33], md_o[33];
    md5_hex(in.data(), n, md_i);
    conv_inst c;
    std::vector<int8_t> wgt = make_identity_w(C);
    std::vector<int32_t> bias(C, 0);
    if (conv_prepare(c, H, W, C, C, 1, 1, 1, 0, 0, wgt, bias, DT_HALF, true, "D2_conv") != 0)
        return;
    if (c.Hp != H || c.Wp != W || c.OH != H || c.OW != W)
        printf("[D2] NOTE conv padded Hp=%d Wp=%d OHp=%d OWp=%d OH=%d OW=%d\n", c.Hp, c.Wp,
               c.OHp, c.OWp, c.OH, c.OW);
    void *sub = new_sub("D2");
    if (!sub) { conv_release(c); return; }
    int dims[4] = {1, H, W, C}, sdims[1] = {1};
    void *qin = mkdesc(dims, 4, LAYOUT_NHWC, DT_HALF, "d2_qin");
    void *qout = mkdesc(dims, 4, LAYOUT_NHWC, DT_INT8, "d2_qout");
    void *sd = mkdesc(sdims, 1, LAYOUT_NHWC, DT_HALF, "d2_sc");
    void *zd = mkdesc(sdims, 1, LAYOUT_NHWC, DT_INT8, "d2_zp");
    buf_t bin, bh, bd, bs, bz;
    memset(&bin, 0, sizeof bin); memset(&bh, 0, sizeof bh); memset(&bd, 0, sizeof bd);
    memset(&bs, 0, sizeof bs); memset(&bz, 0, sizeof bz);
    alloc_canary(bin, n, 0xCD, "d2_in");
    buf_write(bin, in.data(), n);
    alloc_canary(bh, c.out_bytes, 0xCD, "d2_h");
    alloc_canary(bd, n, 0xCD, "d2_d");
    alloc_canary(bs, 8, 0xCD, "d2_sc");
    alloc_canary(bz, 8, 0xCD, "d2_zp");
    uint16_t su = f2h(1.0f);
    uint8_t zb = 0;
    buf_write(bs, &su, 2);
    buf_write(bz, &zb, 1);
    int r1 = conv_add_node(c, sub, (void *)bin.va, (void *)bh.va, "D2_conv(int8->HALF)");
    int r2 = A->quantize(g_xh, sub, 3, 1, 0, qin, (void *)bh.va, sd, (void *)bs.va, zd,
                         (void *)bz.va, qout, (void *)bd.va);
    printf("[D2] quantize rc=%d\n", r2);
    double ins = 0, run = 0;
    int lr = (r1 == 0 && r2 == 0) ? run_sub(sub, "D2", &ins, &run) : -99;
    printf("[D2] launch_rc=%d ins=%.3fms run=%.3fms\n", lr, ins, run);
    if (lr == 0) {
        std::vector<uint8_t> goth(c.out_bytes + 512), gotd(n + 512);
        buf_read(bh, goth.data(), goth.size());
        buf_read(bd, gotd.data(), gotd.size());
        size_t half_match = 0, match = 0, first_bad = (size_t)-1;
        const uint16_t *hp = (const uint16_t *)goth.data();
        for (size_t e = 0; e < n; e++)
            if (hp[e] == f2h((float)(int)in[e])) half_match++;
        for (size_t e = 0; e < n; e++) {
            if (gotd[e] == (uint8_t)in[e]) match++;
            else if (first_bad == (size_t)-1) first_bad = e;
        }
        size_t valid_eq = 0, pad_zero = 0;
        size_t valid = (size_t)270 * W * C, pad = (size_t)2 * W * C;
        for (size_t e = 0; e < valid; e++) if (gotd[e] == (uint8_t)in[e]) valid_eq++;
        for (size_t e = valid; e < n; e++) if (gotd[e] == 0) pad_zero++;
        bool canh = canary_ok(goth, c.out_bytes), cand = canary_ok(gotd, n);
        md5_hex(gotd.data(), n, md_o);
        printf("[D2] half_match=%zu/%zu canary_h=%d\n", half_match, n, canh);
        printf("[D2] out_match=%zu/%zu canary_d=%d md5_out=%s md5_in=%s\n", match, n, cand, md_o,
               md_i);
        printf("[D2] valid_rows_match=%zu/%zu pad_rows_zero=%zu/%zu first_bad=%zu\n", valid_eq,
               valid, pad_zero, pad, first_bad);
    }
    A->destroy_desc(qin); A->destroy_desc(qout); A->destroy_desc(sd); A->destroy_desc(zd);
    A->sub_destroy(sub);
    buf_free(bin); buf_free(bh); buf_free(bd); buf_free(bs); buf_free(bz);
    conv_release(c);
}

static void fg2_all() {
    fg2_B();
    fg2_C();
    fg2_D1();
    fg2_D2();
    fg2_A_lvl1();
    fg2_A_off();
    fg2_A_64();
    fg2_A_lvl0();
}

// ===========================================================================
// main
// ===========================================================================
// ---- GK) gatherx: configurable gather ABI probe (shim dumps kernel xparams) ----
struct gx_case {
    const char *label;
    int rank;
    int dims[4];
    int K;
    int axis;
    int layout;
    int dt;
};

static void gatherx_one(const gx_case &g) {
    void *sub = new_sub(g.label);
    if (!sub) return;
    int out_dims[4] = {0, 0, 0, 0};
    for (int i = 0; i < g.rank; i++) out_dims[i] = (i == g.axis) ? g.K : g.dims[i];
    int es = (g.dt == DT_HALF) ? 2 : (g.dt == DT_INT32 ? 4 : 1);
    size_t n = 1;
    for (int i = 0; i < g.rank; i++) n *= (size_t)g.dims[i];
    std::vector<uint8_t> data(n * es);
    for (size_t i = 0; i < data.size(); i++) data[i] = (uint8_t)((i * 13 + 7) & 0xff);
    std::vector<int32_t> idx(g.K);
    for (int k = 0; k < g.K; k++) idx[k] = (int)((k * 3 + 1) % g.dims[g.axis]);
    // reference: for each output linear index, map coords, replace axis coord by idx
    std::vector<uint8_t> ref;
    size_t on = 1;
    for (int i = 0; i < g.rank; i++) on *= (size_t)out_dims[i];
    ref.resize(on * es);
    for (size_t oi = 0; oi < on; oi++) {
        size_t t = oi;
        int co[4];
        for (int i = g.rank - 1; i >= 0; i--) { co[i] = (int)(t % (size_t)out_dims[i]); t /= (size_t)out_dims[i]; }
        co[g.axis] = idx[co[g.axis]];
        size_t ii = 0;
        for (int i = 0; i < g.rank; i++) ii = ii * (size_t)g.dims[i] + (size_t)co[i];
        memcpy(&ref[oi * es], &data[ii * es], es);
    }
    int idd[1] = {g.K};
    void *did = mkdesc(g.dims, g.rank, g.layout, g.dt, "gx_data");
    void *iid = mkdesc(idd, 1, LAYOUT_LINEAR, DT_INT32, "gx_ind");
    void *oid = mkdesc(out_dims, g.rank, g.layout, g.dt, "gx_out");
    if (!did || !iid || !oid) { A->sub_destroy(sub); return; }
    buf_t bd, bi, bo;
    alloc_canary(bd, data.size(), 0xCD, "gx_data"); buf_write(bd, data.data(), data.size());
    alloc_canary(bi, idx.size() * 4, 0xCD, "gx_ind"); buf_write(bi, idx.data(), idx.size() * 4);
    alloc_canary(bo, ref.size(), 0xCD, "gx_out");
    int rc = A->gather(g_xh, sub, g.axis, did, (void *)bd.va, iid, (void *)bi.va, oid, (void *)bo.va);
    printf("[%s] gather rc=%d rank=%d dims=[%d,%d,%d] axis=%d K=%d layout=%d dt=%d out_bytes=%zu\n",
           g.label, rc, g.rank, g.dims[0], g.dims[1], g.dims[2], g.axis, g.K, g.layout, g.dt, ref.size());
    if (rc == 0) {
        int lr = run_sub(sub, g.label);
        if (lr == 0) {
            std::vector<uint8_t> got(bo.bytes + 512);
            buf_read(bo, got.data(), got.size());
            size_t m = 0;
            for (size_t i = 0; i < ref.size(); i++) if (got[i] == ref[i]) m++;
            printf("[%s] gather match=%zu/%zu canary_ok=%d first_got=%02x ref=%02x\n",
                   g.label, m, ref.size(), canary_ok(got, ref.size()), got.empty() ? 0 : got[0], ref.empty() ? 0 : ref[0]);
        }
    }
    A->destroy_desc(did); A->destroy_desc(iid); A->destroy_desc(oid);
    A->sub_destroy(sub);
    buf_free(bd); buf_free(bi); buf_free(bo);
}

static void gatherx_all() {
    gx_case cases[] = {
        {"gx_r2_a0_i8_D8C32K5", 2, {8, 32, 0, 0}, 5, 0, LAYOUT_LINEAR, DT_INT8},
        {"gx_r2_a1_i8_D8C32K5", 2, {8, 32, 0, 0}, 5, 1, LAYOUT_LINEAR, DT_INT8},
        {"gx_r3_a1_i8_2x8x32K5", 3, {2, 8, 32, 0}, 5, 1, LAYOUT_LINEAR, DT_INT8},
        {"gx_r2_a0_f16_D8C32K5", 2, {8, 32, 0, 0}, 5, 0, LAYOUT_LINEAR, DT_HALF},
        {"gx_r2_a0_u8_D8C32K5", 2, {8, 32, 0, 0}, 5, 0, LAYOUT_LINEAR, DT_UINT8},
    };
    for (auto &g : cases) gatherx_one(g);
}

static void repeat_diag();
int main(int argc, char **argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    setvbuf(stderr, nullptr, _IONBF, 0);
    const char *which = argc > 1 ? argv[1] : "all";
    printf("xnnl_fg_semantics_probe: test=%s t0=%.1fms\n", which, now_ms());
    load_libs();
    midaDeviceConfig dcfg; memset(&dcfg, 0, sizeof dcfg);
    int rc = A->device_get(&g_dev, 0, &dcfg);
    printf("midaDeviceGet -> %d dev=%p\n", rc, g_dev);
    if (rc != 0 || !g_dev) return 3;
    rc = A->xcreate(&g_xh, g_dev);
    printf("xnnlCreate -> %d handle=%p\n", rc, g_xh);
    if (rc != 0 || !g_xh) return 3;
    midaStreamConfig scfg; memset(&scfg, 0, sizeof scfg); scfg.type = 1;
    rc = A->stream_create(&g_stream, g_dev, &scfg);
    printf("midaStreamCreate -> %d stream=%p\n", rc, g_stream);
    if (rc != 0 || !g_stream) return 3;

    bool all = !strcmp(which, "all");
    if (!strcmp(which, "gatherx")) gatherx_all();
    if (all || !strcmp(which, "cast")) test_A();
    if (all || !strcmp(which, "quant")) test_quant();
    if (all || !strcmp(which, "scatter") || !strcmp(which, "b")) test_scatter();
    if (all || !strcmp(which, "gather") || !strcmp(which, "b")) test_gather();
    if (all || !strcmp(which, "chain") || !strcmp(which, "c")) test_C();
    if (all || !strcmp(which, "time")) test_C4();
    if (!strcmp(which, "fg2") || !strcmp(which, "fg2all")) fg2_all();
    if (!strcmp(which, "gb1")) fg2_A_lvl1();
    if (!strcmp(which, "gb0")) fg2_A_lvl0();
    if (!strcmp(which, "gb64")) fg2_A_64();
    if (!strcmp(which, "gboff")) fg2_A_off();
    if (!strcmp(which, "ghalf")) fg2_B();
    if (!strcmp(which, "gbscan")) fg2_scan();
    if (!strcmp(which, "gbscan2")) fg2_scan2();
    if (!strcmp(which, "gbscan3")) fg2_scan3();
    if (!strcmp(which, "gchunk")) fg2_chunk();
    if (!strcmp(which, "gdiag")) fg2_diag();
    if (!strcmp(which, "ac1")) fg2_ac1();
    if (!strcmp(which, "ac2")) fg2_ac2();
    if (!strcmp(which, "ac3")) fg2_ac3();
    if (!strcmp(which, "ac4")) fg2_ac4();
    if (!strcmp(which, "bchunk")) fg2_bchunk();
    if (!strcmp(which, "qa")) fg2_qa();
    if (!strcmp(which, "qb1")) fg2_qb1();
    if (!strcmp(which, "qb2")) fg2_qb2();
    if (!strcmp(which, "qb3")) fg2_qb3();
    if (!strcmp(which, "qb4")) fg2_qb4();
    if (!strcmp(which, "act64")) fg2_act64();
    if (!strcmp(which, "legacy")) legacy_act();
    if (!strcmp(which, "act2_4x4")) fg2_act2_4x4();
    if (!strcmp(which, "act2_512")) fg2_act2_512();
    if (!strcmp(which, "act2_loop")) fg2_act2_loop();
    if (!strcmp(which, "act2_buf1st")) fg2_act2_buf1st();
    if (!strcmp(which, "act2_both")) fg2_act2_both();
    if (!strcmp(which, "actseq1")) fg2_seq1();
    if (!strcmp(which, "actseq2")) fg2_seq2();
    if (!strcmp(which, "actseq3")) fg2_seq3();
    if (!strcmp(which, "actseq4")) fg2_seq4();
    if (!strcmp(which, "actseq5")) fg2_seq5();
    if (!strcmp(which, "actseqbig")) fg2_seqbig();
    if (!strcmp(which, "repeat")) repeat_diag();
    if (!strcmp(which, "act512")) fg2_act1_512();
    if (!strcmp(which, "act4x4")) fg2_act4x4();
    if (!strcmp(which, "act16k")) fg2_act16k();
    if (!strcmp(which, "act64k")) fg2_act64k();
    if (!strcmp(which, "act128")) fg2_act128();
    if (!strcmp(which, "act136")) fg2_act136();
    if (!strcmp(which, "act272_240")) fg2_act272_240();
    if (!strcmp(which, "act272_480")) fg2_act272_480();
    if (!strcmp(which, "padhalf")) fg2_C();
    if (!strcmp(which, "qbig")) fg2_D1();
    if (!strcmp(which, "chainq")) fg2_D2();
    printf("xnnl_fg_semantics_probe: done t=%.1fms\n", now_ms());
    return 0;
}
// Check whether repeated launches of the same instantiated exec (and re-instantiation)
// preserve activation / quantize / conv results.
static void repeat_diag() {
    const int H = 4, W = 4, C = 16;
    const size_t n = (size_t)H * W * C;
    // ---- Activation ----
    {
        int d[4] = {1, H, W, C};
        std::vector<uint8_t> inb(n * 2), expb(n * 2);
        uint16_t *ip = (uint16_t *)inb.data(), *epx = (uint16_t *)expb.data();
        for (size_t e = 0; e < n; e++) {
            uint16_t hb = f2h((float)((int)(e % 17) - 8) * 0.5f);
            ip[e] = hb;
            epx[e] = (h2f(hb) > 0) ? hb : 0;
        }
        void *sub = new_sub("REP_ACT");
        void *ind = mkdesc(d, 4, LAYOUT_NHWC, DT_HALF, "ra_in");
        void *od = mkdesc(d, 4, LAYOUT_NHWC, DT_HALF, "ra_out");
        buf_t bi, bo;
        memset(&bi, 0, sizeof bi); memset(&bo, 0, sizeof bo);
        buf_alloc(g_dev, &bi, inb.size() + 512, "ra_in");
        buf_alloc(g_dev, &bo, inb.size() + 512, "ra_out");
        buf_zero(bi, 0xCD, inb.size() + 512);
        buf_zero(bo, 0xCD, inb.size() + 512);
        buf_write(bi, inb.data(), inb.size());
        int rc = A->activation(g_xh, sub, 0x100000, ind, (void *)bi.va, od, (void *)bo.va, 4, 0);
        printf("[REP_ACT] create rc=%d\n", rc);
        midaSubgraphExecParams ep;
        memset(&ep, 0, sizeof ep);
        void *e1 = nullptr, *e2 = nullptr;
        int ir1 = A->sub_instantiate(&e1, sub, &ep);
        int ir2 = A->sub_instantiate(&e2, sub, &ep);
        printf("[REP_ACT] instantiate e1=%d e2=%d\n", ir1, ir2);
        std::vector<uint8_t> got(inb.size() + 512);
        const uint16_t *gp = (const uint16_t *)got.data();
        auto chk = [&](const char *tag) {
            buf_read(bo, got.data(), got.size());
            size_t m = 0, e2c = 0;
            for (size_t i = 0; i < n; i++) {
                if (gp[i] == epx[i]) m++;
                if (gp[i] == ip[i]) e2c++;
            }
            printf("[REP_ACT] %s relu_match=%zu/%zu eq_in=%zu/%zu\n", tag, m, n, e2c, n);
        };
        if (e1) {
            launch_cfg(e1, "REP_ACT", 1, 0, nullptr); chk("e1 launch#0");
            launch_cfg(e1, "REP_ACT", 1, 0, nullptr); chk("e1 launch#1");
            launch_cfg(e1, "REP_ACT", 1, 0, nullptr); chk("e1 launch#2");
        }
        if (e2) {
            launch_cfg(e2, "REP_ACT", 1, 0, nullptr); chk("e2 launch#0");
            launch_cfg(e2, "REP_ACT", 1, 0, nullptr); chk("e2 launch#1");
        }
        if (e1) A->sub_exec_destroy(e1);
        if (e2) A->sub_exec_destroy(e2);
        void *e3 = nullptr;
        memset(&ep, 0, sizeof ep);
        if (A->sub_instantiate(&e3, sub, &ep) == 0 && e3) {
            launch_cfg(e3, "REP_ACT", 1, 0, nullptr); chk("e3(fresh) launch#0");
            launch_cfg(e3, "REP_ACT", 1, 0, nullptr); chk("e3 launch#1");
            A->sub_exec_destroy(e3);
        }
        A->destroy_desc(ind); A->destroy_desc(od);
        A->sub_destroy(sub);
        buf_free(bi); buf_free(bo);
    }
    // ---- Quantize ----
    {
        int d[4] = {1, H, W, C}, sd[1] = {1};
        std::vector<uint8_t> inb(n * 2), expb(n);
        uint16_t *ip = (uint16_t *)inb.data();
        for (size_t e = 0; e < n; e++) {
            uint16_t hb = f2h((float)((int)((e * 37) % 255) - 128));
            ip[e] = hb;
            int r = (int)h2f(hb); if (r < -128) r = -128; if (r > 127) r = 127;
            expb[e] = (uint8_t)(int8_t)r;
        }
        void *sub = new_sub("REP_QUANT");
        void *ind = mkdesc(d, 4, LAYOUT_NHWC, DT_HALF, "rq_in");
        void *od = mkdesc(d, 4, LAYOUT_NHWC, DT_INT8, "rq_out");
        void *sdesc = mkdesc(sd, 1, LAYOUT_NHWC, DT_HALF, "rq_sc");
        void *zdesc = mkdesc(sd, 1, LAYOUT_NHWC, DT_INT8, "rq_zp");
        buf_t bi, bo, bs, bz;
        memset(&bi, 0, sizeof bi); memset(&bo, 0, sizeof bo);
        memset(&bs, 0, sizeof bs); memset(&bz, 0, sizeof bz);
        buf_alloc(g_dev, &bi, inb.size(), "rq_in");
        buf_alloc(g_dev, &bo, n + 512, "rq_out");
        buf_alloc(g_dev, &bs, 8, "rq_sc");
        buf_alloc(g_dev, &bz, 8, "rq_zp");
        buf_write(bi, inb.data(), inb.size());
        uint16_t su = f2h(1.0f); uint8_t zb = 0;
        buf_write(bs, &su, 2); buf_write(bz, &zb, 1);
        int rc = A->quantize(g_xh, sub, 3, 1, 0, ind, (void *)bi.va, sdesc, (void *)bs.va, zdesc,
                             (void *)bz.va, od, (void *)bo.va);
        printf("[REP_QUANT] create rc=%d\n", rc);
        midaSubgraphExecParams ep;
        memset(&ep, 0, sizeof ep);
        void *ex = nullptr;
        if (rc == 0 && A->sub_instantiate(&ex, sub, &ep) == 0 && ex) {
            std::vector<uint8_t> got(n);
            for (int k = 0; k < 3; k++) {
                launch_cfg(ex, "REP_QUANT", 1, 0, nullptr);
                buf_read(bo, got.data(), n);
                size_t m = 0;
                for (size_t i = 0; i < n; i++) if (got[i] == expb[i]) m++;
                printf("[REP_QUANT] launch#%d match=%zu/%zu got0=%u exp0=%u\n", k, m, n,
                       (unsigned)got[0], (unsigned)expb[0]);
            }
            A->sub_exec_destroy(ex);
        }
        A->destroy_desc(ind); A->destroy_desc(od); A->destroy_desc(sdesc); A->destroy_desc(zdesc);
        A->sub_destroy(sub);
        buf_free(bi); buf_free(bo); buf_free(bs); buf_free(bz);
    }
    // ---- Conv ----
    {
        conv_inst c;
        std::vector<int8_t> w((size_t)C * C, 0);
        for (int oc = 0; oc < C; oc++)
            for (int ic = 0; ic < C; ic++) {
                int v = (oc == ic ? 1 : 0);
                if ((oc + ic) % 5 == 1) v += 2;
                w[(size_t)oc * C + ic] = (int8_t)v;
            }
        std::vector<int32_t> bias(C, 0);
        if (conv_prepare(c, H, W, C, C, 1, 1, 1, 0, 0, w, bias, DT_INT8, true, "REP_CONV") == 0) {
            void *sub = new_sub("REP_CONV");
            size_t npix = (size_t)H * W;
            std::vector<int8_t> inlog(n);
            for (size_t i = 0; i < n; i++) inlog[i] = (int8_t)(((int)((i * 7 + 3) % 255)) - 127);
            std::vector<uint8_t> packed = pack_i8_input(c, inlog);
            buf_t bi, bo;
            memset(&bi, 0, sizeof bi); memset(&bo, 0, sizeof bo);
            alloc_canary(bi, packed.size(), 0xCD, "rc_in");
            buf_write(bi, packed.data(), packed.size());
            alloc_canary(bo, c.out_bytes, 0xCD, "rc_out");
            int rc = conv_add_node(c, sub, (void *)bi.va, (void *)bo.va, "REP_CONV");
            midaSubgraphExecParams ep;
            memset(&ep, 0, sizeof ep);
            void *ex = nullptr;
            if (rc == 0 && A->sub_instantiate(&ex, sub, &ep) == 0 && ex) {
                std::vector<uint8_t> got(c.out_bytes), first(c.out_bytes);
                for (int k = 0; k < 3; k++) {
                    launch_cfg(ex, "REP_CONV", 1, 0, nullptr);
                    buf_read(bo, got.data(), got.size());
                    if (k == 0) { first = got; }
                    size_t diff0 = 0; bool eqin = (got.size() == packed.size());
                    for (size_t i = 0; i < got.size(); i++) if (got[i] != first[i]) diff0++;
                    if (eqin) for (size_t i = 0; i < got.size(); i++) if (got[i] != packed[i]) eqin = false;
                    // check vs host reference for k==0
                    printf("[REP_CONV] launch#%d diff_vs_first=%zu eq_in=%d\n", k, diff0, (int)eqin);
                }
                A->sub_exec_destroy(ex);
            }
            A->destroy_desc(c.di); A->destroy_desc(c.dw); A->destroy_desc(c.dout);
            A->destroy_conv_desc(c.cd); A->destroy_epl_desc(c.epl);
            A->destroy_epl_params(c.ep);
            A->sub_destroy(sub);
            buf_free(bi); buf_free(bo); buf_free(c.wbuf); buf_free(c.sdpbuf);
        }
    }
}
