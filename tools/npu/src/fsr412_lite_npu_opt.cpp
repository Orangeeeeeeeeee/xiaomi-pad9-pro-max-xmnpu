// fsr412_lite_npu.cpp - FSR 4.1.2 Lite (11-layer int8 U-Net) on Xiaomi XRing O3 NPU.
//
// 15 conv2d ops run on the NPU via libxnnl (xnnlConvCreateGraph + DataReorder +
// epilogue params); ReLU / Add / Concat / Slice / DepthToSpace run on the CPU.
// Semantics follow the AMD FSR 4.1.2 Lite wpack (scripts/pack_fsr412_lite_weights.py)
// and the NumPy reference tools/npu/lite_ref.py (RNE integer shifts).
//
// Build (NDK r27c):
//   aarch64-linux-android35-clang++ -std=c++17 -O2 -fPIE -pie \
//     -Wl,--dynamic-linker=/system/bin/linker64 -Wl,-rpath,/vendor/lib64:/system/lib64 \
//     tools/npu/src/fsr412_lite_npu.cpp -o tools/npu/out/fsr412_lite_npu
//
// Usage:
//   fsr412_lite_npu --h H --w W --input in.bin --output out.bin [--dump-dir DIR]

#include <dlfcn.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>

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
    XNNL_DATA_FLOAT = 0,
    XNNL_DATA_HALF = 1,
    XNNL_DATA_INT4 = 2,
    XNNL_DATA_UINT4 = 3,
    XNNL_DATA_INT8 = 4,
    XNNL_DATA_UINT8 = 5,
    XNNL_DATA_INT16 = 6,
    XNNL_DATA_UINT16 = 7,
    XNNL_DATA_INT32 = 8,
    XNNL_TENSOR_LINEAR = 0,
    XNNL_TENSOR_NCHW = 1,
    XNNL_TENSOR_NHWC = 2,
    XNNL_MEM_DDR = 0,
};

struct api_t {
    // libxnumd
    int (*device_get)(void **, uint32_t, midaDeviceConfig *);
    int (*device_release)(void *);
    int (*mem_alloc)(void **, void *, uint64_t, uint32_t, uint32_t, const char *);
    int (*mem_free)(void *);
    void *(*mem_ptr)(void *);
    int (*mem_fd)(void *);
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
    int (*conv_reorder_size)(void *, void *, void *, void *, void *, void *,
                             uint32_t *, uint32_t *);
    int (*conv_reorder)(void *, void *, void *, void *, void *, void *, void *, void *,
                        void *, void *, void *);
};

static api_t *A;
static void *g_hnumd, *g_hxnnl;

template <typename T>
static void need(void *lib, T &fn, const char *name) {
    fn = reinterpret_cast<T>(dlsym(lib, name));
    if (!fn) {
        fprintf(stderr, "missing symbol %s\n", name);
        exit(2);
    }
}

static void load_libs() {
    const char *pnumd = getenv("XNUMD_LIB");
    if (!pnumd) pnumd = "/vendor/lib64/libxnumd.so";
    const char *pxnnl = getenv("XNNL_LIB");
    if (!pxnnl) pxnnl = "/vendor/lib64/libxnnl.so";
    g_hnumd = dlopen(pnumd, RTLD_NOW | RTLD_GLOBAL);
    if (!g_hnumd) { fprintf(stderr, "dlopen %s: %s\n", pnumd, dlerror()); exit(2); }
    g_hxnnl = dlopen(pxnnl, RTLD_NOW | RTLD_GLOBAL);
    if (!g_hxnnl) { fprintf(stderr, "dlopen %s: %s\n", pxnnl, dlerror()); exit(2); }
}

static void bind_api() {
    A = (api_t *)calloc(1, sizeof(api_t));
    need(g_hnumd, A->device_get, "midaDeviceGet");
    need(g_hnumd, A->device_release, "midaDeviceRelease");
    need(g_hnumd, A->mem_alloc, "midaMemoryAlloc");
    need(g_hnumd, A->mem_free, "midaMemoryFree");
    need(g_hnumd, A->mem_ptr, "midaMemoryGetPtr");
    need(g_hnumd, A->mem_fd, "midaMemoryGetFd");
    need(g_hnumd, A->mem_va, "midaMemoryGetDeviceVa");
    A->mem_cache_start = reinterpret_cast<int (*)(void *)>(dlsym(g_hnumd, "midaMemoryCacheStart"));
    A->mem_cache_end = reinterpret_cast<int (*)(void *)>(dlsym(g_hnumd, "midaMemoryCacheEnd"));
    need(g_hnumd, A->sub_create, "midaSubgraphCreate");
    need(g_hnumd, A->sub_destroy, "midaSubgraphDestroy");
    need(g_hnumd, A->sub_instantiate, "midaSubgraphInstantiate");
    need(g_hnumd, A->sub_exec_destroy, "midaSubgraphExecDestroy");
    need(g_hnumd, A->stream_create, "midaStreamCreate");
    need(g_hnumd, A->stream_destroy, "midaStreamDestroy");
    need(g_hnumd, A->stream_launch, "midaStreamLaunchSubgraphAsync");
    need(g_hnumd, A->stream_sync, "midaStreamSynchronize");

    need(g_hxnnl, A->xcreate, "xnnlCreate");
    need(g_hxnnl, A->xdestroy, "xnnlDestroy");
    need(g_hxnnl, A->create_desc, "xnnlCreateTensorDescriptor");
    need(g_hxnnl, A->destroy_desc, "xnnlDestroyTensorDescriptor");
    need(g_hxnnl, A->set_desc, "xnnlSetTensorDescriptor");
    need(g_hxnnl, A->set_quant, "xnnlSetTensorDescriptorQuantParam");
    need(g_hxnnl, A->create_conv_desc, "xnnlCreateConvDescriptor");
    need(g_hxnnl, A->destroy_conv_desc, "xnnlDestroyConvDescriptor");
    need(g_hxnnl, A->set_conv_desc, "xnnlSetConvDescriptor");
    need(g_hxnnl, A->create_epl_desc, "xnnlCreateEpilogueDescriptor");
    need(g_hxnnl, A->destroy_epl_desc, "xnnlDestroyEpilogueDescriptor");
    need(g_hxnnl, A->set_epl_desc, "xnnlSetEpilogueDescriptor");
    need(g_hxnnl, A->create_epl_params, "xnnlCreateEpilogueParams");
    need(g_hxnnl, A->destroy_epl_params, "xnnlDestroyEpilogueParams");
    need(g_hxnnl, A->set_epl_params, "xnnlSetEpilogueParams");
    need(g_hxnnl, A->conv_create, "xnnlConvCreateGraph");
    A->conv_reorder_size = reinterpret_cast<int (*)(void *, void *, void *, void *, void *,
        void *, uint32_t *, uint32_t *)>(dlsym(g_hxnnl, "xnnlConvGetDataReorderSize"));
    A->conv_reorder = reinterpret_cast<int (*)(void *, void *, void *, void *, void *, void *,
        void *, void *, void *, void *, void *)>(dlsym(g_hxnnl, "xnnlConvDataReorder"));
    if (!A->conv_reorder_size || !A->conv_reorder) { fprintf(stderr, "missing reorder symbols\n"); exit(2); }
}

struct buf_t {
    void *mem = nullptr;
    void *cpu = nullptr;
    uint64_t va = 0;
    uint64_t cap = 0;
};

static int env_int(const char *k, int dflt) {
    const char *s = getenv(k);
    return s && *s ? atoi(s) : dflt;
}

static int buf_alloc(void *dev, buf_t *b, uint64_t bytes, const char *name) {
    uint64_t want = (bytes + 0xfff) & ~0xfffull;
    int flag = env_int("O3NPU_MEM_FLAG", 5);
    int rc = A->mem_alloc(&b->mem, dev, want, (uint32_t)flag, 0, name);
    if (rc != 0 || !b->mem) {
        fprintf(stderr, "midaMemoryAlloc(%s,%llu) -> %d\n", name, (unsigned long long)want, rc);
        return -1;
    }
    b->cpu = A->mem_ptr(b->mem);
    b->va = A->mem_va ? A->mem_va(b->mem) : 0;
    b->cap = bytes;
    if (!b->cpu || b->va == 0) { fprintf(stderr, "alloc %s: bad cpu/va\n", name); return -1; }
    // Clean/invalidate any dirty cache lines left by the dmabuf allocator before
    // the NPU writes this buffer (prevents stale zeros clobbering NPU output).
    if (env_int("O3NPU_ALLOC_CLEAN", 1)) {
        if (A->mem_cache_start) A->mem_cache_start(b->mem);
        if (A->mem_cache_end) A->mem_cache_end(b->mem);
    }
    return 0;
}

static double now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

struct conv_t {
    std::string name;
    int oc = 0, ic = 0, kh = 0, kw = 0, shift = 0, stride = 1, pad = 0;
    std::vector<int8_t> w;     // [oc][kh][kw][ic]
    std::vector<int32_t> bias; // [oc]
};

static bool load_weights_file(const char *path, std::vector<conv_t> &convs) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return false; }
    char magic[6];
    if (fread(magic, 1, 6, f) != 6 || memcmp(magic, "LITEW1", 6) != 0) { fprintf(stderr, "bad magic\n"); fclose(f); return false; }
    uint32_t n = 0;
    if (fread(&n, 4, 1, f) != 1) { fclose(f); return false; }
    for (uint32_t i = 0; i < n; i++) {
        uint32_t nl = 0;
        if (fread(&nl, 4, 1, f) != 1) { fclose(f); return false; }
        std::string name(nl, '\0');
        if (fread(&name[0], 1, nl, f) != nl) { fclose(f); return false; }
        uint32_t meta[8];
        if (fread(meta, 4, 8, f) != 8) { fclose(f); return false; }
        conv_t c;
        c.name = name;
        c.oc = (int)meta[0]; c.ic = (int)meta[1]; c.kh = (int)meta[2]; c.kw = (int)meta[3];
        c.shift = (int)meta[4]; c.stride = (int)meta[5]; c.pad = (int)meta[6];
        size_t wn = (size_t)c.oc * c.ic * c.kh * c.kw;
        c.w.resize(wn);
        if (fread(c.w.data(), 1, wn, f) != wn) { fclose(f); return false; }
        c.bias.resize(c.oc);
        if (fread(c.bias.data(), 4, c.oc, f) != (size_t)c.oc) { fclose(f); return false; }
        convs.push_back(std::move(c));
    }
    fclose(f);
    return true;
}

// CPU-side glue helpers (NHWC int8, RNE integer math identical to lite_ref.py)
static inline int8_t clamp_i8(int64_t v) {
    if (v > 127) return 127;
    if (v < -128) return -128;
    return (int8_t)v;
}
static inline int64_t rne_div_pow2(int64_t x, int k) {
    if (k <= 0) { uint64_t u = (uint64_t)x << (-k); return (int64_t)u; }
    int64_t half = 1LL << (k - 1);
    return (x + half - 1 + ((x >> k) & 1)) >> k;
}
static inline int64_t rne_scaled_add(int64_t a, int ea, int64_t b, int eb, int eo) {
    int m = std::min(ea, std::min(eb, eo));
    int64_t num = (a << (ea - m)) + (b << (eb - m));
    return rne_div_pow2(num, eo - m);
}

static void op_relu(std::vector<int8_t> &x) {
    for (auto &v : x) if (v < 0) v = 0;
}
static void op_add(const std::vector<int8_t> &a, int ea, const std::vector<int8_t> &b, int eb,
                   std::vector<int8_t> &out, int eo) {
    size_t n = a.size();
    out.resize(n);
    for (size_t i = 0; i < n; i++) out[i] = clamp_i8(rne_scaled_add(a[i], ea, b[i], eb, eo));
}
static void op_concat(const std::vector<int8_t> &a, int ca, const std::vector<int8_t> &b, int cb,
                      int H, int W, std::vector<int8_t> &out) {
    out.resize((size_t)H * W * (ca + cb));
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            int8_t *o = &out[((size_t)y * W + x) * (ca + cb)];
            memcpy(o, &a[((size_t)y * W + x) * ca], ca);
            memcpy(o + ca, &b[((size_t)y * W + x) * cb], cb);
        }
}
static void op_depth_to_space2(const std::vector<int8_t> &x, int H, int W, std::vector<int8_t> &out) {
    int C = 64, OC = 16;
    out.assign((size_t)(H * 2) * (W * 2) * OC, 0);
    for (int y = 0; y < H; y++)
        for (int xx = 0; xx < W; xx++) {
            const int8_t *in = &x[((size_t)y * W + xx) * C];
            for (int dy = 0; dy < 2; dy++)
                for (int dx = 0; dx < 2; dx++) {
                    int8_t *o = &out[((size_t)(2 * y + dy) * (W * 2) + (2 * xx + dx)) * OC];
                    memcpy(o, &in[(dy * 2 + dx) * OC], OC);
                }
        }
}

struct ctx_t {
    void *dev = nullptr, *xh = nullptr, *stream = nullptr;
    buf_t bin, bw, bsdp, bout;
    int l2b = 0x100000;
};


struct plan_t {
    conv_t cv;
    int H = 0, W = 0, IC = 0, OC = 0, KH = 0, KW = 0, S = 1, P = 0;
    int Hp = 0, Wp = 0, OHp = 0, OWp = 0, OH = 0, OW = 0;
    int ksize[2], strv[2], padv[4], dilv[2];
    int in_dims[4], w_dims[4], out_dims[4];
    float in_scale = 1.0f, out_scale = 1.0f;
    float ews = 1.0f, ewb = 0.0f, acts = 1.0f, cs = 1.0f, cb = 0.0f;
    int ea[10] = {2, 2, 0, 0, 1, 1, 1, 0, 1, 1};
    std::vector<float> wscale, xs, xb;
    void *cd = nullptr, *di = nullptr, *dw = nullptr, *dout = nullptr, *epl = nullptr, *ep = nullptr;
    buf_t out_buf;              // device output (padded OHp x OWp)
    buf_t in_buf;               // own input buffer when needed
    bool own_in = false;
    void *in_va = nullptr;
    uint64_t in_size = 0, out_size = 0;
    buf_t w_buf, sdp_buf;
    void *sub = nullptr, *exec = nullptr;
    bool padded_in = false;
};
struct grp_t {
    std::vector<int> idx;
    void *sub = nullptr, *exec = nullptr;
};
struct opts_t {
    int H = 0, W = 0;
    std::vector<plan_t> p;
    std::vector<grp_t> g;
    buf_t r_buf, e0lo_buf, e0hi_buf;
};

static double now_ms2() { return now_ms(); }

static int init_plan(ctx_t &C, plan_t &pl, int H, int W) {
    conv_t &cv = pl.cv;
    pl.H = H; pl.W = W;
    pl.IC = cv.ic; pl.OC = cv.oc; pl.KH = cv.kh; pl.KW = cv.kw; pl.S = cv.stride; pl.P = cv.pad;
    pl.OH = (H + 2 * pl.P - pl.KH) / pl.S + 1;
    pl.OW = (W + 2 * pl.P - pl.KW) / pl.S + 1;
    pl.ksize[0] = cv.kh; pl.ksize[1] = cv.kw;
    pl.strv[0] = cv.stride; pl.strv[1] = cv.stride;
    pl.padv[0] = pl.padv[1] = pl.padv[2] = pl.padv[3] = cv.pad;
    pl.dilv[0] = pl.dilv[1] = 1;
    pl.w_dims[0] = cv.oc; pl.w_dims[1] = cv.kh; pl.w_dims[2] = cv.kw; pl.w_dims[3] = cv.ic;
    pl.wscale.resize(cv.oc);
    float ws = ldexpf(1.0f, -cv.shift);
    for (int i = 0; i < cv.oc; i++) pl.wscale[i] = ws;
    pl.xs.resize(cv.oc); pl.xb.resize(cv.oc);
    for (int i = 0; i < cv.oc; i++) { pl.xs[i] = ws; pl.xb[i] = (float)cv.bias[i] * ws; }

    int rr = -1, found = 0; uint32_t s1 = 0, s2 = 0;
    for (int dh = 0; dh <= 16 && !found; dh++) {
        for (int dxp = 0; dxp <= 16 && !found; dxp++) {
            int Hp = H + dh, Wp = W + dxp;
            int OHp = (Hp + 2 * pl.P - pl.KH) / pl.S + 1;
            int OWp = (Wp + 2 * pl.P - pl.KW) / pl.S + 1;
            pl.cd = pl.di = pl.dw = pl.dout = pl.epl = pl.ep = nullptr;
            A->create_conv_desc(&pl.cd); A->create_desc(&pl.di); A->create_desc(&pl.dw); A->create_desc(&pl.dout);
            A->set_conv_desc(pl.cd, 4, pl.ksize, pl.padv, pl.strv, pl.dilv, 1, 0, 0, 0);
            pl.in_dims[0] = 1; pl.in_dims[1] = Hp; pl.in_dims[2] = Wp; pl.in_dims[3] = pl.IC;
            pl.out_dims[0] = 1; pl.out_dims[1] = OHp; pl.out_dims[2] = OWp; pl.out_dims[3] = pl.OC;
            A->set_desc(pl.di, pl.in_dims, 4, XNNL_TENSOR_NHWC, XNNL_DATA_INT8, XNNL_MEM_DDR, std::string("in"));
            A->set_desc(pl.dw, pl.w_dims, 4, XNNL_TENSOR_NHWC, XNNL_DATA_INT8, XNNL_MEM_DDR, std::string("w"));
            A->set_desc(pl.dout, pl.out_dims, 4, XNNL_TENSOR_NHWC, XNNL_DATA_INT8, XNNL_MEM_DDR, std::string("out"));
            A->set_quant(pl.di, false, false, &pl.in_scale, nullptr, XNNL_DATA_FLOAT, XNNL_DATA_FLOAT);
            A->set_quant(pl.dw, true, false, pl.wscale.data(), nullptr, XNNL_DATA_FLOAT, XNNL_DATA_FLOAT);
            A->set_quant(pl.dout, false, false, &pl.out_scale, nullptr, XNNL_DATA_FLOAT, XNNL_DATA_FLOAT);
            A->create_epl_desc(&pl.epl); A->create_epl_params(&pl.ep);
            A->set_epl_desc(pl.epl, pl.ea[0], pl.ea[1], pl.ea[2], pl.ea[3], pl.ea[4], pl.ea[5], pl.ea[6], pl.ea[7], pl.ea[8], pl.ea[9]);
            A->set_epl_params(pl.ep, pl.xs.data(), pl.xb.data(), &pl.ews, &pl.ewb, &pl.acts, &pl.cs, &pl.cb);
            uint32_t t1 = 0, t2 = 0;
            rr = A->conv_reorder_size(pl.cd, pl.di, pl.dw, nullptr, pl.dout, pl.epl, &t1, &t2);
            if (rr == 0 && t1 > 0) { found = 1; s1 = t1; s2 = t2; pl.Hp = Hp; pl.Wp = Wp; pl.OHp = OHp; pl.OWp = OWp; break; }
            A->destroy_desc(pl.di); A->destroy_desc(pl.dw); A->destroy_desc(pl.dout);
            A->destroy_conv_desc(pl.cd); A->destroy_epl_desc(pl.epl); A->destroy_epl_params(pl.ep);
        }
    }
    if (!found) { fprintf(stderr, "init_plan %s: no valid shape (rr=%d)\n", cv.name.c_str(), rr); return -1; }
    pl.padded_in = (pl.Hp != H || pl.Wp != W || pl.OHp != pl.OH || pl.OWp != pl.OW);
    pl.in_size = (uint64_t)pl.Hp * pl.Wp * pl.IC;
    pl.out_size = (uint64_t)pl.OHp * pl.OWp * pl.OC;

    uint32_t ss = s2 ? s2 : 1024u;
    std::vector<uint8_t> wdst(s1, 0xAA), sdp(ss, 0xBB);
    int rd = A->conv_reorder(pl.cd, pl.di, pl.dw, (void *)cv.w.data(), nullptr, nullptr, pl.dout, pl.epl, pl.ep,
                             wdst.data(), sdp.data());
    if (rd != 0) { fprintf(stderr, "reorder %s -> %d\n", cv.name.c_str(), rd); return -1; }
    if (buf_alloc(C.dev, &pl.w_buf, s1, (cv.name + "_w").c_str())) return -1;
    if (buf_alloc(C.dev, &pl.sdp_buf, ss, (cv.name + "_sdp").c_str())) return -1;
    if (A->mem_cache_start) A->mem_cache_start(pl.w_buf.mem);
    memcpy(pl.w_buf.cpu, wdst.data(), s1);
    if (A->mem_cache_end) A->mem_cache_end(pl.w_buf.mem);
    if (A->mem_cache_start) A->mem_cache_start(pl.sdp_buf.mem);
    memcpy(pl.sdp_buf.cpu, sdp.data(), ss);
    if (A->mem_cache_end) A->mem_cache_end(pl.sdp_buf.mem);
    return 0;
}

static int launch_exec(void *exec, ctx_t &C) {
    midaLaunchConfig lc; memset(&lc, 0, sizeof lc);
    lc.cu_num = (uint32_t)env_int("O3NPU_CU", 2);
    lc.performance_level = (uint32_t)env_int("O3NPU_PERF", 2);
    lc.ddr_ratio = 1.0f; lc.fw_timeout = 10000; lc.name = "fsr412_lite";
    int lr = A->stream_launch(exec, &lc, C.stream);
    int sr = lr == 0 ? A->stream_sync(C.stream) : lr;
    return lr != 0 ? lr : sr;
}

static inline void relu_p(int8_t *p, size_t n) {
    size_t i = 0;
#if defined(__aarch64__)
    int8x16_t z = vdupq_n_s8(0);
    for (; i + 16 <= n; i += 16) {
        int8x16_t v = vld1q_s8(p + i);
        vst1q_s8(p + i, vmaxq_s8(v, z));
    }
#endif
    for (; i < n; i++) if (p[i] < 0) p[i] = 0;
}
static inline void add_2a_b_p(const int8_t *a, const int8_t *b, int8_t *o, size_t n) {
    size_t i = 0;
#if defined(__aarch64__)
    int16x8_t one = vdupq_n_s16(1);
    for (; i + 16 <= n; i += 16) {
        int8x16_t va = vld1q_s8(a + i), vb = vld1q_s8(b + i);
        int16x8_t lo = vaddl_s8(vget_low_s8(va), vget_low_s8(va));
        int16x8_t hi = vaddl_s8(vget_high_s8(va), vget_high_s8(va));
        lo = vaddq_s16(lo, vmovl_s8(vget_low_s8(vb)));
        hi = vaddq_s16(hi, vmovl_s8(vget_high_s8(vb)));
        int16x8_t bitlo = vandq_s16(vshrq_n_s16(lo, 1), one);
        int16x8_t bithi = vandq_s16(vshrq_n_s16(hi, 1), one);
        lo = vshrq_n_s16(vaddq_s16(lo, bitlo), 1);
        hi = vshrq_n_s16(vaddq_s16(hi, bithi), 1);
        vst1q_s8(o + i, vcombine_s8(vqmovn_s16(lo), vqmovn_s16(hi)));
    }
#endif
    for (; i < n; i++) {
        int x = ((int)a[i] << 1) + (int)b[i];
        int y = (x + ((x >> 1) & 1)) >> 1;
        o[i] = clamp_i8(y);
    }
}
static inline void add_clamp_p(const int8_t *a, const int8_t *b, int8_t *o, size_t n) {
    size_t i = 0;
#if defined(__aarch64__)
    for (; i + 16 <= n; i += 16) {
        int8x16_t va = vld1q_s8(a + i), vb = vld1q_s8(b + i);
        int16x8_t lo = vaddl_s8(vget_low_s8(va), vget_low_s8(vb));
        int16x8_t hi = vaddl_s8(vget_high_s8(va), vget_high_s8(vb));
        vst1q_s8(o + i, vcombine_s8(vqmovn_s16(lo), vqmovn_s16(hi)));
    }
#endif
    for (; i < n; i++) o[i] = clamp_i8((int)a[i] + (int)b[i]);
}
static inline void add_a2b_clamp_p(const int8_t *a, const int8_t *b, int8_t *o, size_t n) {
    size_t i = 0;
#if defined(__aarch64__)
    for (; i + 16 <= n; i += 16) {
        int8x16_t va = vld1q_s8(a + i), vb = vld1q_s8(b + i);
        int16x8_t alo = vmovl_s8(vget_low_s8(va)), ahi = vmovl_s8(vget_high_s8(va));
        int16x8_t blo = vaddl_s8(vget_low_s8(vb), vget_low_s8(vb));
        int16x8_t bhi = vaddl_s8(vget_high_s8(vb), vget_high_s8(vb));
        vst1q_s8(o + i, vcombine_s8(vqmovn_s16(vaddq_s16(alo, blo)), vqmovn_s16(vaddq_s16(ahi, bhi))));
    }
#endif
    for (; i < n; i++) o[i] = clamp_i8((int)a[i] + 2 * (int)b[i]);
}
static void concat_nhwc_p(const int8_t *a, int ca, const int8_t *b, int cb, int H, int W, int8_t *o) {
    if (ca == 16 && cb == 16) {
#if defined(__aarch64__)
        size_t npix = (size_t)H * W;
        for (size_t i = 0; i < npix; i++) {
            int8x16_t va = vld1q_s8(a + i * 16), vb = vld1q_s8(b + i * 16);
            vst1q_s8(o + i * 32, va);
            vst1q_s8(o + i * 32 + 16, vb);
        }
        return;
#endif
    }
    int co = ca + cb;
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            int8_t *d = o + ((size_t)y * W + x) * co;
            memcpy(d, a + ((size_t)y * W + x) * ca, ca);
            memcpy(d + ca, b + ((size_t)y * W + x) * cb, cb);
        }
}
static void d2s_add_r_p(const int8_t *up, int H, int W, const int8_t *r, int8_t *o) {
    int W2 = W * 2;
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            const int8_t *u = up + ((size_t)y * W + x) * 64;
            for (int dy = 0; dy < 2; dy++)
                for (int dx = 0; dx < 2; dx++) {
                    size_t oi = ((size_t)(2 * y + dy) * W2 + (2 * x + dx)) * 16;
                    const int8_t *ru = r + oi, *uu = u + (dy * 2 + dx) * 16;
                    int8_t *oo = o + oi;
                    for (int c = 0; c < 16; c++) oo[c] = clamp_i8((int)ru[c] + (int)uu[c]);
                }
        }
}
static void copy_padded_in(buf_t &dst, int H, int W, int Hp, int Wp, int C, const int8_t *src) {
    // dst padding rows/cols are pre-zeroed at init; only copy valid region
    if (A->mem_cache_start) A->mem_cache_start(dst.mem);
    if (W == Wp) memcpy(dst.cpu, src, (size_t)H * W * C);
    else for (int y = 0; y < H; y++) memcpy((int8_t *)dst.cpu + (size_t)y * Wp * C, src + (size_t)y * W * C, (size_t)W * C);
    if (A->mem_cache_end) A->mem_cache_end(dst.mem);
}

static void usage_opt() {
    fprintf(stderr, "usage: fsr412_lite_npu_opt --h H --w W --input in.bin [--weights w.bin] --output out.bin\n");
    exit(1);
}

int main(int argc, char **argv) {
    int H = 0, W = 0;
    const char *in_path = nullptr, *out_path = nullptr, *w_path = "lite_weights.bin";
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--h") && i + 1 < argc) H = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--w") && i + 1 < argc) W = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--input") && i + 1 < argc) in_path = argv[++i];
        else if (!strcmp(argv[i], "--output") && i + 1 < argc) out_path = argv[++i];
        else if (!strcmp(argv[i], "--weights") && i + 1 < argc) w_path = argv[++i];
        else usage_opt();
    }
    if (!H || !W || !in_path || !out_path) usage_opt();
    double t_all = now_ms();

    std::vector<conv_t> convs;
    if (!load_weights_file(w_path, convs)) return 1;
    if (convs.size() != 15) { fprintf(stderr, "expected 15 convs, got %zu\n", convs.size()); return 1; }

    load_libs(); bind_api();
    ctx_t C;
    midaDeviceConfig devcfg; memset(&devcfg, 0, sizeof devcfg);
    int rc = A->device_get(&C.dev, 0, &devcfg);
    if (rc || !C.dev) { fprintf(stderr, "midaDeviceGet -> %d\n", rc); return 2; }
    rc = A->xcreate(&C.xh, C.dev);
    if (rc || !C.xh) { fprintf(stderr, "xnnlCreate -> %d\n", rc); return 2; }
    midaStreamConfig scfg; memset(&scfg, 0, sizeof scfg); scfg.type = 1;
    rc = A->stream_create(&C.stream, C.dev, &scfg);
    if (rc || !C.stream) { fprintf(stderr, "midaStreamCreate -> %d\n", rc); return 2; }
    C.l2b = 0x100000;

    // shapes of all layers (H,W chain): 0..4 at (H,W); 5..12 at (H/2,W/2); 13,14 at (H/2,W/2)
    int lh[15], lw[15];
    lh[0] = H; lw[0] = W;
    // propagate using conv strides
    for (int i = 0; i < 15; i++) {
        if (i > 0) { lh[i] = lh[i - 1]; lw[i] = lw[i - 1]; }
        // note: layer i input resolution is determined by network topology (see below)
    }
    // explicit mapping per network topology:
    int H1 = H, W1 = W, H2 = H / 2, W2 = W / 2;
    int inH[15] = {H1, H1, H1, H1, H1, H2, H2, H2, H2, H2, H2, H2, H2, H2, H2};
    int inW[15] = {W1, W1, W1, W1, W1, W2, W2, W2, W2, W2, W2, W2, W2, W2, W2};
    opts_t o;
    o.H = H; o.W = W; o.p.resize(15);
    for (int i = 0; i < 15; i++) {
        o.p[i].cv = convs[i];
        if (init_plan(C, o.p[i], inH[i], inW[i])) return 3;
    }
    // allocate output buffers & own input buffers
    for (int i = 0; i < 15; i++) {
        plan_t &pl = o.p[i];
        if (buf_alloc(C.dev, &pl.out_buf, pl.out_size, (pl.cv.name + "_out").c_str())) return 3;
    }
    for (int i : {0, 5, 6, 9, 10, 13, 14}) {
        plan_t &pl = o.p[i]; pl.own_in = true;
        if (buf_alloc(C.dev, &pl.in_buf, pl.in_size, (pl.cv.name + "_in").c_str())) return 3;
    }
    if (buf_alloc(C.dev, &o.r_buf, (uint64_t)H * W * 16, "r")) return 3;
    if (buf_alloc(C.dev, &o.e0lo_buf, (uint64_t)H2 * W2 * 16, "e0lo")) return 3;
    if (buf_alloc(C.dev, &o.e0hi_buf, (uint64_t)H2 * W2 * 16, "e0hi")) return 3;
    // zero-init padded input buffers (padding rows must stay zero)
    for (int i : {5, 9}) {
        plan_t &pl = o.p[i];
        if (A->mem_cache_start) A->mem_cache_start(pl.in_buf.mem);
        memset(pl.in_buf.cpu, 0, pl.in_size);
        if (A->mem_cache_end) A->mem_cache_end(pl.in_buf.mem);
    }
    // wire in_va
    for (int i = 0; i < 15; i++) {
        plan_t &pl = o.p[i];
        void *src_va = nullptr;
        if (pl.own_in) src_va = (void *)pl.in_buf.va;
        else {
            int srcidx = -1;
            if (i == 1) srcidx = 0;        // h1
            else if (i == 2) srcidx = 1;   // m1 (relu in place on out1)
            else if (i == 3 || i == 4) src_va = (void *)o.r_buf.va;
            else if (i == 7 || i == 8) srcidx = 6; // m2 (relu in place on out6)
            else if (i == 11 || i == 12) srcidx = 10; // m3 (relu on out10)
            if (srcidx >= 0) src_va = (void *)o.p[srcidx].out_buf.va;
        }
        pl.in_va = src_va;
        if (!pl.in_va) { fprintf(stderr, "in_va null for %d\n", i); return 3; }
    }
    // create subgraphs per group (merge convs without CPU glue between them), instantiate once
    double t_init0 = now_ms();
    {
        const std::vector<std::vector<int>> gidx = {
            {0, 1}, {2}, {3, 4}, {5}, {6}, {7, 8}, {9}, {10}, {11, 12}, {13, 14}};
        o.g.resize(gidx.size());
        for (size_t gi = 0; gi < gidx.size(); gi++) {
            grp_t &g = o.g[gi];
            g.idx = gidx[gi];
            int r = A->sub_create(&g.sub, C.dev, nullptr);
            if (r || !g.sub) { fprintf(stderr, "sub_create group %zu -> %d\n", gi, r); return 4; }
            for (int li : g.idx) {
                plan_t &pl = o.p[li];
                r = A->conv_create(C.xh, g.sub, (uint32_t)C.l2b, pl.cd, pl.di, pl.in_va, pl.dw, (void *)pl.w_buf.va,
                                   pl.epl, (void *)pl.sdp_buf.va, pl.dout, (void *)pl.out_buf.va);
                if (r) { fprintf(stderr, "conv_create %s -> %d\n", pl.cv.name.c_str(), r); return 4; }
            }
            midaSubgraphExecParams eparams; memset(&eparams, 0, sizeof eparams);
            r = A->sub_instantiate(&g.exec, g.sub, &eparams);
            if (r || !g.exec) { fprintf(stderr, "instantiate group %zu -> %d\n", gi, r); return 4; }
        }
    }
    double t_init = now_ms() - t_init0;
    printf("init: %.1f ms (15 convs in %zu subgraphs precompiled)\n", t_init, o.g.size());

    // load input into conv0.in_buf
    std::vector<int8_t> in0((size_t)H * W * 16);
    {
        FILE *fi = fopen(in_path, "rb");
        if (!fi) { perror(in_path); return 1; }
        if (fread(in0.data(), 1, in0.size(), fi) != in0.size()) { fprintf(stderr, "short input\n"); fclose(fi); return 1; }
        fclose(fi);
    }
    plan_t *P = o.p.data();
    int8_t *out = (int8_t *)malloc((size_t)H * W * 16);
    if (!out) { fprintf(stderr, "oom\n"); return 1; }
    // frame start timing
    double t_frame = now_ms();
    double t_launch = 0, t_glue = 0;
    auto rung = [&](int gi) -> int {
        double s = now_ms();
        int r = launch_exec(o.g[gi].exec, C);
        t_launch += now_ms() - s;
        if (r) { fprintf(stderr, "launch group %d -> %d\n", gi, r); return -1; }
        return 0;
    };
    auto gl = [&](int idx) { // invalidate CPU view of NPU output
        if (A->mem_cache_start) A->mem_cache_start(P[idx].out_buf.mem);
    };
    auto gl_end = [&](buf_t &b) { if (A->mem_cache_end) A->mem_cache_end(b.mem); };
    auto gl_start = [&](buf_t &b) { if (A->mem_cache_start) A->mem_cache_start(b.mem); };

    // x0
    {
        double s = now_ms();
        gl_start(P[0].in_buf); memcpy(P[0].in_buf.cpu, in0.data(), in0.size()); gl_end(P[0].in_buf);
        t_glue += now_ms() - s;
    }
    // conv0 -> conv1 -> relu(O1) -> conv2
    if (rung(0)) return 5; // conv0+conv1
    {
        double s = now_ms(); gl(1);
        relu_p((int8_t *)P[1].out_buf.cpu, (size_t)H * W * 32);
        gl_end(P[1].out_buf); t_glue += now_ms() - s;
    }
    if (rung(1)) return 5; // conv2
    // r = add(f1,1, x0,0, 1)  [O2 + x0]
    {
        double s = now_ms(); gl(2); gl_start(o.r_buf);
        add_2a_b_p((const int8_t *)P[2].out_buf.cpu, (const int8_t *)P[0].in_buf.cpu,
                   (int8_t *)o.r_buf.cpu, (size_t)H * W * 16);
        gl_end(o.r_buf); t_glue += now_ms() - s;
    }
    if (rung(2)) return 5; // conv3+conv4
    // padded copy O3 -> conv5.in (d0_lo), O4 -> d0_hi stays
    {
        double s = now_ms(); gl(3);
        copy_padded_in(P[5].in_buf, H2, W2, P[5].Hp, P[5].Wp, 16, (const int8_t *)P[3].out_buf.cpu);
        t_glue += now_ms() - s;
    }
    if (rung(3)) return 5; // conv5 (h2 in O5)
    // concat c2 = h2 || d0_hi -> conv6.in
    {
        double s = now_ms(); gl(4); gl(5); gl_start(P[6].in_buf);
        concat_nhwc_p((const int8_t *)P[5].out_buf.cpu, 16, (const int8_t *)P[4].out_buf.cpu, 16,
                      H2, W2, (int8_t *)P[6].in_buf.cpu);
        gl_end(P[6].in_buf); t_glue += now_ms() - s;
    }
    if (rung(4)) return 5; // conv6 (m2 in O6)
    {
        double s = now_ms(); gl(6);
        relu_p((int8_t *)P[6].out_buf.cpu, (size_t)H2 * W2 * 64);
        gl_end(P[6].out_buf); t_glue += now_ms() - s;
    }
    if (rung(5)) return 5; // conv7+conv8
    // e0lo = add(f2_lo,1, d0_lo,0, 1); e0hi likewise
    {
        double s = now_ms(); gl(7); gl(8);
        gl_start(o.e0lo_buf);
        add_2a_b_p((const int8_t *)P[7].out_buf.cpu, (const int8_t *)P[3].out_buf.cpu,
                   (int8_t *)o.e0lo_buf.cpu, (size_t)H2 * W2 * 16);
        gl_end(o.e0lo_buf);
        gl_start(o.e0hi_buf);
        add_2a_b_p((const int8_t *)P[8].out_buf.cpu, (const int8_t *)P[4].out_buf.cpu,
                   (int8_t *)o.e0hi_buf.cpu, (size_t)H2 * W2 * 16);
        gl_end(o.e0hi_buf);
        // padded copy e0lo -> conv9.in
        copy_padded_in(P[9].in_buf, H2, W2, P[9].Hp, P[9].Wp, 16, (const int8_t *)o.e0lo_buf.cpu);
        t_glue += now_ms() - s;
    }
    if (rung(6)) return 5; // conv9 (h3 in O9)
    // concat c3 = h3 || e0hi -> conv10.in
    {
        double s = now_ms(); gl(9); gl_start(P[10].in_buf);
        concat_nhwc_p((const int8_t *)P[9].out_buf.cpu, 16, (const int8_t *)o.e0hi_buf.cpu, 16,
                      H2, W2, (int8_t *)P[10].in_buf.cpu);
        gl_end(P[10].in_buf); t_glue += now_ms() - s;
    }
    if (rung(7)) return 5; // conv10 (m3 in O10)
    {
        double s = now_ms(); gl(10);
        relu_p((int8_t *)P[10].out_buf.cpu, (size_t)H2 * W2 * 64);
        gl_end(P[10].out_buf); t_glue += now_ms() - s;
    }
    if (rung(8)) return 5; // conv11+conv12
    // z3_lo = clamp(f3_lo + e0_lo) -> conv13.in ; z3_hi = clamp(f3_hi + 2*e0_hi) -> conv14.in
    {
        double s = now_ms(); gl(11); gl(12);
        gl_start(P[13].in_buf);
        add_clamp_p((const int8_t *)P[11].out_buf.cpu, (const int8_t *)o.e0lo_buf.cpu,
                    (int8_t *)P[13].in_buf.cpu, (size_t)H2 * W2 * 16);
        gl_end(P[13].in_buf);
        gl_start(P[14].in_buf);
        add_a2b_clamp_p((const int8_t *)P[12].out_buf.cpu, (const int8_t *)o.e0hi_buf.cpu,
                        (int8_t *)P[14].in_buf.cpu, (size_t)H2 * W2 * 16);
        gl_end(P[14].in_buf);
        t_glue += now_ms() - s;
    }
    if (rung(9)) return 5; // conv13+conv14
    // out = clamp( d2s(clamp(up_lo+up_hi)) + r )
    {
        double s = now_ms(); gl(13); gl(14);
        const int8_t *L = (const int8_t *)P[13].out_buf.cpu;
        const int8_t *U = (const int8_t *)P[14].out_buf.cpu;
        for (int y = 0; y < H2; y++) {
            const int8_t *rl = L + (size_t)y * W2 * 64;
            const int8_t *ru = U + (size_t)y * W2 * 64;
            int8_t *o0 = out + (size_t)(2 * y) * (2 * W2) * 16;
            int8_t *o1 = out + (size_t)(2 * y + 1) * (2 * W2) * 16;
            for (int x = 0; x < W2; x++) {
                const int8_t *pl = rl + (size_t)x * 64;
                const int8_t *pu = ru + (size_t)x * 64;
                int8_t *d0 = o0 + (size_t)(2 * x) * 16;
                int8_t *d1 = o0 + (size_t)(2 * x + 1) * 16;
                int8_t *d2 = o1 + (size_t)(2 * x) * 16;
                int8_t *d3 = o1 + (size_t)(2 * x + 1) * 16;
#if defined(__aarch64__)
                {
                    int8x16_t a0 = vld1q_s8(pl), b0 = vld1q_s8(pu);
                    int8x16_t a1 = vld1q_s8(pl + 16), b1 = vld1q_s8(pu + 16);
                    int8x16_t a2 = vld1q_s8(pl + 32), b2 = vld1q_s8(pu + 32);
                    int8x16_t a3 = vld1q_s8(pl + 48), b3 = vld1q_s8(pu + 48);
                    int16x8_t s0 = vaddl_s8(vget_low_s8(a0), vget_low_s8(b0));
                    int16x8_t s1 = vaddl_s8(vget_high_s8(a0), vget_high_s8(b0));
                    vst1q_s8(d0, vcombine_s8(vqmovn_s16(s0), vqmovn_s16(s1)));
                    s0 = vaddl_s8(vget_low_s8(a1), vget_low_s8(b1));
                    s1 = vaddl_s8(vget_high_s8(a1), vget_high_s8(b1));
                    vst1q_s8(d1, vcombine_s8(vqmovn_s16(s0), vqmovn_s16(s1)));
                    s0 = vaddl_s8(vget_low_s8(a2), vget_low_s8(b2));
                    s1 = vaddl_s8(vget_high_s8(a2), vget_high_s8(b2));
                    vst1q_s8(d2, vcombine_s8(vqmovn_s16(s0), vqmovn_s16(s1)));
                    s0 = vaddl_s8(vget_low_s8(a3), vget_low_s8(b3));
                    s1 = vaddl_s8(vget_high_s8(a3), vget_high_s8(b3));
                    vst1q_s8(d3, vcombine_s8(vqmovn_s16(s0), vqmovn_s16(s1)));
                }
#else
                for (int c = 0; c < 16; c++) {
                    d0[c] = clamp_i8((int)pl[c] + (int)pu[c]);
                    d1[c] = clamp_i8((int)pl[16 + c] + (int)pu[16 + c]);
                    d2[c] = clamp_i8((int)pl[32 + c] + (int)pu[32 + c]);
                    d3[c] = clamp_i8((int)pl[48 + c] + (int)pu[48 + c]);
                }
#endif
            }
        }
        add_clamp_p(out, (const int8_t *)o.r_buf.cpu, out, (size_t)H * W * 16);
        t_glue += now_ms() - s;
    }
    double t_frame_total = now_ms() - t_frame;
    double t_wall = now_ms() - t_all;
    FILE *fo = fopen(out_path, "wb");
    if (!fo) { perror(out_path); return 5; }
    fwrite(out, 1, (size_t)H * W * 16, fo);
    fclose(fo);
    long long sum = 0; int mn = 127, mx = -128, nz = 0;
    size_t nout = (size_t)H * W * 16;
    for (size_t i = 0; i < nout; i++) { int8_t v = out[i]; sum += v; mn = std::min(mn, (int)v); mx = std::max(mx, (int)v); if (v) nz++; }
    printf("out: n=%zu sum=%lld min=%d max=%d mean=%.3f nonzero=%d\n", nout, sum, mn, mx,
           (double)sum / (double)nout, nz);
    printf("frame: total=%.1f ms (launch+sync=%.1f, glue=%.1f, other=%.1f)  wall=%.1f ms\n",
           t_frame_total, t_launch, t_glue, t_frame_total - t_launch - t_glue, t_wall);
    // cleanup omitted (process exit releases device)
    return 0;
}
