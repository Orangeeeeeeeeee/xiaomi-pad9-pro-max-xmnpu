// fsr412_lite_frameloop.cpp - FSR 4.1.2 Lite single-process frame loop on Xiaomi Pad 9 Pro Max (O3):
//   GPU prepass (0000) -> NPU 15 convs (xnnl, 10 grouped subgraphs) -> GPU K1/K2 (0009+0013)
// Built on tools/npu/src/fsr412_lite_npu_opt.cpp (NPU) + tools/fsr412/src/lite_harness.cpp (Vulkan pre/post).
// Build (NDK r27c):
//   aarch64-linux-android35-clang++ -std=c++17 -O3 -fPIE -pie -I nx/third_party/Vulkan-Headers/include \
//     -Wl,--dynamic-linker=/system/bin/linker64 -Wl,-rpath,/vendor/lib64:/system/lib64 \
//     tools/npu/src/fsr412_lite_frameloop.cpp -o tools/npu/out/fsr412_lite_frameloop
// Usage:
//   fsr412_lite_frameloop --data <spv dir> --weights lite_weights.bin --in <960x540 rgba16f> --out <dir> [--frames N] [--zero-pre] [--h 540 --w 960]
#include <vulkan/vulkan.h>
#include <omp.h>
#include <fstream>

#include <dlfcn.h>

// Optional full-graph NPU backend (xnnlc_fg2 / xnnl_fg2_rt.o). When built without it these are unused.
extern "C" int xfg2_init(const char *plan_path);
extern "C" int xfg2_run(const void *in, void *out, double *run_ms);
extern "C" int xfg2_submit(const void *in, double *copy_in_ms, double *launch_ms);
extern "C" int xfg2_finish(void *out, double *sync_ms, double *copy_out_ms);
extern "C" int xfg2_submit_ex(const void *src, uint32_t src_stride, uint32_t src_off, double *copy_in_ms, double *launch_ms);
extern "C" int xfg2_finish_ex(void *dst, uint32_t dst_stride, uint32_t dst_off, double *sync_ms, double *copy_out_ms);
extern "C" double xfg2_init_ms(void);
extern "C" int xfg2_get_arena(void **mem, int *fd, uint64_t *arena_bytes,
                              uint64_t *in_off, uint64_t *in_bytes,
                              uint64_t *out_off, uint64_t *out_bytes,
                              uint32_t *H, uint32_t *H0, uint32_t *W);
extern "C" int xfg2_submit_zc(double *launch_ms);
extern "C" int xfg2_finish_zc(double *sync_ms);
extern "C" int xfg2_init_slot(int slot, const char *plan_path);
extern "C" int xfg2_get_arena_slot(int slot, void **mem, int *fd, uint64_t *arena_bytes,
                                   uint64_t *in_off, uint64_t *in_bytes,
                                   uint64_t *out_off, uint64_t *out_bytes,
                                   uint32_t *H, uint32_t *H0, uint32_t *W);
extern "C" int xfg2_submit_zc_slot(int slot, double *launch_ms);
extern "C" int xfg2_finish_zc_slot(int slot, double *sync_ms);

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fcntl.h>
#include <unistd.h>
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
    // Clean dirty cache lines from the dmabuf allocator before NPU first writes here.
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
    size_t nv = n & ~(size_t)15, i = nv;
#if defined(__aarch64__)
    long long chunks = (long long)(nv / 16);
#pragma omp parallel for schedule(static)
    for (long long k = 0; k < chunks; k++) {
        size_t j = (size_t)k * 16;
        int8x16_t z = vdupq_n_s8(0);
        int8x16_t v = vld1q_s8(p + j);
        vst1q_s8(p + j, vmaxq_s8(v, z));
    }
#endif
    for (; i < n; i++) if (p[i] < 0) p[i] = 0;
}
static inline void add_2a_b_p(const int8_t *a, const int8_t *b, int8_t *o, size_t n) {
    size_t nv = n & ~(size_t)15, i = nv;
#if defined(__aarch64__)
    long long chunks = (long long)(nv / 16);
#pragma omp parallel for schedule(static)
    for (long long k = 0; k < chunks; k++) {
        size_t j = (size_t)k * 16;
        int16x8_t one = vdupq_n_s16(1);
        int8x16_t va = vld1q_s8(a + j), vb = vld1q_s8(b + j);
        int16x8_t lo = vaddl_s8(vget_low_s8(va), vget_low_s8(va));
        int16x8_t hi = vaddl_s8(vget_high_s8(va), vget_high_s8(va));
        lo = vaddq_s16(lo, vmovl_s8(vget_low_s8(vb)));
        hi = vaddq_s16(hi, vmovl_s8(vget_high_s8(vb)));
        int16x8_t bitlo = vandq_s16(vshrq_n_s16(lo, 1), one);
        int16x8_t bithi = vandq_s16(vshrq_n_s16(hi, 1), one);
        lo = vshrq_n_s16(vaddq_s16(lo, bitlo), 1);
        hi = vshrq_n_s16(vaddq_s16(hi, bithi), 1);
        vst1q_s8(o + j, vcombine_s8(vqmovn_s16(lo), vqmovn_s16(hi)));
    }
#endif
    for (; i < n; i++) {
        int x = ((int)a[i] << 1) + (int)b[i];
        int y = (x + ((x >> 1) & 1)) >> 1;
        o[i] = clamp_i8(y);
    }
}
static inline void add_clamp_p(const int8_t *a, const int8_t *b, int8_t *o, size_t n) {
    size_t nv = n & ~(size_t)15, i = nv;
#if defined(__aarch64__)
    long long chunks = (long long)(nv / 16);
#pragma omp parallel for schedule(static)
    for (long long k = 0; k < chunks; k++) {
        size_t j = (size_t)k * 16;
        int8x16_t va = vld1q_s8(a + j), vb = vld1q_s8(b + j);
        int16x8_t lo = vaddl_s8(vget_low_s8(va), vget_low_s8(vb));
        int16x8_t hi = vaddl_s8(vget_high_s8(va), vget_high_s8(vb));
        vst1q_s8(o + j, vcombine_s8(vqmovn_s16(lo), vqmovn_s16(hi)));
    }
#endif
    for (; i < n; i++) o[i] = clamp_i8((int)a[i] + (int)b[i]);
}
static inline void add_a2b_clamp_p(const int8_t *a, const int8_t *b, int8_t *o, size_t n) {
    size_t nv = n & ~(size_t)15, i = nv;
#if defined(__aarch64__)
    long long chunks = (long long)(nv / 16);
#pragma omp parallel for schedule(static)
    for (long long k = 0; k < chunks; k++) {
        size_t j = (size_t)k * 16;
        int8x16_t va = vld1q_s8(a + j), vb = vld1q_s8(b + j);
        int16x8_t alo = vmovl_s8(vget_low_s8(va)), ahi = vmovl_s8(vget_high_s8(va));
        int16x8_t blo = vaddl_s8(vget_low_s8(vb), vget_low_s8(vb));
        int16x8_t bhi = vaddl_s8(vget_high_s8(vb), vget_high_s8(vb));
        vst1q_s8(o + j, vcombine_s8(vqmovn_s16(vaddq_s16(alo, blo)), vqmovn_s16(vaddq_s16(ahi, bhi))));
    }
#endif
    for (; i < n; i++) o[i] = clamp_i8((int)a[i] + 2 * (int)b[i]);
}
static void concat_nhwc_p(const int8_t *a, int ca, const int8_t *b, int cb, int H, int W, int8_t *o) {
    if (ca == 16 && cb == 16) {
#if defined(__aarch64__)
        size_t npix = (size_t)H * W;
#pragma omp parallel for schedule(static)
        for (long long ii = 0; ii < (long long)npix; ii++) {
            size_t i = (size_t)ii;
            int8x16_t va = vld1q_s8(a + i * 16), vb = vld1q_s8(b + i * 16);
            vst1q_s8(o + i * 32, va);
            vst1q_s8(o + i * 32 + 16, vb);
        }
        return;
#endif
    }
    int co = ca + cb;
#pragma omp parallel for schedule(static)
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
    else {
#pragma omp parallel for schedule(static)
        for (int y = 0; y < H; y++) memcpy((int8_t *)dst.cpu + (size_t)y * Wp * C, src + (size_t)y * W * C, (size_t)W * C);
    }
    if (A->mem_cache_end) A->mem_cache_end(dst.mem);
}

#define VKCHECK(x) do { VkResult _r=(x); if(_r!=VK_SUCCESS){ fprintf(stderr,"VK error %d at line %d: %s\n",(int)_r,__LINE__,#x); exit(1);} } while(0)

static std::vector<uint8_t> read_file(const std::string& p){
  std::ifstream f(p, std::ios::binary|std::ios::ate);
  if(!f){ fprintf(stderr,"cannot open %s\n",p.c_str()); exit(1);} 
  size_t n=(size_t)f.tellg(); f.seekg(0); std::vector<uint8_t> v(n); f.read((char*)v.data(),(std::streamsize)n); return v;
}
static void write_file(const std::string& p, const void* d, size_t n){
  FILE* f=fopen(p.c_str(),"wb"); if(!f){ fprintf(stderr,"cannot write %s\n",p.c_str()); exit(1);} 
  if(n && fwrite(d,1,n,f)!=n){ fprintf(stderr,"short write %s\n",p.c_str()); exit(1);} fclose(f);
}

struct Buf { VkBuffer b=0; VkDeviceMemory m=0; VkDeviceSize size=0; void* map=nullptr; };
struct Img { VkImage img=0; VkDeviceMemory m=0; VkImageView view=0; VkFormat fmt=VK_FORMAT_UNDEFINED; uint32_t w=0,h=0; };

struct L4OptConsts {
  float inv_size[2]; float scale[2]; float inv_scale[2]; float jitter[2]; float mv_scale[2];
  float tex_size[2]; float max_render_size[2]; float motion_vector_jitter_cancellation[2];
  uint32_t width, height, reset, width_lr, height_lr;
  float pre_exposure, previous_pre_exposure; uint32_t rcas_enabled; float rcas_sharpness; float padding;
};
static_assert(sizeof(L4OptConsts)==104,"L4OptConsts size");

static uint32_t find_mem(VkPhysicalDevice pd, uint32_t bits, VkMemoryPropertyFlags need, VkMemoryPropertyFlags prefer){
  VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd,&mp);
  for(int pass=0;pass<2;pass++) for(uint32_t i=0;i<mp.memoryTypeCount;i++){
    if(!(bits&(1u<<i))) continue;
    VkMemoryPropertyFlags pf=mp.memoryTypes[i].propertyFlags;
    if((pf&need)!=need) continue;
    if(pass==0 && (pf&prefer)!=prefer) continue;
    return i;
  }
  fprintf(stderr,"find_mem failed bits=%x need=%x\n",bits,(unsigned)need); exit(1);
}
static Buf create_buf(VkPhysicalDevice pd, VkDevice dev, VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags need, VkMemoryPropertyFlags prefer, bool map){
  VkBufferCreateInfo bci{}; bci.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO; bci.size=size; bci.usage=usage; bci.sharingMode=VK_SHARING_MODE_EXCLUSIVE;
  Buf r; VKCHECK(vkCreateBuffer(dev,&bci,nullptr,&r.b));
  VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev,r.b,&mr);
  VkMemoryAllocateInfo mai{}; mai.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO; mai.allocationSize=mr.size; mai.memoryTypeIndex=find_mem(pd,mr.memoryTypeBits,need,prefer);
  VKCHECK(vkAllocateMemory(dev,&mai,nullptr,&r.m)); VKCHECK(vkBindBufferMemory(dev,r.b,r.m,0));
  r.size=size; if(map) VKCHECK(vkMapMemory(dev,r.m,0,size,0,&r.map)); return r;
}
static Img create_img(VkPhysicalDevice pd, VkDevice dev, VkFormat fmt, uint32_t w, uint32_t h, VkImageUsageFlags usage){
  VkImageCreateInfo ci{}; ci.sType=VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO; ci.imageType=VK_IMAGE_TYPE_2D; ci.format=fmt; ci.extent.width=w; ci.extent.height=h; ci.extent.depth=1;
  ci.mipLevels=1; ci.arrayLayers=1; ci.samples=VK_SAMPLE_COUNT_1_BIT; ci.tiling=VK_IMAGE_TILING_OPTIMAL; ci.usage=usage; ci.sharingMode=VK_SHARING_MODE_EXCLUSIVE; ci.initialLayout=VK_IMAGE_LAYOUT_UNDEFINED;
  Img r; r.fmt=fmt; r.w=w; r.h=h; VKCHECK(vkCreateImage(dev,&ci,nullptr,&r.img));
  VkMemoryRequirements mr; vkGetImageMemoryRequirements(dev,r.img,&mr);
  VkMemoryAllocateInfo mai{}; mai.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO; mai.allocationSize=mr.size; mai.memoryTypeIndex=find_mem(pd,mr.memoryTypeBits,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,0);
  VKCHECK(vkAllocateMemory(dev,&mai,nullptr,&r.m)); VKCHECK(vkBindImageMemory(dev,r.img,r.m,0));
  VkImageViewCreateInfo vi{}; vi.sType=VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO; vi.image=r.img; vi.viewType=VK_IMAGE_VIEW_TYPE_2D; vi.format=fmt;
  vi.subresourceRange.aspectMask=VK_IMAGE_ASPECT_COLOR_BIT; vi.subresourceRange.baseMipLevel=0; vi.subresourceRange.levelCount=1; vi.subresourceRange.baseArrayLayer=0; vi.subresourceRange.layerCount=1;
  VKCHECK(vkCreateImageView(dev,&vi,nullptr,&r.view)); return r;
}
static void copy_buf_to_img(VkCommandBuffer cmd, const Buf& s, Img& d){
  VkBufferImageCopy r{}; r.imageSubresource.aspectMask=VK_IMAGE_ASPECT_COLOR_BIT; r.imageSubresource.layerCount=1; r.imageExtent.width=d.w; r.imageExtent.height=d.h; r.imageExtent.depth=1;
  vkCmdCopyBufferToImage(cmd,s.b,d.img,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,1,&r);
}
static void copy_img_to_buf(VkCommandBuffer cmd, Img& s, Buf& d){
  VkBufferImageCopy r{}; r.imageSubresource.aspectMask=VK_IMAGE_ASPECT_COLOR_BIT; r.imageSubresource.layerCount=1; r.imageExtent.width=s.w; r.imageExtent.height=s.h; r.imageExtent.depth=1;
  vkCmdCopyImageToBuffer(cmd,s.img,VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,d.b,1,&r);
}
static void clear_img(VkCommandBuffer cmd, Img& im, float a, float b, float c, float d){
  VkClearColorValue col{}; col.float32[0]=a; col.float32[1]=b; col.float32[2]=c; col.float32[3]=d;
  VkImageSubresourceRange r{VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1};
  vkCmdClearColorImage(cmd,im.img,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,&col,1,&r);
}
static void img_barrier(VkCommandBuffer cmd, Img& im, VkImageLayout oldL, VkImageLayout newL, VkAccessFlags srcA, VkAccessFlags dstA, VkPipelineStageFlags srcS, VkPipelineStageFlags dstS){
  VkImageMemoryBarrier b{}; b.sType=VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER; b.oldLayout=oldL; b.newLayout=newL; b.srcQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED; b.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;
  b.image=im.img; b.subresourceRange.aspectMask=VK_IMAGE_ASPECT_COLOR_BIT; b.subresourceRange.levelCount=1; b.subresourceRange.layerCount=1; b.srcAccessMask=srcA; b.dstAccessMask=dstA;
  vkCmdPipelineBarrier(cmd,srcS,dstS,0,0,nullptr,0,nullptr,1,&b);
}
static void mem_barrier(VkCommandBuffer cmd, VkAccessFlags srcA, VkAccessFlags dstA, VkPipelineStageFlags srcS, VkPipelineStageFlags dstS){
  VkMemoryBarrier b{}; b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER; b.srcAccessMask=srcA; b.dstAccessMask=dstA;
  vkCmdPipelineBarrier(cmd,srcS,dstS,0,1,&b,0,nullptr,0,nullptr);
}

struct SetWriter {
  VkDescriptorSet set=0; std::vector<VkDescriptorImageInfo> ii; std::vector<VkDescriptorBufferInfo> bi; std::vector<VkWriteDescriptorSet> ws;
  SetWriter(){ ii.reserve(32); bi.reserve(16); ws.reserve(24); }
  void img(uint32_t bind, VkImageView v, VkImageLayout l){ VkDescriptorImageInfo d{}; d.imageView=v; d.imageLayout=l; ii.push_back(d); VkWriteDescriptorSet w{}; w.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; w.dstSet=set; w.dstBinding=bind; w.descriptorCount=1; w.descriptorType=VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE; w.pImageInfo=&ii.back(); ws.push_back(w); }
  void simg(uint32_t bind, VkImageView v){ VkDescriptorImageInfo d{}; d.imageView=v; d.imageLayout=VK_IMAGE_LAYOUT_GENERAL; ii.push_back(d); VkWriteDescriptorSet w{}; w.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; w.dstSet=set; w.dstBinding=bind; w.descriptorCount=1; w.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_IMAGE; w.pImageInfo=&ii.back(); ws.push_back(w); }
  void buf(uint32_t bind, VkBuffer b, VkDeviceSize size, VkDescriptorType t){ VkDescriptorBufferInfo d{}; d.buffer=b; d.offset=0; d.range=size; bi.push_back(d); VkWriteDescriptorSet w{}; w.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; w.dstSet=set; w.dstBinding=bind; w.descriptorCount=1; w.descriptorType=t; w.pBufferInfo=&bi.back(); ws.push_back(w); }
  void commit(VkDevice dev){ if(!ws.empty()) vkUpdateDescriptorSets(dev,(uint32_t)ws.size(),ws.data(),0,nullptr); }
};

#define IMG_W 960
#define IMG_H 540
#define OW 1920
#define OH 1080
#define SCRATCH_SIZE 25030656u
#define NPU_OUT_BASE 16687104u
#define PAD_STRIDE 15392u

// ===================== NPU part (init + grouped frame) =====================
struct npu_t {
    ctx_t C;
    opts_t o;
    int H = 0, W = 0, H2 = 0, W2 = 0;
    std::vector<int8_t> x0, out;
    double t_init = 0;
    bool fg = false;
};

static int npu_init(npu_t &N, int H, int W, const char *w_path) {
    N.H = H; N.W = W; N.H2 = H / 2; N.W2 = W / 2;
    std::vector<conv_t> convs;
    if (!load_weights_file(w_path, convs)) return 1;
    if (convs.size() != 15) { fprintf(stderr, "expected 15 convs, got %zu\n", convs.size()); return 1; }
    load_libs(); bind_api();
    N.C = ctx_t();
    midaDeviceConfig devcfg; memset(&devcfg, 0, sizeof devcfg);
    int rc = A->device_get(&N.C.dev, 0, &devcfg);
    if (rc || !N.C.dev) { fprintf(stderr, "midaDeviceGet -> %d\n", rc); return 2; }
    rc = A->xcreate(&N.C.xh, N.C.dev);
    if (rc || !N.C.xh) { fprintf(stderr, "xnnlCreate -> %d\n", rc); return 2; }
    midaStreamConfig scfg; memset(&scfg, 0, sizeof scfg); scfg.type = 1;
    rc = A->stream_create(&N.C.stream, N.C.dev, &scfg);
    if (rc || !N.C.stream) { fprintf(stderr, "midaStreamCreate -> %d\n", rc); return 2; }
    N.C.l2b = 0x100000;
    int H2 = N.H2, W2 = N.W2;
    int inH[15] = {H, H, H, H, H, H2, H2, H2, H2, H2, H2, H2, H2, H2, H2};
    int inW[15] = {W, W, W, W, W, W2, W2, W2, W2, W2, W2, W2, W2, W2, W2};
    opts_t &o = N.o; o = opts_t(); o.H = H; o.W = W; o.p.resize(15);
    for (int i = 0; i < 15; i++) {
        o.p[i].cv = convs[i];
        if (init_plan(N.C, o.p[i], inH[i], inW[i])) return 3;
    }
    for (int i = 0; i < 15; i++) if (buf_alloc(N.C.dev, &o.p[i].out_buf, o.p[i].out_size, (o.p[i].cv.name + "_out").c_str())) return 3;
    for (int i : {0, 5, 6, 9, 10, 13, 14}) {
        plan_t &pl = o.p[i]; pl.own_in = true;
        if (buf_alloc(N.C.dev, &pl.in_buf, pl.in_size, (pl.cv.name + "_in").c_str())) return 3;
    }
    if (buf_alloc(N.C.dev, &o.r_buf, (uint64_t)H * W * 16, "r")) return 3;
    if (buf_alloc(N.C.dev, &o.e0lo_buf, (uint64_t)H2 * W2 * 16, "e0lo")) return 3;
    if (buf_alloc(N.C.dev, &o.e0hi_buf, (uint64_t)H2 * W2 * 16, "e0hi")) return 3;
    for (int i : {5, 9}) {
        plan_t &pl = o.p[i];
        if (A->mem_cache_start) A->mem_cache_start(pl.in_buf.mem);
        memset(pl.in_buf.cpu, 0, pl.in_size);
        if (A->mem_cache_end) A->mem_cache_end(pl.in_buf.mem);
    }
    for (int i = 0; i < 15; i++) {
        plan_t &pl = o.p[i];
        void *src_va = nullptr;
        if (pl.own_in) src_va = (void *)pl.in_buf.va;
        else {
            int srcidx = -1;
            if (i == 1) srcidx = 0;
            else if (i == 2) srcidx = 1;
            else if (i == 3 || i == 4) src_va = (void *)o.r_buf.va;
            else if (i == 7 || i == 8) srcidx = 6;
            else if (i == 11 || i == 12) srcidx = 10;
            if (srcidx >= 0) src_va = (void *)o.p[srcidx].out_buf.va;
        }
        pl.in_va = src_va;
        if (!pl.in_va) { fprintf(stderr, "in_va null for %d\n", i); return 3; }
    }
    double t_init0 = now_ms();
    const std::vector<std::vector<int>> gidx = {{0, 1}, {2}, {3, 4}, {5}, {6}, {7, 8}, {9}, {10}, {11, 12}, {13, 14}};
    o.g.resize(gidx.size());
    for (size_t gi = 0; gi < gidx.size(); gi++) {
        grp_t &g = o.g[gi]; g.idx = gidx[gi];
        int r = A->sub_create(&g.sub, N.C.dev, nullptr);
        if (r || !g.sub) { fprintf(stderr, "sub_create group %zu -> %d\n", gi, r); return 4; }
        for (int li : g.idx) {
            plan_t &pl = o.p[li];
            r = A->conv_create(N.C.xh, g.sub, (uint32_t)N.C.l2b, pl.cd, pl.di, pl.in_va, pl.dw, (void *)pl.w_buf.va,
                               pl.epl, (void *)pl.sdp_buf.va, pl.dout, (void *)pl.out_buf.va);
            if (r) { fprintf(stderr, "conv_create %s -> %d\n", pl.cv.name.c_str(), r); return 4; }
        }
        midaSubgraphExecParams eparams; memset(&eparams, 0, sizeof eparams);
        r = A->sub_instantiate(&g.exec, g.sub, &eparams);
        if (r || !g.exec) { fprintf(stderr, "instantiate group %zu -> %d\n", gi, r); return 4; }
    }
    N.t_init = now_ms() - t_init0;
    N.x0.resize((size_t)H * W * 16);
    N.out.resize((size_t)H * W * 16);
    return 0;
}

static void npu_frame(npu_t &N, double &t_launch, double &t_glue) {
    t_launch = 0; t_glue = 0;
    if (N.fg) {
        double run_ms = 0;
        int r = xfg2_run(N.x0.data(), N.out.data(), &run_ms);
        if (r) fprintf(stderr, "xfg2_run -> %d\n", r);
        t_launch = run_ms;
        return;
    }
    opts_t &o = N.o; ctx_t &C = N.C;
    int H = N.H, W = N.W, H2 = N.H2, W2 = N.W2;
    plan_t *P = o.p.data();
    int8_t *out = N.out.data();
    auto rung = [&](int gi) -> int {
        double s = now_ms();
        int r = launch_exec(o.g[gi].exec, C);
        t_launch += now_ms() - s;
        if (r) { fprintf(stderr, "launch group %d -> %d\n", gi, r); return -1; }
        return 0;
    };
    auto gl = [&](int idx) { if (A->mem_cache_start) A->mem_cache_start(P[idx].out_buf.mem); };
    auto gl_end = [&](buf_t &b) { if (A->mem_cache_end) A->mem_cache_end(b.mem); };
    auto gl_start = [&](buf_t &b) { if (A->mem_cache_start) A->mem_cache_start(b.mem); };
    {
        double s = now_ms();
        gl_start(P[0].in_buf); memcpy(P[0].in_buf.cpu, N.x0.data(), N.x0.size()); gl_end(P[0].in_buf);
        t_glue += now_ms() - s;
    }
    rung(0);
    {
        double s = now_ms(); gl(1);
        relu_p((int8_t *)P[1].out_buf.cpu, (size_t)H * W * 32);
        gl_end(P[1].out_buf); t_glue += now_ms() - s;
    }
    rung(1);
    {
        double s = now_ms(); gl(2); gl_start(o.r_buf);
        add_2a_b_p((const int8_t *)P[2].out_buf.cpu, (const int8_t *)P[0].in_buf.cpu, (int8_t *)o.r_buf.cpu, (size_t)H * W * 16);
        gl_end(o.r_buf); t_glue += now_ms() - s;
    }
    rung(2);
    {
        double s = now_ms(); gl(3);
        copy_padded_in(P[5].in_buf, H2, W2, P[5].Hp, P[5].Wp, 16, (const int8_t *)P[3].out_buf.cpu);
        t_glue += now_ms() - s;
    }
    rung(3);
    {
        double s = now_ms(); gl(4); gl(5); gl_start(P[6].in_buf);
        concat_nhwc_p((const int8_t *)P[5].out_buf.cpu, 16, (const int8_t *)P[4].out_buf.cpu, 16, H2, W2, (int8_t *)P[6].in_buf.cpu);
        gl_end(P[6].in_buf); t_glue += now_ms() - s;
    }
    rung(4);
    {
        double s = now_ms(); gl(6);
        relu_p((int8_t *)P[6].out_buf.cpu, (size_t)H2 * W2 * 64);
        gl_end(P[6].out_buf); t_glue += now_ms() - s;
    }
    rung(5);
    {
        double s = now_ms(); gl(7); gl(8);
        gl_start(o.e0lo_buf);
        add_2a_b_p((const int8_t *)P[7].out_buf.cpu, (const int8_t *)P[3].out_buf.cpu, (int8_t *)o.e0lo_buf.cpu, (size_t)H2 * W2 * 16);
        gl_end(o.e0lo_buf);
        gl_start(o.e0hi_buf);
        add_2a_b_p((const int8_t *)P[8].out_buf.cpu, (const int8_t *)P[4].out_buf.cpu, (int8_t *)o.e0hi_buf.cpu, (size_t)H2 * W2 * 16);
        gl_end(o.e0hi_buf);
        copy_padded_in(P[9].in_buf, H2, W2, P[9].Hp, P[9].Wp, 16, (const int8_t *)o.e0lo_buf.cpu);
        t_glue += now_ms() - s;
    }
    rung(6);
    {
        double s = now_ms(); gl(9); gl_start(P[10].in_buf);
        concat_nhwc_p((const int8_t *)P[9].out_buf.cpu, 16, (const int8_t *)o.e0hi_buf.cpu, 16, H2, W2, (int8_t *)P[10].in_buf.cpu);
        gl_end(P[10].in_buf); t_glue += now_ms() - s;
    }
    rung(7);
    {
        double s = now_ms(); gl(10);
        relu_p((int8_t *)P[10].out_buf.cpu, (size_t)H2 * W2 * 64);
        gl_end(P[10].out_buf); t_glue += now_ms() - s;
    }
    rung(8);
    {
        double s = now_ms(); gl(11); gl(12);
        gl_start(P[13].in_buf);
        add_clamp_p((const int8_t *)P[11].out_buf.cpu, (const int8_t *)o.e0lo_buf.cpu, (int8_t *)P[13].in_buf.cpu, (size_t)H2 * W2 * 16);
        gl_end(P[13].in_buf);
        gl_start(P[14].in_buf);
        add_a2b_clamp_p((const int8_t *)P[12].out_buf.cpu, (const int8_t *)o.e0hi_buf.cpu, (int8_t *)P[14].in_buf.cpu, (size_t)H2 * W2 * 16);
        gl_end(P[14].in_buf);
        t_glue += now_ms() - s;
    }
    rung(9);
    {
        double s = now_ms(); gl(13); gl(14);
        const int8_t *L = (const int8_t *)P[13].out_buf.cpu;
        const int8_t *U = (const int8_t *)P[14].out_buf.cpu;
#pragma omp parallel for schedule(static)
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
}

// ===================== Vulkan part: pre (0000) + post (0009/0013) =====================
static long long sum_i8(const std::vector<int8_t> &v) {
    long long s = 0;
    const int8_t *p = v.data();
    const long n = (long)v.size();
#pragma omp parallel for schedule(static) reduction(+:s)
    for (long i = 0; i < n; i++) s += (long long)p[i];
    return s;
}

static void usage_fl() {
    fprintf(stderr, "usage: fsr412_lite_frameloop --data <spv dir> --weights w.bin --in in.rgba16f --out dir [--frames N] [--zero-pre]\n");
    exit(1);
}

int main(int argc, char **argv) {
    double t0 = now_ms();
    std::string data, wpath = "lite_weights.bin", inpath, outdir, fgplan;
    int frames = 1; bool zero_pre = false; bool async_mode = false;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--data" && i + 1 < argc) data = argv[++i];
        else if (a == "--weights" && i + 1 < argc) wpath = argv[++i];
        else if (a == "--in" && i + 1 < argc) inpath = argv[++i];
        else if (a == "--out" && i + 1 < argc) outdir = argv[++i];
        else if (a == "--frames" && i + 1 < argc) frames = atoi(argv[++i]);
        else if (a == "--fg-plan" && i + 1 < argc) fgplan = argv[++i];
        else if (a == "--zero-pre") zero_pre = true;
        else if (a == "--async") async_mode = true;
        else usage_fl();
    }
    if (data.empty() || inpath.empty() || outdir.empty() || frames < 1) usage_fl();
    if (async_mode && fgplan.empty()) { fprintf(stderr, "--async requires --fg-plan\n"); return 1; }

    // NPU init
    npu_t N;
    if (!fgplan.empty()) {
        N.fg = true; N.H = IMG_H; N.W = IMG_W; N.H2 = IMG_H / 2; N.W2 = IMG_W / 2;
        N.x0.resize((size_t)IMG_H * IMG_W * 16);
        N.out.resize((size_t)IMG_H * IMG_W * 16);
        if (xfg2_init(fgplan.c_str())) { fprintf(stderr, "xfg2_init failed\n"); return 2; }
        N.t_init = xfg2_init_ms();
        printf("npu init: %.1f ms (full-graph fg2 plan %s)\n", N.t_init, fgplan.c_str());
        if (async_mode) {
            double i0 = now_ms();
            if (xfg2_init_slot(1, fgplan.c_str())) { fprintf(stderr, "xfg2_init_slot(1) failed\n"); return 2; }
            printf("npu init slot1: %.1f ms (second runtime instance for double-arena zero-copy)\n", now_ms() - i0);
        }
    } else {
        if (npu_init(N, IMG_H, IMG_W, wpath.c_str())) { fprintf(stderr, "npu_init failed\n"); return 2; }
        printf("npu init: %.1f ms (15 convs / %zu groups)\n", N.t_init, N.o.g.size());
    }

    // ---- Vulkan init (from lite_harness)
    VkApplicationInfo ai{}; ai.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO; ai.pApplicationName = "fsr412_lite_frameloop"; ai.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{}; ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO; ici.pApplicationInfo = &ai;
    VkInstance inst; VKCHECK(vkCreateInstance(&ici, nullptr, &inst));
    uint32_t npd = 0; vkEnumeratePhysicalDevices(inst, &npd, nullptr); if (!npd) { fprintf(stderr, "no GPU\n"); return 1; }
    VkPhysicalDevice pds[8]; if (npd > 8) npd = 8; VKCHECK(vkEnumeratePhysicalDevices(inst, &npd, pds)); VkPhysicalDevice pd = pds[0];
    VkPhysicalDeviceProperties props; vkGetPhysicalDeviceProperties(pd, &props);
    fprintf(stderr, "GPU: %s api=%u.%u.%u\n", props.deviceName, VK_VERSION_MAJOR(props.apiVersion), VK_VERSION_MINOR(props.apiVersion), VK_VERSION_PATCH(props.apiVersion));
    VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR der{}; der.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR;
    VkPhysicalDeviceVulkan13Features f13{}; f13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES; f13.pNext = &der;
    VkPhysicalDeviceVulkan12Features f12{}; f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES; f12.pNext = &f13;
    VkPhysicalDeviceFeatures2 f2{}; f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2; f2.pNext = &f12;
    vkGetPhysicalDeviceFeatures2(pd, &f2);
    fprintf(stderr, "features: f16=%d int8=%d sb8=%d intdot=%d quads=%d linear=%d writeNoFmt=%d\n", f12.shaderFloat16, f12.shaderInt8, f12.storageBuffer8BitAccess, f13.shaderIntegerDotProduct, der.computeDerivativeGroupQuads, der.computeDerivativeGroupLinear, f2.features.shaderStorageImageWriteWithoutFormat);
    if (!f12.shaderFloat16 || !f13.shaderIntegerDotProduct || !der.computeDerivativeGroupLinear || !f2.features.shaderStorageImageWriteWithoutFormat) { fprintf(stderr, "missing required features\n"); return 1; }
    f12.shaderFloat16 = VK_TRUE; f12.shaderInt8 = VK_TRUE; f12.storageBuffer8BitAccess = VK_TRUE; f12.uniformAndStorageBuffer8BitAccess = VK_TRUE;
    f13.shaderIntegerDotProduct = VK_TRUE; der.computeDerivativeGroupLinear = VK_TRUE; f2.features.shaderStorageImageWriteWithoutFormat = VK_TRUE;
    // Device extensions: compute derivatives + external memory (dmabuf) for zero-copy arena import.
    std::vector<const char *> extv;
    extv.push_back("VK_KHR_compute_shader_derivatives");
    bool has_dmabuf = false;
    {
        const char *want[] = {"VK_KHR_external_memory", "VK_KHR_external_memory_fd", "VK_EXT_external_memory_dma_buf"};
        uint32_t ne = 0; vkEnumerateDeviceExtensionProperties(pd, nullptr, &ne, nullptr);
        std::vector<VkExtensionProperties> eps(ne);
        vkEnumerateDeviceExtensionProperties(pd, nullptr, &ne, eps.data());
        for (int w = 0; w < 3; w++)
            for (auto &e : eps)
                if (!strcmp(e.extensionName, want[w])) {
                    extv.push_back(want[w]);
                    if (w == 2) has_dmabuf = true;
                    break;
                }
    }
    if (!has_dmabuf) { fprintf(stderr, "missing VK_EXT_external_memory_dma_buf (zero-copy not supported)\n"); return 1; }
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{}; qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    uint32_t nqf = 0; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, nullptr); std::vector<VkQueueFamilyProperties> qfs(nqf); vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, qfs.data());
    uint32_t qf = 0; bool found = false; for (uint32_t i = 0; i < nqf; i++) { if ((qfs[i].queueFlags & (VK_QUEUE_COMPUTE_BIT | VK_QUEUE_GRAPHICS_BIT)) == (VK_QUEUE_COMPUTE_BIT | VK_QUEUE_GRAPHICS_BIT)) { qf = i; found = true; break; } }
    if (!found) for (uint32_t i = 0; i < nqf; i++) { if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qf = i; found = true; break; } }
    if (!found) { fprintf(stderr, "no compute queue\n"); return 1; }
    qci.queueFamilyIndex = qf; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{}; dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO; dci.pNext = &f2; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci; dci.enabledExtensionCount = (uint32_t)extv.size(); dci.ppEnabledExtensionNames = extv.data();
    VkDevice dev; VkResult dr = vkCreateDevice(pd, &dci, nullptr, &dev); if (dr) { fprintf(stderr, "vkCreateDevice failed %d\n", (int)dr); return 1; }
    VkQueue q; vkGetDeviceQueue(dev, qf, 0, &q);
    VkCommandPoolCreateInfo cpci{}; cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO; cpci.queueFamilyIndex = qf; cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool pool; VKCHECK(vkCreateCommandPool(dev, &cpci, nullptr, &pool));
    VkCommandBuffer cmds[2]; VkCommandBufferAllocateInfo cbai{}; cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO; cbai.commandPool = pool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 2; VKCHECK(vkAllocateCommandBuffers(dev, &cbai, cmds));
    VkCommandBuffer cmd = cmds[0], xcmd = cmds[1];
    VkFenceCreateInfo fci{}; fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO; VkFence fence; VKCHECK(vkCreateFence(dev, &fci, nullptr, &fence));
    VkFence xfence; VKCHECK(vkCreateFence(dev, &fci, nullptr, &xfence));
    auto submit_wait = [&]() {
        VkSubmitInfo si{}; si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO; si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
        VKCHECK(vkQueueSubmit(q, 1, &si, fence)); VKCHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, ~0ull)); VKCHECK(vkResetFences(dev, 1, &fence));
    };

    // ---- resources
    Img vcol = create_img(pd, dev, VK_FORMAT_R16G16B16A16_SFLOAT, IMG_W, IMG_H, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
    Img vmv = create_img(pd, dev, VK_FORMAT_R16G16_SFLOAT, IMG_W, IMG_H, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    Img vdep = create_img(pd, dev, VK_FORMAT_R32_SFLOAT, IMG_W, IMG_H, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    Img hist = create_img(pd, dev, VK_FORMAT_R16G16B16A16_SFLOAT, OW, OH, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
    Img reproj[2];
    for (int i = 0; i < 2; i++)
        reproj[i] = create_img(pd, dev, VK_FORMAT_R16G16B16A16_SFLOAT, OW, OH, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
    Img recur = create_img(pd, dev, VK_FORMAT_R32G32B32A32_SFLOAT, OW, OH, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
    Img exposure = create_img(pd, dev, VK_FORMAT_R32_SFLOAT, 2, 1, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
    Img outimg = create_img(pd, dev, VK_FORMAT_R16G16B16A16_SFLOAT, OW, OH, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
    Buf scratch[2];
    for (int i = 0; i < 2; i++)
        scratch[i] = create_buf(pd, dev, SCRATCH_SIZE, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false);
    Buf weights = create_buf(pd, dev, 27392, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false);
    Buf ubo = create_buf(pd, dev, sizeof(L4OptConsts), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
    auto mk_stg = [&](VkDeviceSize n, VkBufferUsageFlags u) { return create_buf(pd, dev, n, u, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0, true); };
    const VkDeviceSize X0_REGION = (VkDeviceSize)PAD_STRIDE * (IMG_H + 2); // padded 962x542x16 region (prepass output at scratch+0)
    auto mk_rd = [&](VkDeviceSize n, VkBufferUsageFlags u) { return create_buf(pd, dev, n, u, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true); };
    Buf stg_vcol = mk_stg((VkDeviceSize)IMG_W * IMG_H * 8, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    Buf stg_vmv = mk_stg((VkDeviceSize)IMG_W * IMG_H * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    Buf stg_vdep = mk_stg((VkDeviceSize)IMG_W * IMG_H * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    Buf stg_w = mk_stg(27392, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    Buf stg_npu = mk_stg(X0_REGION, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    memset(stg_npu.map, 0, (size_t)X0_REGION);   // keep pad rows/cols zeroed for direct row packing
    Buf stg_scr = mk_rd(X0_REGION, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    Buf stg_reproj = mk_rd((VkDeviceSize)OW * OH * 8, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    Buf stg_out = mk_rd((VkDeviceSize)OW * OH * 8, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    auto invalidate = [&](Buf &b) { VkMappedMemoryRange r{}; r.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE; r.memory = b.m; r.offset = 0; r.size = VK_WHOLE_SIZE; vkInvalidateMappedMemoryRanges(dev, 1, &r); };

    VkSamplerCreateInfo sci{}; sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO; sci.magFilter = VK_FILTER_LINEAR; sci.minFilter = VK_FILTER_LINEAR; sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST; sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE; sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE; sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE; sci.maxLod = VK_LOD_CLAMP_NONE;
    VkSampler sampler; VKCHECK(vkCreateSampler(dev, &sci, nullptr, &sampler));
    struct BindDef { uint32_t b; VkDescriptorType t; };
    BindDef b1[] = {{0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE}, {1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE}, {2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE}, {3, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE}, {4, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE}, {17, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE}, {21, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, {131, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE}, {141, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, {257, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER}, {320, VK_DESCRIPTOR_TYPE_SAMPLER}};
    BindDef b10[] = {{3, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE}, {9, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE}, {17, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE}, {129, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE}, {130, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE}, {134, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE}, {141, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, {257, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER}, {320, VK_DESCRIPTOR_TYPE_SAMPLER}};
    auto make_dsl = [&](BindDef *bs, int n) {
        std::vector<VkDescriptorSetLayoutBinding> vb;
        for (int i = 0; i < n; i++) { VkDescriptorSetLayoutBinding b{}; b.binding = bs[i].b; b.descriptorType = bs[i].t; b.descriptorCount = 1; b.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT; if (bs[i].t == VK_DESCRIPTOR_TYPE_SAMPLER) b.pImmutableSamplers = &sampler; vb.push_back(b); }
        VkDescriptorSetLayoutCreateInfo ci{}; ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO; ci.bindingCount = (uint32_t)vb.size(); ci.pBindings = vb.data();
        VkDescriptorSetLayout l; VKCHECK(vkCreateDescriptorSetLayout(dev, &ci, nullptr, &l)); return l;
    };
    VkDescriptorSetLayout dsl1 = make_dsl(b1, sizeof(b1) / sizeof(b1[0]));
    VkDescriptorSetLayout dsl10 = make_dsl(b10, sizeof(b10) / sizeof(b10[0]));
    auto make_pl = [&](VkDescriptorSetLayout l) { VkPipelineLayoutCreateInfo ci{}; ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO; ci.setLayoutCount = 1; ci.pSetLayouts = &l; VkPipelineLayout pl; VKCHECK(vkCreatePipelineLayout(dev, &ci, nullptr, &pl)); return pl; };
    VkPipelineLayout pl1 = make_pl(dsl1), pl10 = make_pl(dsl10);
    auto load_pipe = [&](const std::string &fname, const char *entry, VkPipelineLayout pl) {
        std::vector<uint8_t> code = read_file(fname);
        VkShaderModuleCreateInfo ci{}; ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO; ci.codeSize = code.size(); ci.pCode = (const uint32_t *)code.data();
        VkShaderModule m; VKCHECK(vkCreateShaderModule(dev, &ci, nullptr, &m));
        VkComputePipelineCreateInfo pi{}; pi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO; pi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO; pi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; pi.stage.module = m; pi.stage.pName = entry; pi.layout = pl;
        VkPipeline p; VKCHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &pi, nullptr, &p)); vkDestroyShaderModule(dev, m, nullptr); return p;
    };
    VkPipeline pipe_pre = load_pipe(data + "/0000.spv", "fsr4_model_v07_fp8_no_scale_prepass", pl1);
    VkPipeline pipe_k1 = load_pipe(data + "/0009.spv", "fsr4_model_v07_fp8_no_scale_postpass", pl10);
    VkPipeline pipe_k2 = load_pipe(data + "/0013.spv", "fsr4_model_v07_fp8_no_scale_postpass", pl10);

    VkDescriptorPoolSize psizes[] = {{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 32}, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 16}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 16}, {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 8}, {VK_DESCRIPTOR_TYPE_SAMPLER, 8}};
    VkDescriptorPoolCreateInfo dpci{}; dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO; dpci.maxSets = 8; dpci.poolSizeCount = 5; dpci.pPoolSizes = psizes;
    VkDescriptorPool dpool; VKCHECK(vkCreateDescriptorPool(dev, &dpci, nullptr, &dpool));
    VkDescriptorSetAllocateInfo dsai{}; dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO; dsai.descriptorPool = dpool; dsai.descriptorSetCount = 1;
    VkDescriptorSet dpre[2], dpost[2];
    for (int i = 0; i < 2; i++) {
        dsai.pSetLayouts = &dsl1; VKCHECK(vkAllocateDescriptorSets(dev, &dsai, &dpre[i]));
        dsai.pSetLayouts = &dsl10; VKCHECK(vkAllocateDescriptorSets(dev, &dsai, &dpost[i]));
    }

    // UBO
    L4OptConsts k{}; memset(&k, 0, sizeof(k));
    k.inv_size[0] = 1.0f / OW; k.inv_size[1] = 1.0f / OH; k.scale[0] = (float)OW / IMG_W; k.scale[1] = (float)OH / IMG_H; k.inv_scale[0] = 1.0f / k.scale[0]; k.inv_scale[1] = 1.0f / k.scale[1];
    k.tex_size[0] = (float)OW; k.tex_size[1] = (float)OH; k.max_render_size[0] = (float)IMG_W; k.max_render_size[1] = (float)IMG_H; k.mv_scale[0] = 1.0f / IMG_W; k.mv_scale[1] = 1.0f / IMG_H;
    k.width = OW; k.height = OH; k.reset = 1; k.width_lr = IMG_W; k.height_lr = IMG_H; k.pre_exposure = 1.0f; k.previous_pre_exposure = 1.0f; k.rcas_enabled = 0; k.rcas_sharpness = 0.0f;
    memcpy(ubo.map, &k, sizeof(k));

    // descriptor writes (constant across frames: image layouts are fixed in barriers); 2 sets per pass for double buffering
    for (int s = 0; s < 2; s++) {
        SetWriter sw; sw.set = dpre[s];
        sw.img(0, hist.view, VK_IMAGE_LAYOUT_GENERAL);
        sw.img(1, vmv.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        sw.img(2, vdep.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        sw.img(3, vcol.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        sw.img(4, recur.view, VK_IMAGE_LAYOUT_GENERAL);
        sw.img(17, exposure.view, VK_IMAGE_LAYOUT_GENERAL);
        sw.buf(21, weights.b, weights.size, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        sw.simg(131, reproj[s].view);
        sw.buf(141, scratch[s].b, scratch[s].size, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        sw.buf(257, ubo.b, sizeof(L4OptConsts), VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
        sw.commit(dev);
    }
    for (int s = 0; s < 2; s++) {
        SetWriter sw; sw.set = dpost[s];
        sw.img(3, vcol.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        sw.img(9, reproj[s].view, VK_IMAGE_LAYOUT_GENERAL);
        sw.img(17, exposure.view, VK_IMAGE_LAYOUT_GENERAL);
        sw.simg(129, hist.view); sw.simg(130, outimg.view); sw.simg(134, recur.view);
        sw.buf(141, scratch[s].b, scratch[s].size, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        sw.buf(257, ubo.b, sizeof(L4OptConsts), VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
        sw.commit(dev);
    }

    const uint8_t *vcol_data = nullptr; std::vector<uint8_t> in_img = read_file(inpath);
    if (in_img.size() != (size_t)IMG_W * IMG_H * 8) { fprintf(stderr, "input size %zu != %d\n", in_img.size(), IMG_W * IMG_H * 8); return 11; }
    {
        std::vector<uint8_t> wdata = read_file(data + "/weights.bin");
        if (wdata.size() != 27392) { fprintf(stderr, "weights size %zu\n", wdata.size()); return 11; }
        memcpy(stg_w.map, wdata.data(), wdata.size());
        memset(stg_vcol.map, 0, stg_vcol.size); memcpy(stg_vcol.map, in_img.data(), in_img.size());
        memset(stg_vmv.map, 0, stg_vmv.size);
        float *dp = (float *)stg_vdep.map; for (int i = 0; i < IMG_W * IMG_H; i++) dp[i] = 0.5f;
        VkCommandBufferBeginInfo b{}; b.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO; b.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VKCHECK(vkBeginCommandBuffer(cmd, &b));
        VkBufferCopy wc{}; wc.size = 27392; vkCmdCopyBuffer(cmd, stg_w.b, weights.b, 1, &wc);
        mem_barrier(cmd, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        VKCHECK(vkEndCommandBuffer(cmd)); submit_wait();
    }

    // ---- zero-copy: import BOTH NPU arena dmabufs (double-buffered arenas for the async pipeline) ----
    // One runtime instance per arena slot lets GPU pre(i+1) write arena[1-s] while NPU i runs on
    // arena[s], so the copy-in is fully hidden under NPU execution and the copy-out runs inside
    // post(i) under NPU i+1. Only the NPU sync + launch remains on the critical path.
    VkBuffer arena_buf[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkDeviceMemory arena_mem_dev[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    uint64_t zc_arena_bytes[2] = {0, 0}, zc_in_off[2] = {0, 0}, zc_in_bytes[2] = {0, 0}, zc_out_off[2] = {0, 0}, zc_out_bytes[2] = {0, 0};
    if (async_mode) {
        auto pfnFdProps = (PFN_vkGetMemoryFdPropertiesKHR)vkGetDeviceProcAddr(dev, "vkGetMemoryFdPropertiesKHR");
        if (!pfnFdProps) { fprintf(stderr, "zc: vkGetMemoryFdPropertiesKHR missing\n"); return 8; }
        VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd, &mp);
        for (int sl = 0; sl < (async_mode ? 2 : 1); sl++) {
            void *amem = nullptr; int afd = -1;
            uint32_t zc_H = 0, zc_H0 = 0, zc_W = 0;
            int gr = xfg2_get_arena_slot(sl, &amem, &afd, &zc_arena_bytes[sl], &zc_in_off[sl], &zc_in_bytes[sl], &zc_out_off[sl], &zc_out_bytes[sl], &zc_H, &zc_H0, &zc_W);
            if (gr) { fprintf(stderr, "xfg2_get_arena_slot(%d) -> %d (zero-copy unavailable)\n", sl, gr); return 8; }
            if (zc_H != IMG_H || zc_W != IMG_W) { fprintf(stderr, "zc: plan H/W %u/%u != %u/%u\n", zc_H, zc_W, IMG_H, IMG_W); return 8; }
            if (zc_H0 != zc_H) { fprintf(stderr, "zc: H0 %u != H %u (tail rows unsupported)\n", zc_H0, zc_H); return 8; }
            if ((zc_in_off[sl] & 3) || (zc_out_off[sl] & 3) || (zc_in_bytes[sl] & 3) || (zc_out_bytes[sl] & 3)) { fprintf(stderr, "zc: unaligned tensor offset/size\n"); return 8; }
            if (zc_in_bytes[sl] < (uint64_t)IMG_H * IMG_W * 16 || zc_out_bytes[sl] < (uint64_t)IMG_H * IMG_W * 16) { fprintf(stderr, "zc: tensor smaller than frame\n"); return 8; }
            if (zc_in_off[sl] + zc_in_bytes[sl] > zc_arena_bytes[sl] || zc_out_off[sl] + zc_out_bytes[sl] > zc_arena_bytes[sl]) { fprintf(stderr, "zc: tensor out of arena\n"); return 8; }
            VkExternalMemoryBufferCreateInfo embci{}; embci.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
            embci.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
            VkBufferCreateInfo bci{}; bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO; bci.pNext = &embci;
            bci.size = zc_arena_bytes[sl]; bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
            bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            VKCHECK(vkCreateBuffer(dev, &bci, nullptr, &arena_buf[sl]));
            VkMemoryRequirements mr{}; vkGetBufferMemoryRequirements(dev, arena_buf[sl], &mr);
            VkMemoryFdPropertiesKHR fdp{}; fdp.sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR;
            VkResult fr = pfnFdProps(dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, afd, &fdp);
            if (fr) { fprintf(stderr, "zc: vkGetMemoryFdPropertiesKHR -> %d\n", (int)fr); return 8; }
            uint32_t bits = mr.memoryTypeBits & fdp.memoryTypeBits, ti = ~0u, tifb = ~0u;
            for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
                if (!(bits & (1u << i))) continue;
                if (tifb == ~0u) tifb = i;
                if (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) { ti = i; break; }
            }
            if (ti == ~0u) ti = tifb;
            if (ti == ~0u) { fprintf(stderr, "zc: no memory type intersection\n"); return 8; }
            bool imported = false; VkResult lastr = VK_SUCCESS;
            for (int ded = 1; ded >= 0 && !imported; ded--) {
                VkImportMemoryFdInfoKHR imp{}; imp.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR;
                imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT; imp.fd = dup(afd);
                VkMemoryDedicatedAllocateInfo dd{}; dd.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO; dd.buffer = arena_buf[sl];
                if (ded) imp.pNext = &dd;
                VkMemoryAllocateInfo mai{}; mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO; mai.pNext = &imp;
                mai.allocationSize = mr.size; mai.memoryTypeIndex = ti;
                lastr = vkAllocateMemory(dev, &mai, nullptr, &arena_mem_dev[sl]);
                if (lastr == VK_SUCCESS) {
                    VKCHECK(vkBindBufferMemory(dev, arena_buf[sl], arena_mem_dev[sl], 0));
                    imported = true;
                    fprintf(stderr, "ZC arena[%d] import OK: arena=%lluB req=%lluB type=%u dedicated=%d in=[%llu,+%llu] out=[%llu,+%llu] fd=%d\n",
                            sl, (unsigned long long)zc_arena_bytes[sl], (unsigned long long)mr.size, ti, ded,
                            (unsigned long long)zc_in_off[sl], (unsigned long long)zc_in_bytes[sl],
                            (unsigned long long)zc_out_off[sl], (unsigned long long)zc_out_bytes[sl], afd);
                }
            }
            if (!imported) { fprintf(stderr, "zc: vkAllocateMemory(import) -> %d\n", (int)lastr); return 8; }
        }
        // Zero the padded NPU-output region of both scratch buffers once: only active rows are
        // copied per frame, so the padding rows/columns stay zero for K1 (was zeroed by stg_npu copy).
        VKCHECK(vkResetCommandBuffer(cmd, 0));
        { VkCommandBufferBeginInfo b{}; b.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO; b.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT; VKCHECK(vkBeginCommandBuffer(cmd, &b)); }
        for (int s = 0; s < 2; s++) vkCmdFillBuffer(cmd, scratch[s].b, NPU_OUT_BASE, X0_REGION, 0);
        VKCHECK(vkEndCommandBuffer(cmd)); submit_wait();
    }

    std::vector<int8_t> scr(SCRATCH_SIZE);
    if (async_mode) {
        // ============ async overlapped pipeline, GPU zero-copy arena (dmabuf) ============
        // Per iteration i (slot s = i&1):
        //   [GPU async] pre(i+1) writes scratch[1-s]     (NPU i reads arena x0 / writes arena out in parallel)
        //   finish NPU i: wait stream_sync only           (no CPU copyout / cache ops)
        //   wait GPU pre(i+1)
        //   [GPU] transfer: scratch[1-s].x0 -> arena x0 (540 rows), arena out(i) -> scratch[s].padded
        //   launch NPU i+1 (no CPU copyin / cache ops)
        //   [GPU async] post(i) reads scratch[s], wait post(i)   (post(i) runs under NPU i+1)
        // Only the GPU transfer (8.29MB + 8.29MB ≈ 1.1ms) is serial between NPU i completion and
        // NPU i+1 launch; CPU copies and mida cache maintenance are gone from the arena entirely.
        struct FStat { double pre = 0, ex = 0, cin = 0, launch = 0, subw = 0, sync = 0, cout = 0, xfer = 0, pack = 0, post = 0, total = 0, npu_run = 0; long long x0sum = 0, outsum = 0; };
        std::vector<FStat> st((size_t)frames);
        std::vector<double> t_launch((size_t)frames, 0.0);
        const bool zc_sums = getenv("ZC_SUMS") && atoi(getenv("ZC_SUMS")) != 0;
        std::vector<VkBufferCopy> xrow((size_t)IMG_H), orow((size_t)IMG_H);
        for (int y = 0; y < (int)IMG_H; y++) {
            xrow[(size_t)y].srcOffset = (VkDeviceSize)PAD_STRIDE * (y + 1u) + 16u;
            xrow[(size_t)y].size = (VkDeviceSize)IMG_W * 16;
            orow[(size_t)y].srcOffset = 0; // set per slot below
            orow[(size_t)y].dstOffset = NPU_OUT_BASE + (VkDeviceSize)PAD_STRIDE * (y + 1u) + 16u;
            orow[(size_t)y].size = (VkDeviceSize)IMG_W * 16;
        }

        auto record_pre = [&](int s, bool last, bool save_x0) {
            VKCHECK(vkResetCommandBuffer(cmd, 0));
            {
                VkCommandBufferBeginInfo b{}; b.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO; b.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                VKCHECK(vkBeginCommandBuffer(cmd, &b));
            }
            VkAccessFlags a_none = 0, a_trw = VK_ACCESS_TRANSFER_WRITE_BIT;
            VkPipelineStageFlags st_top = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, st_tr = VK_PIPELINE_STAGE_TRANSFER_BIT, st_cs = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
            Img *allimgs[] = {&vcol, &vmv, &vdep, &hist, &reproj[s], &recur, &exposure, &outimg};
            for (Img *im : allimgs) img_barrier(cmd, *im, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, a_none, a_trw, st_top, st_tr);
            copy_buf_to_img(cmd, stg_vcol, vcol);
            copy_buf_to_img(cmd, stg_vmv, vmv);
            copy_buf_to_img(cmd, stg_vdep, vdep);
            // Initialize the transient scratch images once (frame 0). In every later
            // frame pre/post write these images before reading them, so repeating the
            // ~83 MB of clears per frame is unnecessary: verified bit-identical output
            // on 3 distinct inputs (repeated golden frame, tablet screenshot, random).
            // Set XNNLFG_FORCE_CLEAR=1 to restore per-frame clearing for debugging.
            static int pre_calls = 0; int calli = pre_calls++;
            const bool force_clear = getenv("XNNLFG_FORCE_CLEAR") && atoi(getenv("XNNLFG_FORCE_CLEAR")) != 0;
            if (calli == 0 || force_clear) { clear_img(cmd, hist, 0, 0, 0, 0); clear_img(cmd, reproj[s], 0, 0, 0, 0); clear_img(cmd, recur, 0, 0, 0, 0); clear_img(cmd, exposure, 1, 0, 0, 0); clear_img(cmd, outimg, 0, 0, 0, 0); }
            img_barrier(cmd, vcol, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, a_trw, VK_ACCESS_SHADER_READ_BIT, st_tr, st_cs);
            img_barrier(cmd, vmv, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, a_trw, VK_ACCESS_SHADER_READ_BIT, st_tr, st_cs);
            img_barrier(cmd, vdep, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, a_trw, VK_ACCESS_SHADER_READ_BIT, st_tr, st_cs);
            VkAccessFlags ga = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            img_barrier(cmd, hist, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL, a_trw, ga, st_tr, st_cs);
            img_barrier(cmd, reproj[s], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL, a_trw, ga, st_tr, st_cs);
            img_barrier(cmd, recur, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL, a_trw, ga, st_tr, st_cs);
            img_barrier(cmd, exposure, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL, a_trw, ga, st_tr, st_cs);
            img_barrier(cmd, outimg, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL, a_trw, ga, st_tr, st_cs);
            mem_barrier(cmd, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, st_tr, st_cs);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_pre);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl1, 0, 1, &dpre[s], 0, nullptr);
            vkCmdDispatch(cmd, 120, 68, 1);
            mem_barrier(cmd, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT, st_cs, st_tr);
            if (last) {
                img_barrier(cmd, reproj[s], VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT, st_cs, st_tr);
                copy_img_to_buf(cmd, reproj[s], stg_reproj);
            }
            // zero-copy: padded x0 active rows -> NPU arena[s] (hidden under NPU 1-s of the previous frame)
            for (int y = 0; y < (int)IMG_H; y++)
                xrow[(size_t)y].dstOffset = zc_in_off[s] + (VkDeviceSize)y * IMG_W * 16;
            vkCmdCopyBuffer(cmd, scratch[s].b, arena_buf[s], (uint32_t)IMG_H, xrow.data());
            if (save_x0) {
                VkBufferCopy bcx{}; bcx.size = X0_REGION;
                vkCmdCopyBuffer(cmd, scratch[s].b, stg_scr.b, 1, &bcx);
            }
            VKCHECK(vkEndCommandBuffer(cmd));
        };
        auto record_post = [&](int s, bool last, bool save_out) {
            VKCHECK(vkResetCommandBuffer(cmd, 0));
            {
                VkCommandBufferBeginInfo b{}; b.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO; b.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                VKCHECK(vkBeginCommandBuffer(cmd, &b));
            }
            VkAccessFlags a_none = 0, a_trw = VK_ACCESS_TRANSFER_WRITE_BIT;
            VkPipelineStageFlags st_top = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, st_tr = VK_PIPELINE_STAGE_TRANSFER_BIT, st_cs = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
            VkAccessFlags ga = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            // zero-copy: NPU arena[s] out (compact) -> padded scratch[s] NPU_OUT region (540 rows)
            for (int y = 0; y < (int)IMG_H; y++)
                orow[(size_t)y].srcOffset = zc_out_off[s] + (VkDeviceSize)y * IMG_W * 16;
            vkCmdCopyBuffer(cmd, arena_buf[s], scratch[s].b, (uint32_t)IMG_H, orow.data());
            if (save_out) {
                mem_barrier(cmd, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT, st_tr, st_tr);
                VkBufferCopy bco{}; bco.srcOffset = NPU_OUT_BASE; bco.dstOffset = 0; bco.size = X0_REGION;
                vkCmdCopyBuffer(cmd, scratch[s].b, stg_npu.b, 1, &bco);
            }
            mem_barrier(cmd, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, st_tr, st_cs);
            img_barrier(cmd, hist, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, a_none, a_trw, st_top, st_tr); clear_img(cmd, hist, 0, 0, 0, 0);
            img_barrier(cmd, recur, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, a_none, a_trw, st_top, st_tr); clear_img(cmd, recur, 0, 0, 0, 0);
            img_barrier(cmd, outimg, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, a_none, a_trw, st_top, st_tr); clear_img(cmd, outimg, 0, 0, 0, 0);
            img_barrier(cmd, exposure, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, a_none, a_trw, st_top, st_tr); clear_img(cmd, exposure, 1, 0, 0, 0);
            img_barrier(cmd, hist, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL, a_trw, ga, st_tr, st_cs);
            img_barrier(cmd, recur, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL, a_trw, ga, st_tr, st_cs);
            img_barrier(cmd, outimg, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL, a_trw, ga, st_tr, st_cs);
            img_barrier(cmd, exposure, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL, a_trw, ga, st_tr, st_cs);
            if (last)
                img_barrier(cmd, reproj[s], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_TRANSFER_READ_BIT, ga, st_tr, st_cs);
            else
                img_barrier(cmd, reproj[s], VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_SHADER_WRITE_BIT, ga, st_cs, st_cs);
            img_barrier(cmd, vcol, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_READ_BIT, st_cs, st_cs);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_k1);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl10, 0, 1, &dpost[s], 0, nullptr);
            vkCmdDispatch(cmd, 60, 34, 1);
            mem_barrier(cmd, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, st_cs, st_cs);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_k2);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl10, 0, 1, &dpost[s], 0, nullptr);
            vkCmdDispatch(cmd, 60, 34, 1);
            if (last) {
                mem_barrier(cmd, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT, st_cs, st_tr);
                img_barrier(cmd, outimg, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT, st_cs, st_tr);
                copy_img_to_buf(cmd, outimg, stg_out);
            }
            VKCHECK(vkEndCommandBuffer(cmd));
        };
        auto submit_async = [&]() {
            VkSubmitInfo si{}; si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO; si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
            VKCHECK(vkQueueSubmit(q, 1, &si, fence));
        };
        auto wait_gpu = [&]() {
            VKCHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, ~0ull));
            VKCHECK(vkResetFences(dev, 1, &fence));
        };
        auto submit_x = [&]() {
            VkSubmitInfo si{}; si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO; si.commandBufferCount = 1; si.pCommandBuffers = &xcmd;
            VKCHECK(vkQueueSubmit(q, 1, &si, xfence));
        };
        auto wait_x = [&]() {
            VKCHECK(vkWaitForFences(dev, 1, &xfence, VK_TRUE, ~0ull));
            VKCHECK(vkResetFences(dev, 1, &xfence));
        };
#if 0
        // (single-arena transfer path kept for reference; replaced by per-slot copies in pre/post)
        // GPU copy between padded scratch and the NPU arena tensors (both directions, 540 row regions).
        // dst_slot: scratch slot whose x0 goes to arena; src_slot: scratch slot receiving arena out.
        auto record_transfer = [&](int dst_slot, int src_slot, bool copy_out, bool save_x0) {
            VKCHECK(vkResetCommandBuffer(xcmd, 0));
            {
                VkCommandBufferBeginInfo b{}; b.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO; b.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                VKCHECK(vkBeginCommandBuffer(xcmd, &b));
            }
            std::vector<VkBufferCopy> rc((size_t)IMG_H);
            // NOTE: some plans (xfg7f) overlay the input tensor and output tensor at the same arena
            // offset (in-place). Copy the arena output out FIRST, then overwrite the arena with the
            // next input, with a transfer->transfer barrier in between (WAR hazard).
            if (copy_out) {
                for (int y = 0; y < (int)IMG_H; y++) {
                    rc[(size_t)y].srcOffset = zc_out_off + (VkDeviceSize)y * IMG_W * 16;
                    rc[(size_t)y].dstOffset = NPU_OUT_BASE + (VkDeviceSize)PAD_STRIDE * (y + 1u) + 16u;
                    rc[(size_t)y].size = (VkDeviceSize)IMG_W * 16;
                }
                vkCmdCopyBuffer(xcmd, arena_buf, scratch[src_slot].b, (uint32_t)IMG_H, rc.data());
                if (zc_sums) {
                    for (int y = 0; y < (int)IMG_H; y++) {
                        rc[(size_t)y].srcOffset = zc_out_off + (VkDeviceSize)y * IMG_W * 16;
                        rc[(size_t)y].dstOffset = (VkDeviceSize)PAD_STRIDE * (y + 1u) + 16u;
                        rc[(size_t)y].size = (VkDeviceSize)IMG_W * 16;
                    }
                    vkCmdCopyBuffer(xcmd, arena_buf, stg_npu.b, (uint32_t)IMG_H, rc.data());
                }
                mem_barrier(xcmd, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
            }
            for (int y = 0; y < (int)IMG_H; y++) {
                rc[(size_t)y].srcOffset = (VkDeviceSize)PAD_STRIDE * (y + 1u) + 16u;
                rc[(size_t)y].dstOffset = zc_in_off + (VkDeviceSize)y * IMG_W * 16;
                rc[(size_t)y].size = (VkDeviceSize)IMG_W * 16;
            }
            mem_barrier(xcmd, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
            vkCmdCopyBuffer(xcmd, scratch[dst_slot].b, arena_buf, (uint32_t)IMG_H, rc.data());
            if (save_x0) {
                // copy the last frame's padded x0 region to staging now: the post compute shaders
                // use the scratch buffer as workspace and would clobber rows [0, X0_REGION) later
                VkBufferCopy bcx{}; bcx.size = X0_REGION;
                vkCmdCopyBuffer(xcmd, scratch[dst_slot].b, stg_scr.b, 1, &bcx);
            }
            if (zc_sums && !save_x0) {
                for (int y = 0; y < (int)IMG_H; y++) {
                    rc[(size_t)y].srcOffset = zc_in_off + (VkDeviceSize)y * IMG_W * 16;
                    rc[(size_t)y].dstOffset = (VkDeviceSize)PAD_STRIDE * (y + 1u) + 16u;
                    rc[(size_t)y].size = (VkDeviceSize)IMG_W * 16;
                }
                vkCmdCopyBuffer(xcmd, arena_buf, stg_scr.b, (uint32_t)IMG_H, rc.data());
            }
            VKCHECK(vkEndCommandBuffer(xcmd));
        };
#endif
        // sum of the IMG_W x 16 active bytes of each row in a padded staging buffer
        auto sum_rows_padded = [](const void *base) -> long long {
            const int8_t *sb = (const int8_t *)base;
            long long s = 0;
#pragma omp parallel for schedule(static) reduction(+:s)
            for (int y = 0; y < (int)IMG_H; y++) {
                const int8_t *row = sb + (size_t)PAD_STRIDE * (y + 1u) + 16u;
                const long n = (long)IMG_W * 16;
                for (long j = 0; j < n; j++) s += (long long)row[j];
            }
            return s;
        };

        double t_start = now_ms(), t_prev = t_start;
        // ---- fill: pre(0) (writes scratch[0] and copies x0 into arena[0]) → launch NPU 0
        {
            double a = now_ms();
            record_pre(0, frames == 1, frames == 1 || zc_sums); submit_async(); wait_gpu();
            st[0].pre = now_ms() - a;
            if (zc_sums) { invalidate(stg_scr); st[0].x0sum = sum_rows_padded(stg_scr.map); }
            double s0 = now_ms(); double lm = 0;
            int lr = xfg2_submit_zc_slot(0, &lm);
            st[0].subw = now_ms() - s0; st[0].launch = lm;
            t_launch[0] = now_ms();
            if (lr) { fprintf(stderr, "xfg2_submit_zc_slot(0, frame 0) -> %d\n", lr); vkDeviceWaitIdle(dev); return 6; }
        }
        for (int i = 0; i < frames; i++) {
            int s = i & 1; bool last = (i == frames - 1);
            double pre_a = 0, pre_b = 0;
            if (!last) {   // GPU async: pre(i+1) writes scratch[1-s] and arena[1-s].x0; NPU i runs on slot s
                pre_a = now_ms();
                record_pre(1 - s, (i + 1) == frames - 1, (i + 1) == frames - 1 || zc_sums);
                submit_async();
                pre_b = now_ms();
            }
            double f0 = now_ms();
            double sync_ms = 0;
            int sr = xfg2_finish_zc_slot(s, &sync_ms);
            double f1 = now_ms();
            if (sr) { fprintf(stderr, "xfg2_finish_zc_slot(%d, frame %d) -> %d\n", s, i, sr); vkDeviceWaitIdle(dev); return 6; }
            st[i].sync = sync_ms;
            st[i].npu_run = (f0 - t_launch[i]) + sync_ms;   // launch -> NPU completion wall
            if (!last) {
                double w0 = now_ms();
                wait_gpu();
                st[i + 1].pre = (pre_b - pre_a) + (now_ms() - w0);
                if (zc_sums) { invalidate(stg_scr); st[i + 1].x0sum = sum_rows_padded(stg_scr.map); }
                double s0 = now_ms(); double lm = 0;
                int lr = xfg2_submit_zc_slot(1 - s, &lm);
                st[i + 1].subw = now_ms() - s0; st[i + 1].launch = lm;
                t_launch[i + 1] = now_ms();
                if (lr) { fprintf(stderr, "xfg2_submit_zc_slot(%d, frame %d) -> %d\n", 1 - s, i + 1, lr); vkDeviceWaitIdle(dev); return 6; }
            }
            double p0 = now_ms();
            record_post(s, last, last || zc_sums);
            double p1 = now_ms();
            submit_async();
            double p2 = now_ms();
            double w2 = now_ms();
            wait_gpu();
            double t_end = now_ms();
            st[i].post = (p1 - p0) + (p2 - p1) + (t_end - w2);
            st[i].total = t_end - t_prev;
            t_prev = t_end;
            if (zc_sums) { invalidate(stg_npu); st[i].outsum = sum_rows_padded(stg_npu.map); }
        }
        // last frame's padded x0 was staged by pre(last) into stg_scr; padded out by post(last) into stg_npu
        invalidate(stg_scr); invalidate(stg_npu);
        st[frames - 1].x0sum = sum_rows_padded(stg_scr.map);
        st[frames - 1].outsum = sum_rows_padded(stg_npu.map);
        // write outputs (last frame's x0 / x0_npu)
        {
            const uint8_t *sb = (const uint8_t *)stg_scr.map;
            const uint8_t *dp = (const uint8_t *)stg_npu.map;
            for (int y = 0; y < (int)IMG_H; y++) {
                memcpy(&N.x0[(size_t)y * IMG_W * 16], sb + (size_t)PAD_STRIDE * (y + 1u) + 16u, (size_t)IMG_W * 16);
                memcpy(&N.out[(size_t)y * IMG_W * 16], dp + (size_t)PAD_STRIDE * (y + 1u) + 16u, (size_t)IMG_W * 16);
            }
        }
        invalidate(stg_out); invalidate(stg_reproj);
        write_file(outdir + "/out.rgba16f", stg_out.map, (size_t)OW * OH * 8);
        write_file(outdir + "/reproj.rgba16f", stg_reproj.map, (size_t)OW * OH * 8);
        write_file(outdir + "/x0.bin", N.x0.data(), N.x0.size());
        write_file(outdir + "/x0_npu.bin", N.out.data(), N.out.size());

        double s_pre = 0, s_ex = 0, s_cin = 0, s_lm = 0, s_subw = 0, s_sync = 0, s_cout = 0, s_xfer = 0, s_pack = 0, s_post = 0, s_tot = 0, s_run = 0, tmin = 1e9, tmax = 0;
        for (int i = 0; i < frames; i++) {
            const FStat &f = st[i];
            double npu_host = f.subw + f.sync + f.cout;
            printf("frame %d: total=%.1f ms (pre=%.1f xfer=%.1f | npu=%.1f [launch=%.1f sync=%.1f run=%.1f] | post=%.1f) x0sum=%lld outsum=%lld\n",
                   i, f.total, f.pre, f.xfer, npu_host, f.launch, f.sync, f.npu_run, f.post, f.x0sum, f.outsum);
            s_pre += f.pre; s_ex += f.ex; s_cin += f.cin; s_lm += f.launch; s_subw += f.subw; s_sync += f.sync; s_cout += f.cout;
            s_xfer += f.xfer; s_pack += f.pack; s_post += f.post; s_tot += f.total; s_run += f.npu_run;
            if (f.total < tmin) tmin = f.total; if (f.total > tmax) tmax = f.total;
        }
        double wall = t_prev - t_start;
        double avg = s_tot / frames;
        double steady = frames > 1 ? (wall - st[0].total) / (frames - 1) : avg;
        printf("SUMMARY frames=%d avg total=%.1f (min=%.1f max=%.1f) pre=%.1f xfer=%.1f npu=%.1f post=%.1f\n",
               frames, avg, tmin, tmax, s_pre / frames, s_xfer / frames, (s_subw + s_sync + s_cout) / frames, s_post / frames);
        printf("ASYNC_ZC frames=%d wall=%.1f avg=%.1f steady=%.1f fps=%.1f | pre=%.1f xfer=%.1f launch=%.1f npu_sync=%.1f post=%.1f | npu_run=%.1f\n",
               frames, wall, avg, steady, 1000.0 / steady, s_pre / frames, s_xfer / frames, s_lm / frames,
               s_sync / frames, s_post / frames, s_run / frames);
    } else {
    double sum_pre = 0, sum_npu = 0, sum_post = 0, sum_tot = 0, tmin = 1e9, tmax = 0;
    for (int fr = 0; fr < frames; fr++) {
        double tf0 = now_ms();
        // ---------- PRE pass
        VKCHECK(vkResetCommandBuffer(cmd, 0));
        {
            VkCommandBufferBeginInfo b{}; b.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO; b.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            VKCHECK(vkBeginCommandBuffer(cmd, &b));
        }
        VkAccessFlags a_none = 0, a_trw = VK_ACCESS_TRANSFER_WRITE_BIT;
        VkPipelineStageFlags st_top = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, st_tr = VK_PIPELINE_STAGE_TRANSFER_BIT, st_cs = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        Img *allimgs[] = {&vcol, &vmv, &vdep, &hist, &reproj[0], &recur, &exposure, &outimg};
        for (Img *im : allimgs) img_barrier(cmd, *im, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, a_none, a_trw, st_top, st_tr);
        copy_buf_to_img(cmd, stg_vcol, vcol);
        copy_buf_to_img(cmd, stg_vmv, vmv);
        copy_buf_to_img(cmd, stg_vdep, vdep);
        clear_img(cmd, hist, 0, 0, 0, 0); clear_img(cmd, reproj[0], 0, 0, 0, 0); clear_img(cmd, recur, 0, 0, 0, 0); clear_img(cmd, exposure, 1, 0, 0, 0); clear_img(cmd, outimg, 0, 0, 0, 0);
        img_barrier(cmd, vcol, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, a_trw, VK_ACCESS_SHADER_READ_BIT, st_tr, st_cs);
        img_barrier(cmd, vmv, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, a_trw, VK_ACCESS_SHADER_READ_BIT, st_tr, st_cs);
        img_barrier(cmd, vdep, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, a_trw, VK_ACCESS_SHADER_READ_BIT, st_tr, st_cs);
        VkAccessFlags ga = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        img_barrier(cmd, hist, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL, a_trw, ga, st_tr, st_cs);
        img_barrier(cmd, reproj[0], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL, a_trw, ga, st_tr, st_cs);
        img_barrier(cmd, recur, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL, a_trw, ga, st_tr, st_cs);
        img_barrier(cmd, exposure, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL, a_trw, ga, st_tr, st_cs);
        img_barrier(cmd, outimg, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL, a_trw, ga, st_tr, st_cs);
        mem_barrier(cmd, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, st_tr, st_cs);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_pre);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl1, 0, 1, &dpre[0], 0, nullptr);
        vkCmdDispatch(cmd, 120, 68, 1);
        mem_barrier(cmd, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT, st_cs, st_tr);
        if (fr == frames - 1) {
            img_barrier(cmd, reproj[0], VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT, st_cs, st_tr);
            copy_img_to_buf(cmd, reproj[0], stg_reproj);
        }
        VkBufferCopy bc{}; bc.size = X0_REGION; vkCmdCopyBuffer(cmd, scratch[0].b, stg_scr.b, 1, &bc);
        VKCHECK(vkEndCommandBuffer(cmd));
        double trec = now_ms(); submit_wait(); invalidate(stg_scr); double tpre = now_ms() - trec;
        double t_pre_total = now_ms() - tf0;
        // extract compact x0 for NPU (host)
        {
            const uint8_t *sb = (const uint8_t *)stg_scr.map;
#pragma omp parallel for schedule(static)
            for (int y = 0; y < (int)IMG_H; y++) for (uint32_t x = 0; x < IMG_W; x++) {
                size_t off = 16u * (x + 1u) + (size_t)PAD_STRIDE * (y + 1u);
                memcpy(&N.x0[((size_t)y * IMG_W + x) * 16], sb + off, 16);
            }
        }
        // ---------- NPU
        double tn0 = now_ms(); double tlaunch = 0, tglue = 0;
        npu_frame(N, tlaunch, tglue);
        double tnpu = now_ms() - tn0;
        // ---------- POST pass (scratch stays on GPU from pre; upload only padded NPU output at NPU_OUT_BASE)
        double tp0 = now_ms();
        {
            static std::vector<uint8_t> npup;
            if (npup.size() != (size_t)X0_REGION) npup.assign((size_t)X0_REGION, 0);
            for (uint32_t y = 0; y < IMG_H; y++) {
                size_t off = (size_t)PAD_STRIDE * (y + 1) + 16;
                memcpy(&npup[off], &N.out[(size_t)y * IMG_W * 16], (size_t)IMG_W * 16);
            }
            memcpy(stg_npu.map, npup.data(), (size_t)X0_REGION);
        }
        VKCHECK(vkResetCommandBuffer(cmd, 0));
        {
            VkCommandBufferBeginInfo b{}; b.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO; b.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            VKCHECK(vkBeginCommandBuffer(cmd, &b));
        }
        {
            VkBufferCopy bc2{}; bc2.srcOffset = 0; bc2.dstOffset = NPU_OUT_BASE; bc2.size = X0_REGION; vkCmdCopyBuffer(cmd, stg_npu.b, scratch[0].b, 1, &bc2);
        }
        mem_barrier(cmd, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, st_tr, st_cs);
        img_barrier(cmd, hist, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, a_none, a_trw, st_top, st_tr); clear_img(cmd, hist, 0, 0, 0, 0);
        img_barrier(cmd, recur, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, a_none, a_trw, st_top, st_tr); clear_img(cmd, recur, 0, 0, 0, 0);
        img_barrier(cmd, outimg, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, a_none, a_trw, st_top, st_tr); clear_img(cmd, outimg, 0, 0, 0, 0);
        img_barrier(cmd, exposure, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, a_none, a_trw, st_top, st_tr); clear_img(cmd, exposure, 1, 0, 0, 0);
        img_barrier(cmd, hist, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL, a_trw, ga, st_tr, st_cs);
        img_barrier(cmd, recur, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL, a_trw, ga, st_tr, st_cs);
        img_barrier(cmd, outimg, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL, a_trw, ga, st_tr, st_cs);
        img_barrier(cmd, exposure, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL, a_trw, ga, st_tr, st_cs);
        img_barrier(cmd, reproj[0], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_TRANSFER_READ_BIT, ga, st_tr, st_cs);
        img_barrier(cmd, vcol, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_READ_BIT, st_cs, st_cs);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_k1);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl10, 0, 1, &dpost[0], 0, nullptr);
        vkCmdDispatch(cmd, 60, 34, 1);
        mem_barrier(cmd, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, st_cs, st_cs);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_k2);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl10, 0, 1, &dpost[0], 0, nullptr);
        vkCmdDispatch(cmd, 60, 34, 1);
        if (fr == frames - 1) {
            mem_barrier(cmd, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT, st_cs, st_tr);
            img_barrier(cmd, outimg, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT, st_cs, st_tr);
            copy_img_to_buf(cmd, outimg, stg_out);
        }
        VKCHECK(vkEndCommandBuffer(cmd));
        double trec2 = now_ms(); submit_wait(); double tpost_sub = now_ms() - trec2;
        double tpost = (now_ms() - tp0);
        double ttotal = now_ms() - tf0;
        sum_pre += t_pre_total; sum_npu += tnpu; sum_post += tpost; sum_tot += ttotal; if (ttotal < tmin) tmin = ttotal; if (ttotal > tmax) tmax = ttotal;
        printf("frame %d: total=%.1f ms (pre=%.1f npu=%.1f [%s=%.1f glue=%.1f] post=%.1f [sub=%.1f] other=%.1f) x0sum=%lld outsum=%lld\n", fr, ttotal, t_pre_total, tnpu, N.fg ? "run" : "launch", tlaunch, tglue, tpost, tpost_sub, ttotal - t_pre_total - tnpu - tpost, sum_i8(N.x0), sum_i8(N.out));
        if (fr == frames - 1) {
            invalidate(stg_out); invalidate(stg_reproj);
            write_file(outdir + "/out.rgba16f", stg_out.map, (size_t)OW * OH * 8);
            write_file(outdir + "/reproj.rgba16f", stg_reproj.map, (size_t)OW * OH * 8);
            write_file(outdir + "/x0.bin", N.x0.data(), N.x0.size());
            write_file(outdir + "/x0_npu.bin", N.out.data(), N.out.size());
        }
    }
    printf("SUMMARY frames=%d avg total=%.1f (min=%.1f max=%.1f) pre=%.1f npu=%.1f post=%.1f\n", frames, sum_tot / frames, tmin, tmax, sum_pre / frames, sum_npu / frames, sum_post / frames);
    }
    vkDeviceWaitIdle(dev);
    return 0;
}
