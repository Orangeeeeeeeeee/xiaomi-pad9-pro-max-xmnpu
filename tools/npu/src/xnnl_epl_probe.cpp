// xnnl_epl_probe.cpp - epilogue/relu fusion probes (out dtype/act/ew/SDP/quantize)
// input asym zp / per-oc xScale+xBias / quantize zp / 1530MHz timing).
//
// Modes:
//   shape  : sweep HxW for conv create/instantiate/launch + exact identity out (i8 in/w/out)
//   half   : int8 in/w -> HALF out formula probe (xs/cs/out_scale/bias/clamp/act/ew),
//            int8-out act ignore check, pure f16 conv act check, Activation HALF RELU
//   asym   : input asymmetric quant (zp) on 1x1 & 3x3 pad1, INT8/UINT8 input, sdp dump
//   pc     : per-oc xScale array + xBiasMode 1/2 + per-oc shift+bias (int8 out)
//   quant  : xnnlQuantizeCreateGraph HALF->INT8 zp=-128 formula check
//
// Build (NDK r27c):
//   aarch64-linux-android35-clang++ -std=c++17 -O2 -fPIE -pie \
//     -Wl,--dynamic-linker=/system/bin/linker64 -Wl,--allow-shlib-undefined \
//     -Wl,-rpath,/vendor/lib64:/system/lib64 -ldl xnnl_conv_probe2.cpp \
//     -o ../../out/xnnl_conv_probe2

#include <dlfcn.h>
#include <math.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <map>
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
    DT_FLOAT = 0, DT_HALF = 1, DT_INT4 = 2, DT_UINT4 = 3,
    DT_INT8 = 4, DT_UINT8 = 5, DT_INT16 = 6, DT_UINT16 = 7,
    DT_INT32 = 8, DT_UINT32 = 9
};
enum { LAYOUT_LINEAR = 0, LAYOUT_NCHW = 1, LAYOUT_NHWC = 2 };
enum { EPL_DISABLE = 0, EPL_PERTENSOR = 1, EPL_PERCHN = 2 };
enum { EW_DISABLE = 0, EW_CAST = 1, EW_MUL = 2, EW_MIN = 3, EW_MAX = 4, EW_ADD = 5, EW_SUB = 6 };

struct api_t {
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
    int (*activation)(void *, void *, int, void *, void *, void *, void *, int, int);
    int (*quantize)(void *, void *, int, int, int, void *, void *, void *, void *,
                    void *, void *, void *, void *);
};

static api_t *A;
static void *g_hnumd, *g_hxnnl;
static void *g_dev, *g_xh, *g_stream;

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
    need(g_hxnnl, A->activation, "xnnlActivationCreateGraph");
    need(g_hxnnl, A->quantize, "xnnlQuantizeCreateGraph");
}

static int dt_esize(int dt) {
    switch (dt) {
    case DT_FLOAT: case DT_INT32: case DT_UINT32: return 4;
    case DT_HALF: case DT_INT16: case DT_UINT16: return 2;
    default: return 1;
    }
}
static const char *dt_name(int dt) {
    switch (dt) { case DT_FLOAT: return "FLOAT"; case DT_HALF: return "HALF";
    case DT_INT8: return "INT8"; case DT_UINT8: return "UINT8"; default: return "?"; }
}
static int env_int(const char *k, int dflt) {
    const char *s = getenv(k);
    return s && *s ? atoi(s) : dflt;
}

struct buf_t {
    void *mem = nullptr;
    void *cpu = nullptr;
    uint64_t va = 0;
    uint64_t bytes = 0;
};

static int buf_alloc(void *dev, buf_t *b, uint64_t bytes, const char *name) {
    uint64_t want = (bytes + 0xfff) & ~0xfffull;
    if (!want) want = 0x1000;
    int rc = A->mem_alloc(&b->mem, dev, want, 5, 0, name);
    if (rc != 0 || !b->mem) {
        fprintf(stderr, "midaMemoryAlloc(%s,%llu) -> %d\n", name, (unsigned long long)want, rc);
        return -1;
    }
    b->cpu = A->mem_ptr(b->mem);
    b->va = A->mem_va ? A->mem_va(b->mem) : 0;
    b->bytes = want;
    if (A->mem_cache_start) A->mem_cache_start(b->mem);
    if (A->mem_cache_end) A->mem_cache_end(b->mem);
    if (!b->cpu || b->va == 0) { fprintf(stderr, "alloc %s: bad cpu/va\n", name); return -1; }
    return 0;
}

static void buf_write(buf_t *b, const void *src, uint64_t bytes) {
    if (A->mem_cache_start) A->mem_cache_start(b->mem);
    memcpy(b->cpu, src, (size_t)bytes);
    if (A->mem_cache_end) A->mem_cache_end(b->mem);
}
static void buf_read(buf_t *b, void *dst, uint64_t bytes) {
    if (A->mem_cache_start) A->mem_cache_start(b->mem);
    memcpy(dst, b->cpu, (size_t)bytes);
    if (A->mem_cache_end) A->mem_cache_end(b->mem);
}
static void buf_fill(buf_t *b, uint8_t v, uint64_t bytes) {
    if (A->mem_cache_start) A->mem_cache_start(b->mem);
    memset(b->cpu, v, (size_t)bytes);
    if (A->mem_cache_end) A->mem_cache_end(b->mem);
}

static double now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}
static uint16_t f2h(float x) {
    _Float16 h = (_Float16)x;
    uint16_t u;
    memcpy(&u, &h, sizeof u);
    return u;
}
static float h2f(uint16_t u) {
    _Float16 h;
    memcpy(&h, &u, sizeof h);
    return (float)h;
}
static double rha(double x) { return x >= 0 ? floor(x + 0.5) : ceil(x - 0.5); }
static double rne(double x) { return nearbyint(x); }
static int clamp_i8(double x) {
    if (x > 127.0) return 127;
    if (x < -128.0) return -128;
    return (int)llrint(x);
}
static int clamp_u8(double x);
static void print_sdp(const char *tag, const std::vector<uint8_t> &sdp, int nfloats = 16) {
    printf("  %s sdp(%zuB) floats:", tag, sdp.size());
    for (int i = 0; i < nfloats && (size_t)(i * 4 + 4) <= sdp.size(); i++) {
        float f;
        memcpy(&f, &sdp[i * 4], 4);
        printf(" %.6g", f);
    }
    printf("\n");
}
static void read_freq() {
    const char *paths[] = {"/sys/class/devfreq/npu_freq/cur_freq", "/sys/class/devfreq/npu_freq/governor", nullptr};
    const char *names[] = {"npu_cur_freq", "npu_governor"};
    for (int i = 0; paths[i]; i++) {
        FILE *f = fopen(paths[i], "r");
        char b[64] = {0};
        if (f) { if (fgets(b, sizeof b, f)) { size_t n = strlen(b); while (n && (b[n-1]=='\n'||b[n-1]=='\r')) b[--n]=0; } fclose(f); }
        printf("%s=%s\n", names[i], b[0] ? b : "?");
    }
}

struct ConvCfg {
    int H = 8, W = 8, C = 16, OC = 16, KH = 1, KW = 1, S = 1, P = 0;
    int in_dt = DT_INT8, w_dt = DT_INT8, out_dt = DT_INT8;
    bool int8_path = true;
    bool in_asym = false;
    int in_zp_val = 0;
    int in_zp_dtype = DT_INT32;
    float in_scale = 1.0f, out_scale = 1.0f;
    std::vector<float> wscale;             // size OC
    std::vector<float> xs, xb;             // size OC (mode 1 uses [0])
    float ews = 1.0f, ewb = 0.0f, acts = 1.0f, cs = 1.0f, cb = 0.0f;
    int ea[10] = {2, 1, 0, 0, 1, 1, 1, 0, 1, 1};
    const void *in_host = nullptr;
    size_t in_bytes = 0;
    const void *w_host = nullptr;
    size_t w_bytes = 0;
    int iters = 1, cu = 2, perf = 2;
};

struct ConvRun {
    int OH = 0, OW = 0;
    int reorder_size_rc = -99, reorder_rc = -99;
    int create_rc = -99, inst_rc = -99, launch_rc = -99, sync_rc = -99;
    uint32_t wsize = 0, sdpsize = 0;
    double avg_ms = 0, min_ms = 0;
    std::vector<uint8_t> out;
    std::vector<uint8_t> sdp;
    std::vector<uint8_t> wdst;
};

static int run_conv_case(void *dev, void *xh, void *stream, const ConvCfg &cfg, ConvRun &r) {
    r = ConvRun();
    const int OH = (cfg.H + 2 * cfg.P - cfg.KH) / cfg.S + 1;
    const int OW = (cfg.W + 2 * cfg.P - cfg.KW) / cfg.S + 1;
    r.OH = OH; r.OW = OW;
    if (OH <= 0 || OW <= 0) return -1;
    const size_t out_elems = (size_t)OH * OW * cfg.OC;
    const size_t out_esize = (size_t)dt_esize(cfg.out_dt);
    const size_t out_bytes = out_elems * out_esize;
    void *cd = nullptr, *di = nullptr, *dw = nullptr, *dout = nullptr, *epl = nullptr, *ep = nullptr;
    void *sub = nullptr, *exec = nullptr;
    buf_t bin, bw, bout, bsdp;
    int ret = -1;
    auto cleanup = [&]() {
        if (exec) A->sub_exec_destroy(exec);
        if (sub) A->sub_destroy(sub);
        if (bin.mem) A->mem_free(bin.mem);
        if (bw.mem) A->mem_free(bw.mem);
        if (bout.mem) A->mem_free(bout.mem);
        if (bsdp.mem) A->mem_free(bsdp.mem);
        if (ep) A->destroy_epl_params(ep);
        if (epl) A->destroy_epl_desc(epl);
        if (di) A->destroy_desc(di);
        if (dw) A->destroy_desc(dw);
        if (dout) A->destroy_desc(dout);
        if (cd) A->destroy_conv_desc(cd);
        return 0;
    };

    A->create_conv_desc(&cd);
    A->create_desc(&di);
    A->create_desc(&dw);
    A->create_desc(&dout);
    int ksize[2] = {cfg.KH, cfg.KW};
    int padv[4] = {cfg.P, cfg.P, cfg.P, cfg.P};
    int strv[2] = {cfg.S, cfg.S};
    int dilv[2] = {1, 1};
    A->set_conv_desc(cd, 4, ksize, padv, strv, dilv, 1, 0, 0, 0);
    int in_dims[4] = {1, cfg.H, cfg.W, cfg.C};
    int w_dims[4] = {cfg.OC, cfg.KH, cfg.KW, cfg.C};
    int out_dims[4] = {1, OH, OW, cfg.OC};
    A->set_desc(di, in_dims, 4, LAYOUT_NHWC, cfg.in_dt, 0, std::string("in"));
    A->set_desc(dw, w_dims, 4, LAYOUT_NHWC, cfg.w_dt, 0, std::string("w"));
    A->set_desc(dout, out_dims, 4, LAYOUT_NHWC, cfg.out_dt, 0, std::string("out"));

    float in_scale_l = cfg.in_scale, out_scale_l = cfg.out_scale;
    int32_t zpi32 = cfg.in_zp_val;
    int8_t zpi8 = (int8_t)cfg.in_zp_val;
    uint8_t zpu8 = (uint8_t)cfg.in_zp_val;
    void *zp_ptr = nullptr;
    if (cfg.in_asym) {
        if (cfg.in_zp_dtype == DT_INT32) zp_ptr = &zpi32;
        else if (cfg.in_zp_dtype == DT_INT8) zp_ptr = &zpi8;
        else if (cfg.in_zp_dtype == DT_UINT8) zp_ptr = &zpu8;
        else zp_ptr = &zpi32;
    }
    if (cfg.int8_path) {
        A->set_quant(di, false, cfg.in_asym, &in_scale_l, zp_ptr, DT_FLOAT,
                     cfg.in_asym ? cfg.in_zp_dtype : DT_FLOAT);
        A->set_quant(dw, true, false, cfg.wscale.data(), nullptr, DT_FLOAT, DT_FLOAT);
        A->set_quant(dout, false, false, &out_scale_l, nullptr, DT_FLOAT, DT_FLOAT);
    }
    A->create_epl_desc(&epl);
    A->set_epl_desc(epl, cfg.ea[0], cfg.ea[1], cfg.ea[2], cfg.ea[3], cfg.ea[4],
                    cfg.ea[5], cfg.ea[6], cfg.ea[7], cfg.ea[8], cfg.ea[9]);
    A->create_epl_params(&ep);
    std::vector<float> xs_v = cfg.xs, xb_v = cfg.xb;
    if ((int)xs_v.size() < cfg.OC) xs_v.resize(cfg.OC, xs_v.empty() ? 1.0f : xs_v[0]);
    if ((int)xb_v.size() < cfg.OC) xb_v.resize(cfg.OC, xb_v.empty() ? 0.0f : xb_v[0]);
    float ews_l = cfg.ews, ewb_l = cfg.ewb, acts_l = cfg.acts, cs_l = cfg.cs, cb_l = cfg.cb;
    A->set_epl_params(ep, xs_v.data(), xb_v.data(), &ews_l, &ewb_l, &acts_l, &cs_l, &cb_l);

    if (cfg.int8_path) {
        uint32_t s1 = 0, s2 = 0;
        r.reorder_size_rc = A->conv_reorder_size(cd, di, dw, nullptr, dout, epl, &s1, &s2);
        r.wsize = s1; r.sdpsize = s2;
        if (r.reorder_size_rc != 0 || s1 == 0) { cleanup(); return -1; }
        uint32_t ssize = s2 ? s2 : 4096u;
        std::vector<uint8_t> wdst(s1, 0xAA), sdp(ssize, 0xBB);
        r.reorder_rc = A->conv_reorder(cd, di, dw, (void *)cfg.w_host, nullptr, nullptr,
                                        dout, epl, ep, wdst.data(), sdp.data());
        if (r.reorder_rc != 0) { cleanup(); return -1; }
        r.sdp = sdp;
        r.wdst = wdst;
        if (buf_alloc(dev, &bw, s1, "w")) { cleanup(); return -1; }
        buf_write(&bw, wdst.data(), s1);
        if (buf_alloc(dev, &bsdp, ssize, "sdp")) { cleanup(); return -1; }
        buf_write(&bsdp, sdp.data(), ssize);
    } else {
        if (buf_alloc(dev, &bw, cfg.w_bytes ? cfg.w_bytes : 4096, "w")) { cleanup(); return -1; }
        buf_write(&bw, cfg.w_host, cfg.w_bytes);
    }
    if (buf_alloc(dev, &bin, cfg.in_bytes, "in")) { cleanup(); return -1; }
    buf_write(&bin, cfg.in_host, cfg.in_bytes);
    if (buf_alloc(dev, &bout, out_bytes, "out")) { cleanup(); return -1; }
    buf_fill(&bout, 0x5A, out_bytes);

    if (A->sub_create(&sub, dev, nullptr) != 0 || !sub) { cleanup(); return -1; }
    void *a8 = epl;
    void *a9 = cfg.int8_path ? (void *)bsdp.va : nullptr;
    r.create_rc = A->conv_create(xh, sub, 0x100000u, cd, di, (void *)bin.va, dw,
                                 (void *)bw.va, a8, a9, dout, (void *)bout.va);
    if (r.create_rc != 0) { cleanup(); return -1; }
    midaSubgraphExecParams eparams;
    memset(&eparams, 0, sizeof eparams);
    r.inst_rc = A->sub_instantiate(&exec, sub, &eparams);
    if (r.inst_rc != 0 || !exec) { cleanup(); return -1; }
    midaLaunchConfig lc;
    memset(&lc, 0, sizeof lc);
    lc.cu_num = (uint32_t)cfg.cu;
    lc.performance_level = (uint32_t)cfg.perf;
    lc.ddr_ratio = 1.0f;
    lc.fw_timeout = 10000;
    lc.name = "xnnl_conv_probe2";
    int lr = A->stream_launch(exec, &lc, stream);
    int sr = lr == 0 ? A->stream_sync(stream) : lr;
    r.launch_rc = lr; r.sync_rc = sr;
    if (lr == 0 && sr == 0) {
        int it = cfg.iters > 0 ? cfg.iters : 1;
        double sum = 0, mn = 1e9;
        for (int i = 0; i < it; i++) {
            double t0 = now_ms();
            lr = A->stream_launch(exec, &lc, stream);
            sr = lr == 0 ? A->stream_sync(stream) : lr;
            double dt = now_ms() - t0;
            if (lr || sr) { r.launch_rc = lr; r.sync_rc = sr; break; }
            sum += dt;
            if (dt < mn) mn = dt;
        }
        if (!r.launch_rc && !r.sync_rc) {
            r.avg_ms = sum / it;
            r.min_ms = mn;
        }
    }
    r.out.resize(out_bytes);
    buf_read(&bout, r.out.data(), out_bytes);
    ret = 0;
    cleanup();
    return ret;
}

static int geti(const std::map<std::string, std::string> &o, const char *k, int dflt) {
    auto it = o.find(k);
    return it != o.end() ? atoi(it->second.c_str()) : dflt;
}
static std::string gets(const std::map<std::string, std::string> &o, const char *k, const char *dflt) {
    auto it = o.find(k);
    return it != o.end() ? it->second : std::string(dflt);
}
static std::vector<std::pair<int,int>> parse_shapes(const std::string &s) {
    std::vector<std::pair<int,int>> v;
    size_t p = 0;
    while (p < s.size()) {
        size_t q = s.find(',', p);
        if (q == std::string::npos) q = s.size();
        std::string tok = s.substr(p, q - p);
        size_t x = tok.find('x');
        if (x != std::string::npos) {
            int H = atoi(tok.substr(0, x).c_str());
            int W = atoi(tok.substr(x + 1).c_str());
            if (H > 0 && W > 0) v.push_back({H, W});
        }
        p = q + 1;
    }
    return v;
}

static void base_i8_cfg(ConvCfg &c) {
    c.in_scale = 1.0f / 32.0f;
    c.out_scale = 1.0f / 32.0f;
    c.wscale.assign(c.OC, 1.0f / 64.0f);
    c.xs.assign(c.OC, 1.0f / 2048.0f);
    c.xb.assign(c.OC, 0.0f);
    c.ea[0] = 2; c.ea[1] = 1; c.ea[2] = 0; c.ea[3] = 0; c.ea[4] = 1; c.ea[5] = 1;
    c.ea[6] = 1; c.ea[7] = 0; c.ea[8] = 1; c.ea[9] = 1;
    c.cs = 32.0f; c.cb = 0.0f; c.ews = 1.0f; c.ewb = 0.0f; c.acts = 1.0f;
    c.in_asym = false;
}

// ---------------------------------------------------------------------------
// shape sweep
// ---------------------------------------------------------------------------
static int mode_shape(const std::map<std::string, std::string> &opts) {
    int KH = geti(opts, "--kh", 3), KW = geti(opts, "--kw", KH), S = geti(opts, "--stride", 1),
        P = geti(opts, "--pad", (KH == 3 && S == 1) ? 1 : 0);
    int C = geti(opts, "--c", 16), OC = geti(opts, "--oc", 16);
    int iters = geti(opts, "--iters", 1), cu = geti(opts, "--cu", 2), perf = geti(opts, "--perf", 2);
    std::string sh = gets(opts, "--shapes",
        "135x480,270x480,271x480,272x480,480x270,540x960,544x960,"
        "8x12,64x40,16x16,17x16,16x17,15x15,7x7,1x16,16x1,3x16,4x16,5x16,9x16");
    auto shapes = parse_shapes(sh);
    printf("== mode shape: k=%dx%d s=%d p=%d C=%d OC=%d iters=%d cu=%d perf=%d shapes=%zu ==\n",
           KH, KW, S, P, C, OC, iters, cu, perf, shapes.size());
    int nfail_create = 0, nfail_other = 0, nfail_mismatch = 0;
    for (auto &hw : shapes) {
        int H = hw.first, W = hw.second;
        int OH = (H + 2 * P - KH) / S + 1;
        int OW = (W + 2 * P - KW) / S + 1;
        if (OH <= 0 || OW <= 0) { printf("SHAPE %dx%d: invalid output %dx%d\n", H, W, OH, OW); continue; }
        ConvCfg c;
        c.H = H; c.W = W; c.C = C; c.OC = OC; c.KH = KH; c.KW = KW; c.S = S; c.P = P;
        c.in_dt = DT_INT8; c.w_dt = DT_INT8; c.out_dt = DT_INT8;
        base_i8_cfg(c);
        c.iters = iters; c.cu = cu; c.perf = perf;
        size_t in_n = (size_t)H * W * C;
        std::vector<int8_t> in_q(in_n);
        for (size_t i = 0; i < in_n; i++)
            in_q[i] = (int8_t)(((i * 37u + 11u + (i / ((size_t)W * C ? (size_t)W * C : 1)) * 13u) & 0xFFu));
        size_t w_n = (size_t)OC * KH * KW * C;
        std::vector<int8_t> w_q(w_n, 0);
        for (int oc = 0; oc < OC; oc++) {
            int ic = oc % C;
            size_t wi = (((size_t)oc * KH + KH / 2) * KW + KW / 2) * C + ic;
            if (wi < w_n) w_q[wi] = 64; // real 1.0 with wscale=1/64
        }
        c.in_host = in_q.data(); c.in_bytes = in_n;
        c.w_host = w_q.data(); c.w_bytes = w_n;
        ConvRun r;
        int rc = run_conv_case(g_dev, g_xh, g_stream, c, r);
        if (rc != 0) {
            printf("SHAPE H=%d W=%d OH=%d OW=%d: FAIL reorder_size=%d(w=%u sdp=%u) reorder=%d "
                   "create=%d inst=%d launch=%d sync=%d\n",
                   H, W, OH, OW, r.reorder_size_rc, r.wsize, r.sdpsize, r.reorder_rc,
                   r.create_rc, r.inst_rc, r.launch_rc, r.sync_rc);
            if (r.create_rc != 0) nfail_create++; else nfail_other++;
            continue;
        }
        size_t out_n = (size_t)OH * OW * OC;
        int mism = 0, firstidx = -1;
        for (int oy = 0; oy < OH; oy++) {
            for (int ox = 0; ox < OW; ox++) {
                int iy = oy * S - P + KH / 2;
                int ix = ox * S - P + KW / 2;
                for (int oc = 0; oc < OC; oc++) {
                    int exp = 0;
                    int ic = oc % C; // weight nonzero at input channel oc%C (handles OC>C too)
                    if (iy >= 0 && iy < H && ix >= 0 && ix < W)
                        exp = (int)in_q[((size_t)iy * W + ix) * C + ic];
                    int got = (int)(int8_t)r.out[((size_t)oy * OW + ox) * OC + oc];
                    if (got != exp) {
                        if (mism == 0) firstidx = (int)(((size_t)oy * OW + ox) * OC + oc);
                        mism++;
                    }
                }
            }
        }
        if (mism) nfail_mismatch++;
        printf("SHAPE H=%d W=%d OH=%d OW=%d: create=%d inst=%d launch=%d sync=%d mism=%d/%zu "
               "avg=%.3fms min=%.3fms",
               H, W, OH, OW, r.create_rc, r.inst_rc, r.launch_rc, r.sync_rc, mism, out_n,
               r.avg_ms, r.min_ms);
        if (mism) {
            int idx = firstidx;
            printf(" first@%d got=%d", idx, (int)(int8_t)r.out[idx]);
        }
        printf("\n");
    }
    printf("SHAPE_SUMMARY fail_create=%d fail_other=%d fail_mismatch=%d\n",
           nfail_create, nfail_other, nfail_mismatch);
    return 0;
}

// ---------------------------------------------------------------------------
// half mode: int8 conv -> HALF out formula + act/ew + pure f16 conv + activation
// ---------------------------------------------------------------------------
static double for_round_int(double x) { return rha(x); }
struct HalfCase {
    const char *name;
    float xs_mul;          // xs[oc] = xs_mul (unless xs_peroc)
    bool xs_peroc;
    float xb;
    float cs;
    float out_scale;
    int act1, act2, ewop;
    float ews, ewb;
    float actscale;
    int out_dt;
    int xb_mode;           // 1 scalar, 2 per-oc array
};

static int mode_half(const std::map<std::string, std::string> &opts) {
    (void)opts;
    printf("== mode half: int8 conv -> HALF out formula / act / ew ==\n");
    const int H = 8, W = 8, C = 16, OC = 16;
    const int N = H * W * C;
    const int vals[] = {-128, -127, -64, -3, -1, 0, 1, 3, 5, 31, 63, 100, 127};
    const int nv = sizeof(vals) / sizeof(vals[0]);
    std::vector<int8_t> in_q(N);
    for (int i = 0; i < N; i++) in_q[i] = (int8_t)vals[i % nv];
    std::vector<int8_t> w_q((size_t)OC * C, 0);
    for (int oc = 0; oc < OC; oc++) w_q[(size_t)oc * C + (oc % C)] = 1; // identity, acc=in_q
    auto acc_at = [&](int pix, int oc) -> int {
        (void)pix;
        return (int)in_q[(size_t)pix * C + (oc % C)];
    };

    HalfCase cases[] = {
        // name        xs_mul peroc  xb    cs     outsc  a1 a2 ew  ews   ewb   acts  outdt  xbm
        {"base",       1.0f,  false, 0.0f, 1.0f,  1.0f,  0, 0, 0,  1.0f, 0.0f, 1.0f, DT_HALF, 1},
        {"frac",       0.3f,  false, 0.0f, 0.25f, 1.0f,  0, 0, 0,  1.0f, 0.0f, 1.0f, DT_HALF, 1},
        {"range",      2.0f,  false, 0.0f, 1.0f,  1.0f,  0, 0, 0,  1.0f, 0.0f, 1.0f, DT_HALF, 1},
        {"outscale4",  1.0f,  false, 0.0f, 1.0f,  4.0f,  0, 0, 0,  1.0f, 0.0f, 1.0f, DT_HALF, 1},
        {"cs.25os4",   1.0f,  false, 0.0f, 0.25f, 4.0f,  0, 0, 0,  1.0f, 0.0f, 1.0f, DT_HALF, 1},
        {"bias",       0.5f,  false, 3.0f, 0.25f, 1.0f,  0, 0, 0,  1.0f, 0.0f, 1.0f, DT_HALF, 1},
        {"xsarr",      1.0f,  true,  0.0f, 1.0f,  1.0f,  0, 0, 0,  1.0f, 0.0f, 1.0f, DT_HALF, 1},
        {"act1",       2.0f,  false, 0.0f, 1.0f,  1.0f,  1, 0, 0,  1.0f, 0.0f, 1.0f, DT_HALF, 1},
        {"act2sig",    2.0f,  false, 0.0f, 1.0f,  1.0f,  0, 1, 0,  1.0f, 0.0f, 1.0f, DT_HALF, 1},
        {"ewmax",      2.0f,  false, 0.0f, 1.0f,  1.0f,  0, 0, EW_MAX, 1.0f, 0.0f, 1.0f, DT_HALF, 1},
        {"ewmin",      2.0f,  false, 0.0f, 1.0f,  1.0f,  0, 0, EW_MIN, 1.0f, 127.0f, 1.0f, DT_HALF, 1},
        {"ewadd",      2.0f,  false, 0.0f, 1.0f,  1.0f,  0, 0, EW_ADD, 1.0f, 10.0f, 1.0f, DT_HALF, 1},
        {"combo",      2.0f,  false, 0.0f, 1.0f,  1.0f,  1, 0, EW_MIN, 1.0f, 127.0f, 1.0f, DT_HALF, 1},
        {"i8out_act1", 1.0f,  false, 0.0f, 1.0f,  1.0f,  1, 0, 0,  1.0f, 0.0f, 1.0f, DT_INT8, 1},
        {"i8out_act2", 1.0f,  false, 0.0f, 1.0f,  1.0f,  0, 1, 0,  1.0f, 0.0f, 1.0f, DT_INT8, 1},
        {"i8out_base", 1.0f,  false, 0.0f, 1.0f,  1.0f,  0, 0, 0,  1.0f, 0.0f, 1.0f, DT_INT8, 1},
    };
    std::vector<ConvRun> results;
    results.resize(sizeof(cases) / sizeof(cases[0]));
    for (size_t ci = 0; ci < results.size(); ci++) {
        const HalfCase &hc = cases[ci];
        ConvCfg c;
        c.H = H; c.W = W; c.C = C; c.OC = OC; c.KH = 1; c.KW = 1; c.S = 1; c.P = 0;
        c.in_dt = DT_INT8; c.w_dt = DT_INT8; c.out_dt = hc.out_dt; c.int8_path = true;
        // descriptors: deliberately in_scale=1, wscale=1, out_scale=hc.out_scale
        c.in_scale = 1.0f; c.out_scale = hc.out_scale;
        c.wscale.assign(OC, 1.0f);
        c.xs.assign(OC, hc.xs_mul);
        if (hc.xs_peroc)
            for (int oc = 0; oc < OC; oc++) c.xs[oc] = 0.25f * (float)(1 + (oc % 4));
        c.xb.assign(OC, hc.xb);
        c.xb[0] = hc.xb;
        if (hc.xb_mode == 2) {
            c.xb.resize(OC);
            for (int oc = 0; oc < OC; oc++) c.xb[oc] = (float)(oc - 8) * 0.5f;
        }
        c.ea[0] = 2; c.ea[1] = hc.xb_mode; c.ea[2] = hc.act1; c.ea[3] = hc.ewop;
        c.ea[4] = 1; c.ea[5] = 1; c.ea[6] = 1; c.ea[7] = hc.act2; c.ea[8] = 1; c.ea[9] = 1;
        c.ews = hc.ews; c.ewb = hc.ewb; c.acts = hc.actscale; c.cs = hc.cs; c.cb = 0.0f;
        c.in_host = in_q.data(); c.in_bytes = N;
        c.w_host = w_q.data(); c.w_bytes = w_q.size();
        c.iters = 1;
        int rc = run_conv_case(g_dev, g_xh, g_stream, c, results[ci]);
        printf("HALF case %-10s outdt=%d xs_mul=%.4g xs_peroc=%d xb=%.3g cs=%.3g outsc=%.3g "
               "a1=%d a2=%d ew=%d ews=%.3g ewb=%.3g: rc=%d reorder_size=%d create=%d inst=%d "
               "launch=%d sync=%d\n",
               hc.name, hc.out_dt, hc.xs_mul, (int)hc.xs_peroc, hc.xb, hc.cs, hc.out_scale,
               hc.act1, hc.act2, hc.ewop, hc.ews, hc.ewb, rc, results[ci].reorder_size_rc,
               results[ci].create_rc, results[ci].inst_rc, results[ci].launch_rc,
               results[ci].sync_rc);
    }

    // Compare HALF-out cases against candidate formulas
    std::vector<double> accs((size_t)H * W * OC);
    for (int p = 0; p < H * W; p++)
        for (int oc = 0; oc < OC; oc++) accs[(size_t)p * OC + oc] = acc_at(p, oc);
    for (size_t ci = 0; ci < results.size(); ci++) {
        const HalfCase &hc = cases[ci];
        const ConvRun &r = results[ci];
        if (r.create_rc != 0 || r.out.size() != (size_t)H * W * OC * (hc.out_dt == DT_HALF ? 2 : 1))
            continue;
        if (hc.out_dt == DT_INT8) continue;
        int mism[6] = {0, 0, 0, 0, 0, 0};
        int nonint = 0, out_of_s8 = 0;
        double maxabs = 0;
        char firstinfo[256] = {0};
        for (int p = 0; p < H * W; p++) {
            for (int oc = 0; oc < OC; oc++) {
                double acc = accs[(size_t)p * OC + oc];
                double xs = hc.xs_peroc ? (0.25 * (1 + (oc % 4))) : hc.xs_mul;
                double xb = hc.xb_mode == 2 ? ((oc - 8) * 0.5) : hc.xb;
                double F1 = (acc * xs + xb) * hc.cs;
                double F2 = F1 * hc.out_scale;
                double F3 = (double)clamp_i8(rha(F1)) * hc.out_scale; // clamp_s8 then *out_scale
                double F4 = for_round_int(F1);
                double F5 = acc * xs * hc.cs + xb;
                double F6 = (double)clamp_i8(rha(F1));
                double cand[6] = {F1, F2, F3, F4, F5, F6};
                uint16_t got_u;
                memcpy(&got_u, &r.out[((size_t)p * OC + oc) * 2], 2);
                double got = h2f(got_u);
                if (fabs(F1 - rha(F1)) > 1e-9) { if (mism[0]==0) nonint++; }
                if (F1 > 127.5 || F1 < -128.5) out_of_s8++;
                if (fabs(got) > maxabs) maxabs = fabs(got);
                for (int k = 0; k < 6; k++) {
                    uint16_t cu = f2h((float)cand[k]);
                    if (cu != got_u) mism[k]++;
                }
                if (!firstinfo[0] && (f2h((float)F1) != got_u)) {
                    snprintf(firstinfo, sizeof firstinfo, " first acc=%d got=%.6g F1=%.6g F2=%.6g",
                             (int)acc, got, F1, F2);
                }
            }
        }
        printf("  HALF_CMP %-10s: mism[F1=(acc*xs+xb)*cs:%d F2=F1*outsc:%d F3=clamp_s8(rha(F1))*outsc:%d "
               "F4=rha_int(F1):%d F5=acc*xs*cs+xb:%d F6=clamp_s8(rha(F1)):%d] nonint=%d out|s8|=%d "
               "maxabs=%.4g%s\n",
               hc.name, mism[0], mism[1], mism[2], mism[3], mism[4], mism[5], nonint,
               out_of_s8, maxabs, firstinfo);
        if (ci == 0) print_sdp("base", r.sdp);
    }
    // Compare act/ew HALF cases vs range baseline
    int idx_range = -1;
    for (size_t ci = 0; ci < results.size(); ci++) if (!strcmp(cases[ci].name, "range")) idx_range = (int)ci;
    if (idx_range >= 0 && results[idx_range].create_rc == 0) {
        const ConvRun &rb = results[idx_range];
        for (size_t ci = 0; ci < results.size(); ci++) {
            const HalfCase &hc = cases[ci];
            const ConvRun &r = results[ci];
            if (hc.out_dt != DT_HALF || hc.act1 == 0 && hc.act2 == 0 && hc.ewop == 0) continue;
            if (r.create_rc != 0) { printf("  HALF_ACT %-10s create_fail rc=%d\n", hc.name, r.create_rc); continue; }
            int ndiff = 0, nzero = 0, nclamp127 = 0, nclampm128 = 0;
            double maxd = 0;
            for (size_t i = 0; i + 1 < r.out.size(); i += 2) {
                uint16_t b, g;
                memcpy(&b, &rb.out[i], 2);
                memcpy(&g, &r.out[i], 2);
                if (b != g) ndiff++;
                float gf = h2f(g);
                if (gf == 0.0f) nzero++;
                if (gf == 127.0f) nclamp127++;
                if (gf == -128.0f) nclampm128++;
                double d = fabs((double)gf - (double)h2f(b));
                if (d > maxd) maxd = d;
            }
            printf("  HALF_ACT %-10s vs range-baseline: diff=%d/%zu maxd=%.4g zeros=%d v127=%d vm128=%d\n",
                   hc.name, ndiff, r.out.size() / 2, maxd, nzero, nclamp127, nclampm128);
        }
    }
    // int8-out act ignore check (opposite-sign data)
    int idx_i8b = -1;
    for (size_t ci = 0; ci < results.size(); ci++) if (!strcmp(cases[ci].name, "i8out_base")) idx_i8b = (int)ci;
    if (idx_i8b >= 0 && results[idx_i8b].create_rc == 0) {
        const ConvRun &rb = results[idx_i8b];
        int neg = 0;
        for (size_t i = 0; i < rb.out.size(); i++) if ((int8_t)rb.out[i] < 0) neg++;
        printf("  I8OUT_BASE bytes=%zu neg=%d (opposite-sign check)\n", rb.out.size(), neg);
        for (size_t ci = 0; ci < results.size(); ci++) {
            if (cases[ci].out_dt != DT_INT8 || ci == (size_t)idx_i8b) continue;
            const ConvRun &r = results[ci];
            if (r.create_rc != 0) { printf("  I8OUT_ACT %-10s create_fail rc=%d\n", cases[ci].name, r.create_rc); continue; }
            int ndiff = 0;
            for (size_t i = 0; i < r.out.size() && i < rb.out.size(); i++)
                if (r.out[i] != rb.out[i]) ndiff++;
            printf("  I8OUT_ACT %-10s vs i8out_base: diff=%d/%zu\n", cases[ci].name, ndiff, r.out.size());
        }
    }

    // ---- pure f16 conv: baseline vs act1=RELU ----
    {
        const int FH = 4, FW = 8, FC = 16;
        std::vector<uint16_t> in_h(FH * FW * FC);
        float fv[] = {-5.5f, -3.0f, -1.0f, -0.25f, 0.0f, 0.25f, 1.0f, 3.0f, 5.5f, 100.0f, -100.0f};
        int nfv = sizeof(fv) / sizeof(fv[0]);
        for (size_t i = 0; i < in_h.size(); i++) in_h[i] = f2h(fv[i % nfv]);
        std::vector<uint16_t> w_h((size_t)FC * FC, 0);
        for (int oc = 0; oc < FC; oc++) w_h[(size_t)oc * FC + oc] = f2h(1.0f);
        ConvCfg c;
        c.H = FH; c.W = FW; c.C = FC; c.OC = FC; c.KH = 1; c.KW = 1; c.S = 1; c.P = 0;
        c.in_dt = DT_HALF; c.w_dt = DT_HALF; c.out_dt = DT_HALF; c.int8_path = false;
        c.in_host = in_h.data(); c.in_bytes = in_h.size() * 2;
        c.w_host = w_h.data(); c.w_bytes = w_h.size() * 2;
        for (int i = 0; i < 10; i++) c.ea[i] = 0;
        ConvRun r0, r1;
        int rc0 = run_conv_case(g_dev, g_xh, g_stream, c, r0);
        int base_mism = 0;
        if (rc0 == 0) {
            for (size_t i = 0; i < in_h.size(); i++) {
                uint16_t g;
                memcpy(&g, &r0.out[i * 2], 2);
                if (g != in_h[i]) base_mism++;
            }
        }
        printf("  F16_CONV base: rc=%d create=%d inst=%d launch=%d sync=%d mism_vs_input=%d/%zu\n",
               rc0, r0.create_rc, r0.inst_rc, r0.launch_rc, r0.sync_rc, base_mism, in_h.size());
        c.ea[2] = 1; // act1Op = RELU
        int rc1 = run_conv_case(g_dev, g_xh, g_stream, c, r1);
        int diff = 0;
        if (rc1 == 0 && rc0 == 0) {
            for (size_t i = 0; i < r0.out.size(); i++) if (r0.out[i] != r1.out[i]) diff++;
        }
        printf("  F16_CONV act1=RELU: rc=%d create=%d inst=%d launch=%d sync=%d diff_vs_base=%d/%zu\n",
               rc1, r1.create_rc, r1.inst_rc, r1.launch_rc, r1.sync_rc, diff, r0.out.size());
    }

    // ---- Activation HALF RELU(4) standalone ----
    {
        const int N = 16;
        float fv[N] = {-10.f, -3.5f, -1.f, -0.0f, 0.f, 0.5f, 1.f, 3.5f, 10.f, 127.f, -127.f, -0.5f, 2.f, 7.f, -7.f, 100.f};
        std::vector<uint16_t> in_h(N), out_h(N, 0);
        for (int i = 0; i < N; i++) in_h[i] = f2h(fv[i]);
        buf_t bin, bout;
        void *id = nullptr, *od = nullptr, *sub = nullptr, *exec = nullptr;
        int rc = -99;
        if (!buf_alloc(g_dev, &bin, N * 2, "act_in") && !buf_alloc(g_dev, &bout, N * 2, "act_out")) {
            buf_write(&bin, in_h.data(), N * 2);
            buf_fill(&bout, 0, N * 2);
            A->create_desc(&id); A->create_desc(&od);
            int dims[4] = {1, 1, 1, N};
            A->set_desc(id, dims, 4, LAYOUT_NHWC, DT_HALF, 0, std::string("act_in"));
            A->set_desc(od, dims, 4, LAYOUT_NHWC, DT_HALF, 0, std::string("act_out"));
            A->sub_create(&sub, g_dev, nullptr);
            rc = A->activation(g_xh, sub, env_int("ACT_L2B", 0x100000), id, (void *)bin.va, od, (void *)bout.va, 4, env_int("ACT_LAST", 0));
            if (rc == 0) {
                midaSubgraphExecParams ep; memset(&ep, 0, sizeof ep);
                int ir = A->sub_instantiate(&exec, sub, &ep);
                if (ir == 0) {
                    midaLaunchConfig lc; memset(&lc, 0, sizeof lc);
                    lc.cu_num = 2; lc.performance_level = 2; lc.ddr_ratio = 1.0f; lc.fw_timeout = 10000;
                    lc.name = "probe2_act";
                    int lr = A->stream_launch(exec, &lc, g_stream);
                    int sr = lr == 0 ? A->stream_sync(g_stream) : lr;
                    if (lr == 0 && sr == 0) buf_read(&bout, out_h.data(), N * 2);
                    else rc = lr ? lr : sr;
                } else rc = ir;
            }
        }
        int mism = 0;
        for (int i = 0; i < N; i++) {
            float exp = fv[i] > 0 ? fv[i] : 0.0f;
            if (out_h[i] != f2h(exp)) mism++;
        }
        printf("  ACT_HALF_RELU4: create=%d mism=%d/%d (in[-10..100] -> max(x,0)) in_va=%llx out_va=%llx in_cpu=%p out_cpu=%p\n",
               rc, mism, N, (unsigned long long)bin.va, (unsigned long long)bout.va, bin.cpu, bout.cpu);
        if (rc == 0) {
            // verify output buffer readback works and fill actually writes
            buf_read(&bout, out_h.data(), N * 2);
            printf("  ACT_AFTER_FIRST vals:");
            for (int i = 0; i < N; i++) printf(" %.3g", h2f(out_h[i]));
            printf("\n");
            for (int rep = 1; rep <= 3; rep++) {
                uint16_t chk[2]; buf_read(&bout, chk, 4);
                midaLaunchConfig lc; memset(&lc, 0, sizeof lc);
                lc.cu_num = 2; lc.performance_level = 2; lc.ddr_ratio = 1.0f; lc.fw_timeout = 10000;
                lc.name = "probe2_act";
                int lr = A->stream_launch(exec, &lc, g_stream);
                int sr = lr == 0 ? A->stream_sync(g_stream) : lr;
                if (lr == 0 && sr == 0) {
                    buf_read(&bout, out_h.data(), N * 2);
                    int m2 = 0, ident = 0;
                    for (int i = 0; i < N; i++) {
                        float exp = fv[i] > 0 ? fv[i] : 0.0f;
                        if (out_h[i] != f2h(exp)) m2++;
                        if (out_h[i] == in_h[i]) ident++;
                    }
                    printf("  ACT_REP_NOFILL rep=%d prechk=0x%04x launch=%d sync=%d mism=%d/%d ident=%d/%d vals:",
                           rep, chk[0], lr, sr, m2, N, ident, N);
                    for (int i = 0; i < N; i++) printf(" %.3g", h2f(out_h[i]));
                    printf("\n");
                } else printf("  ACT_REP_NOFILL rep=%d launch=%d sync=%d\n", rep, lr, sr);
            }
            for (int rep = 1; rep <= 3; rep++) {
                buf_fill(&bout, 0x5A, N * 2);
                uint16_t chk[2]; buf_read(&bout, chk, 4);
                midaLaunchConfig lc; memset(&lc, 0, sizeof lc);
                lc.cu_num = 2; lc.performance_level = 2; lc.ddr_ratio = 1.0f; lc.fw_timeout = 10000;
                lc.name = "probe2_act";
                int lr = A->stream_launch(exec, &lc, g_stream);
                int sr = lr == 0 ? A->stream_sync(g_stream) : lr;
                if (lr == 0 && sr == 0) {
                    buf_read(&bout, out_h.data(), N * 2);
                    int m2 = 0, ident = 0;
                    for (int i = 0; i < N; i++) {
                        float exp = fv[i] > 0 ? fv[i] : 0.0f;
                        if (out_h[i] != f2h(exp)) m2++;
                        if (out_h[i] == in_h[i]) ident++;
                    }
                    printf("  ACT_REPEAT rep=%d fillchk=0x%04x launch=%d sync=%d mism=%d/%d ident=%d/%d vals:",
                           rep, chk[0], lr, sr, m2, N, ident, N);
                    for (int i = 0; i < N; i++) printf(" %.3g", h2f(out_h[i]));
                    printf("\n");
                } else printf("  ACT_REPEAT rep=%d launch=%d sync=%d\n", rep, lr, sr);
            }
            // fresh sub+exec launch test: destroy original first
            if (exec) { A->sub_exec_destroy(exec); exec = nullptr; }
            if (sub) { A->sub_destroy(sub); sub = nullptr; }
            for (int fr = 1; fr <= 3; fr++) {
                void *sub2 = nullptr, *exec2 = nullptr;
                buf_fill(&bout, 0x5A, N * 2);
                int sc2 = A->sub_create(&sub2, g_dev, nullptr);
                int c2 = sc2 == 0 ? A->activation(g_xh, sub2, env_int("ACT_L2B", 0x100000), id, (void *)bin.va, od, (void *)bout.va, 4, env_int("ACT_LAST", 0)) : -1;
                midaSubgraphExecParams ep2; memset(&ep2, 0, sizeof ep2);
                int i2 = c2 == 0 ? A->sub_instantiate(&exec2, sub2, &ep2) : -1;
                midaLaunchConfig lc; memset(&lc, 0, sizeof lc);
                lc.cu_num = 2; lc.performance_level = 2; lc.ddr_ratio = 1.0f; lc.fw_timeout = 10000;
                lc.name = "probe2_act";
                int lr = i2 == 0 ? A->stream_launch(exec2, &lc, g_stream) : -1;
                int sr = lr == 0 ? A->stream_sync(g_stream) : lr;
                int m2 = -1;
                if (lr == 0 && sr == 0) {
                    buf_read(&bout, out_h.data(), N * 2);
                    m2 = 0;
                    for (int i = 0; i < N; i++) {
                        float exp = fv[i] > 0 ? fv[i] : 0.0f;
                        if (out_h[i] != f2h(exp)) m2++;
                    }
                }
                printf("  ACT_FRESH fr=%d sub_create=%d create=%d inst=%d launch=%d sync=%d mism=%d/%d vals:",
                       fr, sc2, c2, i2, lr, sr, m2, N);
                if (lr == 0 && sr == 0) for (int i = 0; i < N; i++) printf(" %.3g", h2f(out_h[i]));
                printf("\n");
                if (exec2) A->sub_exec_destroy(exec2);
                if (sub2) A->sub_destroy(sub2);
            }
        }
        if (exec) A->sub_exec_destroy(exec);
        if (sub) A->sub_destroy(sub);
        if (id) A->destroy_desc(id);
        if (od) A->destroy_desc(od);
        if (bin.mem) A->mem_free(bin.mem);
        if (bout.mem) A->mem_free(bout.mem);
    }
    return 0;
}


// ---------------------------------------------------------------------------
// asym mode: input zero-point (1x1 & 3x3 pad1; INT8/UINT8)
// ---------------------------------------------------------------------------
static void compare_conv_i8(const char *tag, const std::vector<int8_t> &in_q, int H, int W, int C,
                            int OC, int KH, int KW, int P, const std::vector<int8_t> &w_q,
                            double scale_fac, double zp, const ConvRun &r,
                            const std::vector<uint8_t> &sdp) {
    if (r.create_rc != 0 || r.out.size() != (size_t)H * W * OC) {
        printf("ASYM %-18s FAIL create=%d reorder_size=%d reorder=%d inst=%d launch=%d sync=%d\n",
               tag, r.create_rc, r.reorder_size_rc, r.reorder_rc, r.inst_rc, r.launch_rc, r.sync_rc);
        return;
    }
    int mism_sym = 0, mism_zp = 0, mism_pad = 0, mism_padfill2 = 0;
    int mism_sym_border = 0, mism_pad_border = 0, first_seen = 0, first_border = 0;
    for (int oy = 0; oy < H; oy++) {
        for (int ox = 0; ox < W; ox++) {
            bool border = (oy < P || oy >= H - P || ox < P || ox >= W - P);
            for (int oc = 0; oc < OC; oc++) {
                double sum = 0;
                for (int ky = 0; ky < KH; ky++)
                    for (int kx = 0; kx < KW; kx++) {
                        int iy = oy - P + ky, ix = ox - P + kx;
                        if (iy < 0 || iy >= H || ix < 0 || ix >= W) continue;
                        for (int ic = 0; ic < C; ic++)
                            sum += (double)in_q[((size_t)iy * W + ix) * C + ic] *
                                   (double)w_q[(((size_t)oc * KH + ky) * KW + kx) * C + ic];
                    }
                double e_sym = (double)clamp_i8(rne(sum * scale_fac));
                double sum_zp = 0, sum_padfill = 0, sum_pad_zp = 0;
                for (int ky = 0; ky < KH; ky++)
                    for (int kx = 0; kx < KW; kx++) {
                        int iy = oy - P + ky, ix = ox - P + kx;
                        bool inb = (iy >= 0 && iy < H && ix >= 0 && ix < W);
                        for (int ic = 0; ic < C; ic++) {
                            double wv = (double)w_q[(((size_t)oc * KH + ky) * KW + kx) * C + ic];
                            double qv = inb ? (double)in_q[((size_t)iy * W + ix) * C + ic] : zp;
                            if (inb) sum_zp += ((double)in_q[((size_t)iy * W + ix) * C + ic] - zp) * wv;
                            sum_padfill += qv * wv;
                            sum_pad_zp += (qv - zp) * wv;
                        }
                    }
                double e_zp2 = (double)clamp_i8(rne(sum_zp * scale_fac));
                double e_padfill = (double)clamp_i8(rne(sum_padfill * scale_fac));
                double e_padzp = (double)clamp_i8(rne(sum_pad_zp * scale_fac));
                int got = (int8_t)r.out[((size_t)oy * W + ox) * OC + oc];
                if (got != (int)e_sym) { mism_sym++; if (border) mism_sym_border++;
                    if (!first_seen) { first_seen = 1;
                        printf("  %s firstdiff_sym oy=%d ox=%d oc=%d got=%d exp_sym=%.0f exp_zp=%.0f exp_padfill=%.0f exp_padzp=%.0f\n",
                               tag, oy, ox, oc, got, e_sym, e_zp2, e_padfill, e_padzp); } }
                if (got != (int)e_zp2) mism_zp++;
                if (got != (int)e_padfill) { mism_pad++; if (border) mism_pad_border++;
                    if (!first_border && border) { first_border = 1;
                        printf("  %s firstdiff_pad oy=%d ox=%d oc=%d got=%d exp_sym=%.0f exp_padfill=%.0f\n",
                               tag, oy, ox, oc, got, e_sym, e_padfill); } }
                if (got != (int)e_padzp) mism_padfill2++;
            }
        }
    }
    printf("ASYM %-18s rc0 create=%d inst=%d launch=%d sync=%d mism_sym=%d(border=%d) mism_zp=%d mism_padfill=%d(border=%d) mism_padzp=%d /%zu\n",
           tag, r.create_rc, r.inst_rc, r.launch_rc, r.sync_rc, mism_sym, mism_sym_border,
           mism_zp, mism_pad, mism_pad_border, mism_padfill2, (size_t)H * W * OC);
    (void)sdp;
}

static int mode_asym(const std::map<std::string, std::string> &opts) {
    (void)opts;
    printf("== mode asym: input zero-point ==\n");
    const int H = 8, W = 8, C = 16, OC = 16;
    const int N = H * W * C;
    std::vector<int8_t> in_q(N);
    for (int i = 0; i < N; i++) {
        int v = ((i * 29 + (i / C) * 7 + 5) % 256);
        in_q[i] = (int8_t)(v - 128);
    }
    std::vector<uint8_t> in_u8(N);
    for (int i = 0; i < N; i++) in_u8[i] = (uint8_t)((i * 29 + (i / C) * 7 + 5) % 256);

    // --- 1x1 identity, w_q=16, per-tensor scales in/out=1/32, w=1/64 ---
    // out_q = RHA(acc * xs * cs) with xs=in_scale*wscale=1/2048, cs=32 -> acc/64; acc=q*16 -> q/4.
    // asym zp=-128: (q+128)/4.
    {
        std::vector<int8_t> w_q((size_t)OC * C, 0);
        for (int oc = 0; oc < OC; oc++) w_q[(size_t)oc * C + oc] = 16;
        ConvCfg c;
        c.H = H; c.W = W; c.C = C; c.OC = OC; c.KH = 1; c.KW = 1; c.S = 1; c.P = 0;
        c.in_dt = DT_INT8; c.w_dt = DT_INT8; c.out_dt = DT_INT8; c.int8_path = true;
        base_i8_cfg(c);
        c.in_host = in_q.data(); c.in_bytes = N;
        c.w_host = w_q.data(); c.w_bytes = w_q.size();
        // symmetric baseline
        ConvRun rs;
        run_conv_case(g_dev, g_xh, g_stream, c, rs);
        compare_conv_i8("1x1_sym", in_q, H, W, C, OC, 1, 1, 0, w_q, 1.0 / 64.0 * (16.0 / 16.0) / 1.0, 0.0, rs, rs.sdp);
        // Better compute scale_fac = w_q * in_scale * wscale * cs = 16*(1/32)*(1/64)*32 = 1/4.
        // compare_conv_i8 assumes scale_fac multiplies sum(q*w_q), so pass 1/64.
        for (int zpd : {DT_INT32, DT_INT8}) {
            ConvCfg ca = c;
            ca.in_asym = true; ca.in_zp_val = -128; ca.in_zp_dtype = zpd;
            ConvRun ra;
            run_conv_case(g_dev, g_xh, g_stream, ca, ra);
            char tag[64];
            snprintf(tag, sizeof tag, "1x1_zp-128_%s", zpd == DT_INT32 ? "i32" : "i8");
            compare_conv_i8(tag, in_q, H, W, C, OC, 1, 1, 0, w_q, 1.0 / 64.0, -128.0, ra, ra.sdp);
            { int nd=0, fd=-1; for (size_t i=0;i<rs.sdp.size()&&i<ra.sdp.size();i++) if (rs.sdp[i]!=ra.sdp[i]) { nd++; if(fd<0) fd=(int)i; }
              printf("  SDP_DIFF sym-vs-%s: bytes=%d/%zu first=%d\n", tag, nd, rs.sdp.size(), fd); }
        }
    }
    // --- 3x3 pad1 all-ones w_q=4, wscale=1/64, in/out scale=1/32 ---
    // out = RHA( sum(q*w_q) * (1/32)*(1/64)*32 ) = RHA(4*sum/64) = RHA(sum/16).
    {
        std::vector<int8_t> w_q((size_t)OC * 3 * 3 * C, 4);
        ConvCfg c;
        c.H = H; c.W = W; c.C = C; c.OC = OC; c.KH = 3; c.KW = 3; c.S = 1; c.P = 1;
        c.in_dt = DT_INT8; c.w_dt = DT_INT8; c.out_dt = DT_INT8; c.int8_path = true;
        base_i8_cfg(c);
        c.in_host = in_q.data(); c.in_bytes = N;
        c.w_host = w_q.data(); c.w_bytes = w_q.size();
        ConvRun rs;
        run_conv_case(g_dev, g_xh, g_stream, c, rs);
        compare_conv_i8("3x3p1_sym", in_q, H, W, C, OC, 3, 3, 1, w_q, 1.0 / 64.0, 0.0, rs, rs.sdp);
        ConvCfg ca = c;
        ca.in_asym = true; ca.in_zp_val = -128; ca.in_zp_dtype = DT_INT32;
        ConvRun ra;
        run_conv_case(g_dev, g_xh, g_stream, ca, ra);
        compare_conv_i8("3x3p1_zp-128", in_q, H, W, C, OC, 3, 3, 1, w_q, 1.0 / 64.0, -128.0, ra, ra.sdp);
        { int nd=0, fd=-1; for (size_t i=0;i<rs.sdp.size()&&i<ra.sdp.size();i++) if (rs.sdp[i]!=ra.sdp[i]) { nd++; if(fd<0) fd=(int)i; }
          printf("  SDP_DIFF 3x3 sym-vs-zp-128: bytes=%d/%zu first=%d\n", nd, rs.sdp.size(), fd); }
    }
    // --- UINT8 input 1x1 identity w_q=16, sym vs asym zp=128 ---
    {
        std::vector<int8_t> w_q((size_t)OC * C, 0);
        for (int oc = 0; oc < OC; oc++) w_q[(size_t)oc * C + oc] = 16;
        // Compare UINT8 input via output values: real in = q*in_scale (sym) vs (q-128)*in_scale (asym).
        for (int mode = 0; mode < 3; mode++) {
            ConvCfg c;
            c.H = H; c.W = W; c.C = C; c.OC = OC; c.KH = 1; c.KW = 1; c.S = 1; c.P = 0;
            c.in_dt = DT_UINT8; c.w_dt = DT_INT8; c.out_dt = DT_INT8; c.int8_path = true;
            base_i8_cfg(c);
            c.in_host = in_u8.data(); c.in_bytes = N;
            c.w_host = w_q.data(); c.w_bytes = w_q.size();
            if (mode == 1) { c.in_asym = true; c.in_zp_val = 128; c.in_zp_dtype = DT_INT32; }
            if (mode == 2) { c.in_asym = true; c.in_zp_val = 128; c.in_zp_dtype = DT_UINT8; }
            ConvRun r;
            run_conv_case(g_dev, g_xh, g_stream, c, r);
            if (r.create_rc != 0 || r.out.size() != (size_t)H * W * OC) {
                printf("ASYM U8_%-8s FAIL create=%d reorder_size=%d inst=%d launch=%d sync=%d\n",
                       mode == 0 ? "sym" : (mode == 1 ? "zp128i32" : "zp128u8"),
                       r.create_rc, r.reorder_size_rc, r.inst_rc, r.launch_rc, r.sync_rc);
                continue;
            }
            int mism_sym = 0, mism_asym = 0;
            double zp = (mode == 0) ? 0.0 : 128.0;
            for (int p = 0; p < H * W; p++) {
                for (int oc = 0; oc < OC; oc++) {
                    int q = (int)in_u8[(size_t)p * C + oc];
                    int e_sym = clamp_i8(rne((double)q * 0.25));
                    int e_zp = clamp_i8(rne(((double)q - zp) * 0.25));
                    int got = (int8_t)r.out[(size_t)p * OC + oc];
                    if (got != e_sym) mism_sym++;
                    if (got != e_zp) mism_asym++;
                }
            }
            printf("ASYM U8_%-10s create=%d inst=%d launch=%d sync=%d mism_q/4=%d mism_(q-zp)/4=%d\n",
                   mode == 0 ? "sym" : (mode == 1 ? "zp128i32" : "zp128u8"),
                   r.create_rc, r.inst_rc, r.launch_rc, r.sync_rc, mism_sym, mism_asym);
            print_sdp(mode == 0 ? "U8_sym" : (mode == 1 ? "U8_zp128i32" : "U8_zp128u8"), r.sdp);
        }
    }
    return 0;
}

// ---------------------------------------------------------------------------
// u8formula mode: UINT8 input + INT8 weight formula, out UINT8/INT8/HALF, asym zp
// ---------------------------------------------------------------------------
static void mode_u8formula(const std::map<std::string, std::string> &opts) {
    (void)opts;
    printf("== mode u8formula: UINT8 input + INT8 weight exact formula ==\n");
    const int H = 4, W = 16, C = 4, OC = 4;
    const int N = H * W * C;
    std::vector<uint8_t> in_u(N);
    for (int p = 0; p < H * W; p++)
        for (int ic = 0; ic < C; ic++) {
            static const int pat[16] = {0, 1, 2, 3, 7, 63, 100, 126, 127, 128, 129, 200, 254, 255, 5, 250};
            in_u[(size_t)p * C + ic] = (uint8_t)((pat[(p * 4 + ic) % 16] + ic * 13) & 0xFF);
        }
    // weights: oc0 sum all +1; oc1 sum all -1; oc2 o=0 (1,0,0,0); oc3 mixed (1,-2,3,-1)
    const int8_t w_q[16] = {1, 1, 1, 1,  -1, -1, -1, -1,  1, 0, 0, 0,  1, -2, 3, -1};
    const float xs_val[OC] = {0.5f, 0.5f, 1.5f, 0.25f};

    auto run1x1 = [&](int out_dt, bool asym, const char *tag) {
        ConvCfg c;
        c.H = H; c.W = W; c.C = C; c.OC = OC; c.KH = 1; c.KW = 1; c.S = 1; c.P = 0;
        c.in_dt = DT_UINT8; c.w_dt = DT_INT8; c.out_dt = out_dt; c.int8_path = true;
        base_i8_cfg(c);
        c.in_scale = 1.0f; c.out_scale = 1.0f;
        c.wscale.assign(OC, 1.0f);
        c.xs.assign(xs_val, xs_val + OC);
        c.xb.assign(OC, 0.0f);
        c.cs = 1.0f; c.cb = 0.0f;
        if (asym) { c.in_asym = true; c.in_zp_val = 128; c.in_zp_dtype = DT_UINT8; }
        c.in_host = in_u.data(); c.in_bytes = N;
        c.w_host = w_q; c.w_bytes = sizeof(w_q);
        ConvRun r;
        run_conv_case(g_dev, g_xh, g_stream, c, r);
        const size_t out_need = (size_t)H * W * OC * (out_dt == DT_HALF ? 2 : 1);
        if (r.create_rc != 0 || r.out.size() != out_need) {
            printf("U8F %-18s FAIL create=%d reorder_size=%d reorder=%d inst=%d launch=%d sync=%d outsz=%zu need=%zu\n",
                   tag, r.create_rc, r.reorder_size_rc, r.reorder_rc, r.inst_rc, r.launch_rc, r.sync_rc, r.out.size(), out_need);
            return;
        }
        int mism = 0, mism_alt = 0, first = 0, ties = 0, hi = 0, lo = 0, neg = 0;
        for (int p = 0; p < H * W; p++)
            for (int oc = 0; oc < OC; oc++) {
                int acc = 0;
                for (int ic = 0; ic < C; ic++)
                    acc += (int)in_u[(size_t)p * C + ic] * (int)w_q[oc * C + ic];
                double f = (double)acc * xs_val[oc] * 1.0;
                double fr = f - floor(f);
                if (fabs(fr - 0.5) < 1e-9) ties++;
                int exp, alt;
                if (out_dt == DT_UINT8) {
                    exp = clamp_u8(rne(f));
                    alt = clamp_u8(rha(f));
                } else if (out_dt == DT_INT8) {
                    exp = clamp_i8(rne(f));
                    alt = clamp_i8(rha(f));
                } else {
                    uint16_t got_u = (uint16_t)(r.out[((size_t)p * OC + oc) * 2] |
                                                (r.out[((size_t)p * OC + oc) * 2 + 1] << 8));
                    float exp_f = (float)f;
                    uint16_t exp_h = f2h(exp_f);
                    if (got_u != exp_h) {
                        mism++;
                        if (!first) { first = 1; printf("  U8F %s firstdiff p=%d oc=%d acc=%d f=%.6g got=%.6g exp=%.6g\n", tag, p, oc, acc, f, h2f(got_u), h2f(exp_h)); }
                    }
                    if ((p * OC + oc) < 8) printf("  U8F %s p=%d oc=%d acc=%d f=%.6g got=%.6g exp=%.6g\n", tag, p, oc, acc, f, h2f(got_u), h2f(exp_h));
                    continue;
                }
                if (out_dt == DT_UINT8 && exp == 255) hi++;
                if (out_dt == DT_UINT8 && exp == 0) lo++;
                if (out_dt == DT_INT8 && exp == -128) neg++;
                int got = 0;
                if (out_dt == DT_UINT8) got = (int)r.out[(size_t)p * OC + oc];
                else got = (int8_t)r.out[(size_t)p * OC + oc];
                if (got != exp) { mism++; if (!first) { first = 1; printf("  U8F %s firstdiff p=%d oc=%d acc=%d f=%.6g got=%d exp=%d\n", tag, p, oc, acc, f, got, exp); } }
                if (got != alt) mism_alt++;
                if (out_dt == DT_UINT8 && (p * OC + oc) < 12)
                    printf("  U8F %s p=%d oc=%d in0=%u acc=%d f=%.4g got=%d exp=%d\n",
                           tag, p, oc, in_u[(size_t)p * C], acc, f, got, exp);
            }
        printf("U8F1x1 %-16s create=%d inst=%d launch=%d sync=%d mism=%d mism_rha=%d ties=%d hi255=%d lo0=%d neg128=%d /%d\n",
               tag, r.create_rc, r.inst_rc, r.launch_rc, r.sync_rc, mism, mism_alt, ties, hi, lo, neg, H * W * OC);
    };
    run1x1(DT_UINT8, false, "u8out_sym");
    run1x1(DT_UINT8, true,  "u8out_zp128");
    run1x1(DT_INT8,  false, "i8out_sym");
    run1x1(DT_HALF,  false, "halfout_sym");

    // 3x3 pad1 border: UINT8 input all 200, w top-left corner on ic0 = 1, asym zp=128
    // interior check: center weight on ic0 = 1 for oc1
    {
        const int H3 = 4, W3 = 4, C3 = 4, OC3 = 4;
        std::vector<uint8_t> in3((size_t)H3 * W3 * C3);
        for (size_t i = 0; i < in3.size(); i++) in3[i] = (uint8_t)(200 + (i % C3));
        std::vector<int8_t> w3((size_t)OC3 * 9 * C3, 0);
        // oc0: top-left weight ic0=1; oc1: center weight ic0=1; oc2: all 9 weights ic0=1; oc3: bottom-right ic3=-1
        w3[((size_t)0 * 9 + 0) * C3 + 0] = 1;
        w3[((size_t)1 * 9 + 4) * C3 + 0] = 1;
        for (int k = 0; k < 9; k++) w3[((size_t)2 * 9 + k) * C3 + 0] = 1;
        w3[((size_t)3 * 9 + 8) * C3 + 3] = -1;
        for (int mode = 0; mode < 2; mode++) {
            ConvCfg c;
            c.H = H3; c.W = W3; c.C = C3; c.OC = OC3; c.KH = 3; c.KW = 3; c.S = 1; c.P = 1;
            c.in_dt = DT_UINT8; c.w_dt = DT_INT8; c.out_dt = DT_UINT8; c.int8_path = true;
            base_i8_cfg(c);
            c.in_scale = 1.0f; c.out_scale = 1.0f;
            c.wscale.assign(OC3, 1.0f);
            c.xs.assign(OC3, 1.0f);
            c.xb.assign(OC3, 0.0f);
            c.cs = 1.0f; c.cb = 0.0f;
            if (mode) { c.in_asym = true; c.in_zp_val = 128; c.in_zp_dtype = DT_UINT8; }
            c.in_host = in3.data(); c.in_bytes = in3.size();
            c.w_host = w3.data(); c.w_bytes = w3.size();
            ConvRun r;
            run_conv_case(g_dev, g_xh, g_stream, c, r);
            if (r.create_rc != 0 || r.out.size() != (size_t)H3 * W3 * OC3) {
                printf("U8F 3x3 %s FAIL create=%d reorder_size=%d reorder=%d inst=%d launch=%d sync=%d\n",
                       mode ? "zp128" : "sym", r.create_rc, r.reorder_size_rc, r.reorder_rc, r.inst_rc, r.launch_rc, r.sync_rc);
                continue;
            }
            // CPU predictions: interior unsigned q, OOB fill 0 (sym) or 128 (asym padfill)
            int padval = mode ? 128 : 0;
            int mism = 0, first = 0;
            for (int oy = 0; oy < H3; oy++)
                for (int ox = 0; ox < W3; ox++)
                    for (int oc = 0; oc < OC3; oc++) {
                        int acc = 0;
                        for (int ky = 0; ky < 3; ky++)
                            for (int kx = 0; kx < 3; kx++) {
                                int iy = oy - 1 + ky, ix = ox - 1 + kx;
                                bool inb = (iy >= 0 && iy < H3 && ix >= 0 && ix < W3);
                                for (int ic = 0; ic < C3; ic++) {
                                    int wv = w3[(((size_t)oc * 3 + ky) * 3 + kx) * C3 + ic];
                                    int qv = inb ? (int)in3[((size_t)iy * W3 + ix) * C3 + ic] : padval;
                                    acc += qv * wv;
                                }
                            }
                        int exp = clamp_u8(rne((double)acc));
                        int got = (int)r.out[((size_t)oy * W3 + ox) * OC3 + oc];
                        if (got != exp) {
                            mism++;
                            if (!first) { first = 1; printf("  U8F 3x3 %s firstdiff oy=%d ox=%d oc=%d acc=%d got=%d exp=%d\n", mode ? "zp128" : "sym", oy, ox, oc, acc, got, exp); }
                        }
                    }
            printf("U8F3x3 %s create=%d inst=%d launch=%d sync=%d mism=%d /%d corner(0,0)oc0=%d oc1=%d oc2=%d center(1,1)oc1=%d oc2=%d\n",
                   mode ? "zp128" : "sym", r.create_rc, r.inst_rc, r.launch_rc, r.sync_rc, mism, H3 * W3 * OC3,
                   (int)r.out[0 * OC3 + 0], (int)r.out[0 * OC3 + 1], (int)r.out[0 * OC3 + 2],
                   (int)r.out[((size_t)1 * W3 + 1) * OC3 + 1], (int)r.out[((size_t)1 * W3 + 1) * OC3 + 2]);
        }
    }
    return;
}

// ---------------------------------------------------------------------------
// pc mode: per-oc xScale array, xBiasMode=1/2, per-oc shift+bias, int8 out
// ---------------------------------------------------------------------------
struct PcCase {
    const char *name;
    int xb_mode;
    int xs_kind;   // 0: 0.125*(1+oc%4)   1: 1<<(-(4+oc%3))  2: same as kind1
    int xb_kind;   // 0: zero   1: scalar 3.0   2: per-oc (oc-8)*0.5   3: bias_int*xs
    float cs;
};

static int mode_pc(const std::map<std::string, std::string> &opts) {
    (void)opts;
    printf("== mode pc: per-oc xScale arrays + xBiasMode + per-oc shift+bias (int8 out) ==\n");
    const int H = 4, W = 8, C = 16, OC = 16;
    const int N = H * W * C;
    std::vector<int8_t> in_q(N);
    for (int i = 0; i < N; i++) in_q[i] = (int8_t)(((i * 7 + 3) % 17) - 8);
    std::vector<int8_t> w_q((size_t)OC * C, 0);
    for (int oc = 0; oc < OC; oc++)
        for (int ic = 0; ic < C; ic++) w_q[(size_t)oc * C + ic] = (int8_t)(((oc + 2 * ic) % 3) - 1);
    PcCase cases[] = {
        {"xsper",    1, 0, 0, 1.0f},
        {"xb1",      1, 0, 1, 0.25f},
        {"xb1diff",  1, 0, 2, 0.25f},
        {"xsper_xb1",1, 0, 1, 0.25f},
        {"xb2",      2, 0, 2, 0.25f},
        {"shift_b",  2, 1, 3, 1.0f},
    };
    for (const PcCase &pc : cases) {
        ConvCfg c;
        c.H = H; c.W = W; c.C = C; c.OC = OC; c.KH = 1; c.KW = 1; c.S = 1; c.P = 0;
        c.in_dt = DT_INT8; c.w_dt = DT_INT8; c.out_dt = DT_INT8; c.int8_path = true;
        c.in_scale = 1.0f; c.out_scale = 1.0f;
        c.wscale.assign(OC, 1.0f);
        c.xs.assign(OC, 0.0f);
        c.xb.assign(OC, 0.0f);
        for (int oc = 0; oc < OC; oc++) {
            if (pc.xs_kind == 0) c.xs[oc] = 0.125f * (float)(1 + (oc % 4));
            else c.xs[oc] = 1.0f / (float)(1 << (4 + (oc % 3)));
        }
        if (pc.xb_kind == 1) c.xb.assign(OC, 3.0f);
        else if (pc.xb_kind == 2)
            for (int oc = 0; oc < OC; oc++) c.xb[oc] = (float)(oc - 8) * 0.5f;
        else if (pc.xb_kind == 3) {
            // bias_q[oc] = oc*3-20 (bias in accumulator units, int32 bias in real FSR is added to acc)
            for (int oc = 0; oc < OC; oc++) c.xb[oc] = (float)(oc * 3 - 20) * c.xs[oc];
        }
        c.ea[0] = 2; c.ea[1] = pc.xb_mode; c.ea[2] = 0; c.ea[3] = 0; c.ea[4] = 1; c.ea[5] = 1;
        c.ea[6] = 1; c.ea[7] = 0; c.ea[8] = 1; c.ea[9] = 1;
        c.cs = pc.cs; c.cb = 0.0f; c.ews = 1.0f; c.ewb = 0.0f; c.acts = 1.0f;
        c.in_host = in_q.data(); c.in_bytes = N;
        c.w_host = w_q.data(); c.w_bytes = w_q.size();
        ConvRun r;
        run_conv_case(g_dev, g_xh, g_stream, c, r);
        if (r.create_rc != 0 || r.out.size() != (size_t)H * W * OC) {
            printf("PC %-8s FAIL reorder_size=%d reorder=%d create=%d inst=%d launch=%d sync=%d\n",
                   pc.name, r.reorder_size_rc, r.reorder_rc, r.create_rc, r.inst_rc,
                   r.launch_rc, r.sync_rc);
            continue;
        }
        // CPU acc for 1x1: acc[oc] = sum_ic in[ic]*w[oc][ic]
        int mismA = 0, mismB_rne = 0, mism_sc = 0, first = 0;
        int negcnt = 0, maxabs = 0;
        for (int p = 0; p < H * W; p++) {
            for (int oc = 0; oc < OC; oc++) {
                int acc = 0;
                for (int ic = 0; ic < C; ic++)
                    acc += (int)in_q[(size_t)p * C + ic] * (int)w_q[(size_t)oc * C + ic];
                double f;
                if (pc.xb_kind == 0) f = acc * c.xs[oc] * pc.cs;
                else if (pc.xb_kind == 1) f = (acc * c.xs[oc] + 3.0) * pc.cs;
                else if (pc.xb_kind == 2) f = (acc * c.xs[oc] + (oc - 8) * 0.5) * pc.cs;
                else f = (acc * c.xs[oc] + (oc * 3 - 20) * c.xs[oc]) * pc.cs;
                // scalar-xb hypothesis for xb_mode==1 with xb array: first element only
                double f_sc = f;
                if (pc.xb_mode == 1 && pc.xb_kind == 2) f_sc = (acc * c.xs[oc] + c.xb[0]) * pc.cs;
                int eA = clamp_i8(rha(f));
                int eB = clamp_i8(rne(f));
                int eC = clamp_i8(rne(f_sc));
                int got = (int8_t)r.out[(size_t)p * OC + oc];
                if (pc.xb_mode == 1 && pc.xb_kind == 2 && got != eC) mism_sc++;
                if (got != eA) mismA++;
                if (got != eB) mismB_rne++;
                if (got < 0) negcnt++;
                if (abs(got) > maxabs) maxabs = abs(got);
                if (!first && got != eA)
                    printf("  %s firstdiff p=%d oc=%d acc=%d got=%d exp_rha=%d f=%.6g\n",
                           pc.name, p, oc, acc, got, eA, f), first = 1;
            }
        }
        printf("PC %-8s create=%d inst=%d launch=%d sync=%d mism_rha=%d mism_rne=%d mism_scalar=%d /%zu "
               "neg=%d maxabs=%d\n",
               pc.name, r.create_rc, r.inst_rc, r.launch_rc, r.sync_rc, mismA, mismB_rne, mism_sc,
               (size_t)H * W * OC, negcnt, maxabs);
        print_sdp(pc.name, r.sdp, 48);
    }
    return 0;
}

// ---------------------------------------------------------------------------
// quant mode: Quantize HALF -> INT8 with zp=-128
// ---------------------------------------------------------------------------
static int mode_quant(const std::map<std::string, std::string> &opts) {
    (void)opts;
    printf("== mode quant: Quantize HALF -> INT8 zp=-128 ==\n");
    const int N = 16;
    float fv[N] = {-300.f, -128.f, -100.f, -1.5f, -0.5f, 0.f, 0.5f, 1.f, 1.5f, 127.f,
                   128.f, 205.f, 255.f, 300.f, 7.49f, 7.51f};
    std::vector<uint16_t> in_h(N);
    for (int i = 0; i < N; i++) in_h[i] = f2h(fv[i]);
    uint16_t scale_h = f2h(1.0f);
    int8_t zp_i8 = -128;
    buf_t bin, bsc, bzp, bout;
    void *id = 0, *sd = 0, *zd = 0, *od = 0, *sub = 0, *exec = 0;
    int rc = -99, inst = -99, lr = -99, sr = -99;
    std::vector<uint8_t> out(N, 0);
    if (!buf_alloc(g_dev, &bin, N * 2, "q_in") && !buf_alloc(g_dev, &bsc, 2, "q_scale") &&
        !buf_alloc(g_dev, &bzp, 2, "q_zp") && !buf_alloc(g_dev, &bout, N, "q_out")) {
        buf_write(&bin, in_h.data(), N * 2);
        buf_write(&bsc, &scale_h, 2);
        buf_write(&bzp, &zp_i8, 1);
        buf_fill(&bout, 0x5A, N);
        A->create_desc(&id); A->create_desc(&sd); A->create_desc(&zd); A->create_desc(&od);
        int dims4[4] = {1, 1, 1, N};
        int dims1[1] = {1};
        A->set_desc(id, dims4, 4, LAYOUT_NHWC, DT_HALF, 0, std::string("q_in"));
        A->set_desc(sd, dims1, 1, LAYOUT_NHWC, DT_HALF, 0, std::string("q_scale"));
        A->set_desc(zd, dims1, 1, LAYOUT_NHWC, DT_INT8, 0, std::string("q_zp"));
        A->set_desc(od, dims4, 4, LAYOUT_NHWC, DT_INT8, 0, std::string("q_out"));
        A->sub_create(&sub, g_dev, nullptr);
        rc = A->quantize(g_xh, sub, 3, 1, 0, id, (void *)bin.va, sd, (void *)bsc.va,
                         zd, (void *)bzp.va, od, (void *)bout.va);
        if (rc == 0) {
            midaSubgraphExecParams ep; memset(&ep, 0, sizeof ep);
            inst = A->sub_instantiate(&exec, sub, &ep);
            if (inst == 0) {
                midaLaunchConfig lc; memset(&lc, 0, sizeof lc);
                lc.cu_num = 2; lc.performance_level = 2; lc.ddr_ratio = 1.0f; lc.fw_timeout = 10000;
                lc.name = "probe2_quant";
                lr = A->stream_launch(exec, &lc, g_stream);
                sr = lr == 0 ? A->stream_sync(g_stream) : lr;
                if (lr == 0 && sr == 0) buf_read(&bout, out.data(), N);
            }
        }
    }
    printf("QUANT create=%d inst=%d launch=%d sync=%d (scale=HALF1.0 zp=INT8 -128)\n", rc, inst, lr, sr);
    int mism = 0;
    for (int i = 0; i < N; i++) {
        int exp = clamp_i8(rha(fv[i]) - 128.0);
        int got = (int8_t)out[i];
        if (exp != got) mism++;
        printf("  Q x=%7.2f got=%4d exp=%4d\n", fv[i], got, exp);
    }
    printf("QUANT mism=%d/%d\n", mism, N);
    if (exec) A->sub_exec_destroy(exec);
    if (sub) A->sub_destroy(sub);
    if (id) A->destroy_desc(id);
    if (sd) A->destroy_desc(sd);
    if (zd) A->destroy_desc(zd);
    if (od) A->destroy_desc(od);
    if (bin.mem) A->mem_free(bin.mem);
    if (bsc.mem) A->mem_free(bsc.mem);
    if (bzp.mem) A->mem_free(bzp.mem);
    if (bout.mem) A->mem_free(bout.mem);
    return 0;
}


// ---------------------------------------------------------------------------
// act mode: Activation HALF RELU fresh-desc / repeat / re-instantiate / int8
// ---------------------------------------------------------------------------
static int mode_act(const std::map<std::string, std::string> &opts) {
    int N = geti(opts, "--n", 16);
    std::vector<uint16_t> in_h(N);
    float fv[8] = {-10.f, -3.5f, -1.f, 0.f, 0.5f, 3.5f, 10.f, 127.f};
    for (int i = 0; i < N; i++) in_h[i] = f2h(fv[i % 8]);
    for (int trial = 0; trial < 2; trial++) {
        int last = trial;
        buf_t bin, bout;
        void *id = nullptr, *od = nullptr, *sub = nullptr, *exec = nullptr;
        if (buf_alloc(g_dev, &bin, N * 2, "act_in") || buf_alloc(g_dev, &bout, N * 2, "act_out")) {
            printf("ACT trial=%d alloc fail\n", trial); continue;
        }
        buf_write(&bin, in_h.data(), N * 2);
        buf_fill(&bout, 0x5A, N * 2);
        A->create_desc(&id); A->create_desc(&od);
        int dims[4] = {1, 1, 1, N};
        A->set_desc(id, dims, 4, LAYOUT_NHWC, DT_HALF, 0, std::string("act_in"));
        A->set_desc(od, dims, 4, LAYOUT_NHWC, DT_HALF, 0, std::string("act_out"));
        int sc = A->sub_create(&sub, g_dev, nullptr);
        int cr = sc == 0 ? A->activation(g_xh, sub, 0x100000, id, (void *)bin.va, od, (void *)bout.va, 4, last) : -1;
        midaSubgraphExecParams ep; memset(&ep, 0, sizeof ep);
        int ir = cr == 0 ? A->sub_instantiate(&exec, sub, &ep) : -1;
        midaLaunchConfig lc; memset(&lc, 0, sizeof lc);
        lc.cu_num = 2; lc.performance_level = 2; lc.ddr_ratio = 1.0f; lc.fw_timeout = 10000;
        lc.name = "probe2_act";
        int lr = ir == 0 ? A->stream_launch(exec, &lc, g_stream) : -1;
        int sr = lr == 0 ? A->stream_sync(g_stream) : lr;
        std::vector<uint16_t> out_h(N, 0);
        if (lr == 0 && sr == 0) buf_read(&bout, out_h.data(), N * 2);
        int mism = 0, ident = 0;
        for (int i = 0; i < N; i++) {
            float exp = fv[i % 8] > 0 ? fv[i % 8] : 0.f;
            if (out_h[i] != f2h(exp)) mism++;
            if (out_h[i] == in_h[i]) ident++;
        }
        printf("ACT trial=%d(last=%d) N=%d sub_create=%d create=%d inst=%d launch=%d sync=%d first_mism=%d/%d ident=%d\n",
               trial, last, N, sc, cr, ir, lr, sr, mism, N, ident);
        if (lr == 0 && sr == 0) {
            // repeat launch same exec
            buf_fill(&bout, 0x5A, N * 2);
            lr = A->stream_launch(exec, &lc, g_stream);
            sr = lr == 0 ? A->stream_sync(g_stream) : lr;
            if (lr == 0 && sr == 0) buf_read(&bout, out_h.data(), N * 2);
            mism = 0; ident = 0;
            for (int i = 0; i < N; i++) {
                float exp = fv[i % 8] > 0 ? fv[i % 8] : 0.f;
                if (out_h[i] != f2h(exp)) mism++;
                if (out_h[i] == in_h[i]) ident++;
            }
            printf("ACT trial=%d repeat_same_exec: launch=%d sync=%d mism=%d/%d ident=%d/%d\n",
                   trial, lr, sr, mism, N, ident, N);
            // destroy exec, re-instantiate from same sub, launch
            A->sub_exec_destroy(exec); exec = nullptr;
            memset(&ep, 0, sizeof ep);
            int ir2 = A->sub_instantiate(&exec, sub, &ep);
            buf_fill(&bout, 0x5A, N * 2);
            lr = ir2 == 0 ? A->stream_launch(exec, &lc, g_stream) : -1;
            sr = lr == 0 ? A->stream_sync(g_stream) : lr;
            if (lr == 0 && sr == 0) buf_read(&bout, out_h.data(), N * 2);
            mism = 0; ident = 0;
            for (int i = 0; i < N; i++) {
                float exp = fv[i % 8] > 0 ? fv[i % 8] : 0.f;
                if (out_h[i] != f2h(exp)) mism++;
                if (out_h[i] == in_h[i]) ident++;
            }
            printf("ACT trial=%d reinst_exec: inst=%d launch=%d sync=%d mism=%d/%d ident=%d/%d\n",
                   trial, ir2, lr, sr, mism, N, ident, N);
        }
        if (exec) A->sub_exec_destroy(exec);
        if (sub) A->sub_destroy(sub);
        if (id) A->destroy_desc(id);
        if (od) A->destroy_desc(od);
        if (bin.mem) A->mem_free(bin.mem);
        if (bout.mem) A->mem_free(bout.mem);
    }
    // int8 / uint8 activation quick check
    for (int dt = DT_INT8; dt <= DT_UINT8; dt++) {
        buf_t bin, bout;
        void *id = nullptr, *od = nullptr, *sub = nullptr;
        if (buf_alloc(g_dev, &bin, N, "act8_in") || buf_alloc(g_dev, &bout, N, "act8_out")) continue;
        buf_fill(&bin, 1, N); buf_fill(&bout, 0x5A, N);
        A->create_desc(&id); A->create_desc(&od);
        int dims[4] = {1, 1, 1, N};
        A->set_desc(id, dims, 4, LAYOUT_NHWC, dt, 0, std::string("act8_in"));
        A->set_desc(od, dims, 4, LAYOUT_NHWC, dt, 0, std::string("act8_out"));
        A->sub_create(&sub, g_dev, nullptr);
        int cr = A->activation(g_xh, sub, 0x100000, id, (void *)bin.va, od, (void *)bout.va, 4, 0);
        printf("ACT int8test dt=%d create=%d\n", dt, cr);
        if (sub) A->sub_destroy(sub);
        if (id) A->destroy_desc(id);
        if (od) A->destroy_desc(od);
        if (bin.mem) A->mem_free(bin.mem);
        if (bout.mem) A->mem_free(bout.mem);
    }
    return 0;
}


// ====================== epilogue/relu fusion probe modes ======================
static double read_out_f(const std::vector<uint8_t> &out, size_t idx, int dt) {
    if (dt == DT_FLOAT) { float f; memcpy(&f, &out[idx * 4], 4); return (double)f; }
    if (dt == DT_HALF) { uint16_t h; memcpy(&h, &out[idx * 2], 2); return (double)h2f(h); }
    if (dt == DT_UINT8) return (double)out[idx];
    return (double)(int8_t)out[idx];
}
static int clamp_u8(double x) {
    if (x > 255.0) return 255;
    if (x < 0.0) return 0;
    return (int)llrint(x);
}
static uint64_t fnv1a(const std::vector<uint8_t> &v) {
    uint64_t h = 1469598103934665603ull;
    for (uint8_t b : v) { h ^= b; h *= 1099511628211ull; }
    return h;
}
static int byte_diff(const std::vector<uint8_t> &a, const std::vector<uint8_t> &b) {
    if (a.size() != b.size()) return -1;
    int d = 0;
    for (size_t i = 0; i < a.size(); i++) if (a[i] != b[i]) d++;
    return d;
}

// ---------- mode epi: out dtype x act1/act2/ew systematic ----------
struct EplVariant {
    const char *name;
    int xsm, xbm, act1, ew, ews_m, ewb_m, acts_m, act2, csm, cbm;
    float acts, ews, ewb, cs, cb;
};
static int mode_epi(const std::map<std::string, std::string> &opts) {
    (void)opts;
    printf("== mode epi: int8 conv out dtype x act/ew systematic ==\n");
    const int C = 16, OC = 16;
    int8_t inv[16] = {-128, -100, -5, -2, -1, 0, 1, 2, 3, 5, 64, 100, 127, -128, -1, 127};
    int diag[16]  = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 4, 8};
    int raw[16];
    for (int i = 0; i < 16; i++) raw[i] = (int)inv[i] * diag[i];
    std::vector<int8_t> w_q((size_t)OC * C, 0);
    for (int oc = 0; oc < OC; oc++) w_q[(size_t)oc * C + (oc % C)] = (int8_t)diag[oc];
    std::vector<int8_t> in_q(inv, inv + 16);

    const EplVariant vars[] = {
        // name         xsm xbm a1 ew ews ewb acs a2 csm cbm acts  ews    ewb    cs   cb
        {"allzero",      0,  0,  0, 0, 0,  0,  0,  0, 0,  0,  1.f,  1.f,   0.f,   1.f, 0.f},
        {"fg4",          2,  2,  0, 0, 1,  1,  1,  0, 1,  1,  1.f,  1.f,   0.f,   1.f, 0.f},
        {"act1_relu",    2,  2,  1, 0, 1,  1,  1,  0, 1,  1,  1.f,  1.f,   0.f,   1.f, 0.f},
        {"act1_relu6",   2,  2,  2, 0, 1,  1,  1,  0, 1,  1,  1.f,  1.f,   0.f,   1.f, 0.f},
        {"act1_leaky",   2,  2,  3, 0, 1,  1,  1,  0, 1,  1,  0.1f, 1.f,   0.f,   1.f, 0.f},
        {"act1_swish",   2,  2,  5, 0, 1,  1,  1,  0, 1,  1,  1.f,  1.f,   0.f,   1.f, 0.f},
        {"act2_sig",     2,  2,  0, 0, 1,  1,  1,  1, 1,  1,  1.f,  1.f,   0.f,   1.f, 0.f},
        {"act2_tanh",    2,  2,  0, 0, 1,  1,  1,  2, 1,  1,  1.f,  1.f,   0.f,   1.f, 0.f},
        {"act2_relu",    2,  2,  0, 0, 1,  1,  1,  3, 1,  1,  1.f,  1.f,   0.f,   1.f, 0.f},
        {"ew_max",       2,  2,  0, 4, 1,  1,  1,  0, 1,  1,  1.f,  1.f,   127.f, 1.f, 0.f},
        {"ew_min",       2,  2,  0, 3, 1,  1,  1,  0, 1,  1,  1.f,  1.f,   -128.f,1.f, 0.f},
        {"ew_add",       2,  2,  0, 5, 1,  1,  1,  0, 1,  1,  1.f,  1.f,   10.f,  1.f, 0.f},
        {"ew_mul",       2,  2,  0, 2, 1,  1,  1,  0, 1,  1,  1.f,  0.5f,  0.f,   1.f, 0.f},
        {"ew_sub",       2,  2,  0, 6, 1,  1,  1,  0, 1,  1,  1.f,  1.f,   1.f,   1.f, 0.f},
        {"ew_cast",      2,  2,  0, 1, 1,  1,  1,  0, 1,  1,  1.f,  1.f,   0.f,   1.f, 0.f},
        {"combo",        2,  2,  1, 4, 1,  1,  1,  3, 1,  1,  1.f,  1.f,   127.f, 1.f, 0.f},
    };
    const int outdts[4] = {DT_INT8, DT_UINT8, DT_HALF, DT_FLOAT};
    for (int oi = 0; oi < 4; oi++) {
        int odt = outdts[oi];
        printf("[EPI outdt=%s(%d)]\n", dt_name(odt), odt);
        ConvRun base; bool havebase = false;
        for (const EplVariant &v : vars) {
            ConvCfg c;
            c.H = 1; c.W = 1; c.C = C; c.OC = OC; c.KH = 1; c.KW = 1; c.S = 1; c.P = 0;
            c.in_dt = DT_INT8; c.w_dt = DT_INT8; c.out_dt = odt; c.int8_path = true;
            c.in_scale = 1.0f; c.out_scale = 1.0f;
            c.wscale.assign(OC, 1.0f);
            c.xs.assign(OC, 1.0f);
            c.xb.assign(OC, 0.0f);
            c.ea[0] = v.xsm; c.ea[1] = v.xbm; c.ea[2] = v.act1; c.ea[3] = v.ew;
            c.ea[4] = v.ews_m; c.ea[5] = v.ewb_m; c.ea[6] = v.acts_m; c.ea[7] = v.act2;
            c.ea[8] = v.csm; c.ea[9] = v.cbm;
            c.acts = v.acts; c.ews = v.ews; c.ewb = v.ewb; c.cs = v.cs; c.cb = v.cb;
            c.in_host = in_q.data(); c.in_bytes = in_q.size();
            c.w_host = w_q.data(); c.w_bytes = w_q.size();
            ConvRun r;
            int rc = run_conv_case(g_dev, g_xh, g_stream, c, r);
            int ok = (rc == 0 && r.create_rc == 0 && r.launch_rc == 0 && r.sync_rc == 0);
            if (v.name[0] == 'a' && !strcmp(v.name, "allzero")) base = r, havebase = ok;
            if (!strcmp(v.name, "fg4")) base = r, havebase = ok;
            int diff = -1;
            if (ok && havebase) diff = byte_diff(r.out, base.out);
            printf("  %-11s rc=%d rs=%d wr=%d reorder=%d create=%d inst=%d launch=%d sync=%d wsize=%u sdp=%u",
                   v.name, rc, r.reorder_size_rc, r.wsize, r.reorder_rc, r.create_rc, r.inst_rc,
                   r.launch_rc, r.sync_rc, r.wsize, r.sdpsize);
            if (diff >= 0) printf(" diff_vs_base=%d", diff);
            printf("\n");
            if (ok && (!strcmp(v.name, "allzero") || !strcmp(v.name, "fg4"))) {
                printf("    raw:");
                for (int i = 0; i < 16; i++) printf(" %d", raw[i]);
                printf("\n    out:");
                for (int i = 0; i < 16; i++) printf(" %.6g", read_out_f(r.out, i, odt));
                // formula mismatches
                int m_sig = 0, m_relu = 0;
                for (int i = 0; i < 16; i++) {
                    double got = read_out_f(r.out, i, odt);
                    double sig;
                    if (odt == DT_INT8) sig = clamp_i8(raw[i]);
                    else if (odt == DT_UINT8) sig = clamp_u8(raw[i]);
                    else if (odt == DT_HALF) sig = (double)h2f(f2h((float)raw[i]));
                    else sig = (double)(float)raw[i];
                    double rl = raw[i] > 0 ? raw[i] : 0;
                    if (odt == DT_INT8) rl = clamp_i8(rl);
                    else if (odt == DT_UINT8) rl = clamp_u8(rl);
                    else if (odt == DT_HALF) rl = (double)h2f(f2h((float)rl));
                    if (got != sig) m_sig++;
                    if (got != rl) m_relu++;
                }
                printf("\n    mism_sig=%d mism_relu=%d\n", m_sig, m_relu);
            }
        }
    }
    return 0;
}

// ---------- mode scaled: shifted / per-oc bias scaling + rounding + HALF/FLOAT exactness ----------
static int mode_scaled(const std::map<std::string, std::string> &opts) {
    (void)opts;
    printf("== mode scaled: shift/scale rounding, tie behavior, HALF/FLOAT exactness ==\n");
    const int C = 16, OC = 16;
    int8_t inv[16] = {-128, -127, -64, -33, -17, -9, -5, -3, -1, 0, 1, 3, 5, 9, 17, 127};
    int bias_int[16] = {0, 1, -1, 3, -3, 5, -5, 7, -7, 11, -11, 0, 2, -2, 4, -4};
    // Part A: tie test shift=1 / xs=0.5, identity weights
    {
        std::vector<int8_t> w_q((size_t)OC * C, 0);
        for (int oc = 0; oc < OC; oc++) w_q[(size_t)oc * C + oc] = 1;
        int8_t tin[16] = {1, 3, 5, -1, -3, -5, 7, 9, -7, -9, 11, -11, 13, -13, 15, -15};
        std::vector<int8_t> in_q(tin, tin + 16);
        int outdts[2] = {DT_INT8, DT_UINT8};
        for (int oi = 0; oi < 2; oi++) {
            int odt = outdts[oi];
            ConvCfg c;
            c.H = 1; c.W = 1; c.C = C; c.OC = OC; c.KH = 1; c.KW = 1; c.S = 1; c.P = 0;
            c.in_dt = DT_INT8; c.w_dt = DT_INT8; c.out_dt = odt; c.int8_path = true;
            c.in_scale = 1.0f; c.out_scale = 1.0f; c.wscale.assign(OC, 1.0f);
            c.xs.assign(OC, 0.5f);
            c.xb.assign(OC, 0.0f);
            for (int oc = 0; oc < OC; oc++) c.xb[oc] = (float)bias_int[oc] * 0.5f;
            for (int i = 0; i < 10; i++) c.ea[i] = 0;
            c.ea[0] = 2; c.ea[1] = 2; c.ea[4] = 1; c.ea[5] = 1; c.ea[6] = 1; c.ea[8] = 1; c.ea[9] = 1;
            c.cs = 1.0f; c.cb = 0.0f; c.ews = 1.0f; c.ewb = 0.0f; c.acts = 1.0f;
            c.in_host = in_q.data(); c.in_bytes = in_q.size();
            c.w_host = w_q.data(); c.w_bytes = w_q.size();
            ConvRun r;
            int rc = run_conv_case(g_dev, g_xh, g_stream, c, r);
            printf("[TIE outdt=%s] rc=%d create=%d inst=%d launch=%d sync=%d\n",
                   dt_name(odt), rc, r.create_rc, r.inst_rc, r.launch_rc, r.sync_rc);
            if (r.create_rc || r.launch_rc || r.sync_rc) continue;
            int mrne = 0, mrha = 0, mtrunc = 0, mrelu_rne = 0;
            for (int oc = 0; oc < OC; oc++) {
                int raw = (int)tin[oc] + bias_int[oc];
                double q = raw * 0.5;
                int erne, erha, etr;
                if (odt == DT_INT8) {
                    erne = clamp_i8(rne(q)); erha = clamp_i8(rha(q)); etr = clamp_i8(trunc(q));
                } else {
                    erne = clamp_u8(rne(q)); erha = clamp_u8(rha(q)); etr = clamp_u8(trunc(q));
                }
                int got = (int)read_out_f(r.out, oc, odt);
                if (got != erne) mrne++;
                if (got != erha) mrha++;
                if (got != etr) mtrunc++;
                if (got != erne) printf("    oc=%2d raw=%4d q=%6.1f got=%4d rne=%4d rha=%4d\n",
                                         oc, raw, q, got, erne, erha);
            }
            printf("  TIE_SUM %s mism_rne=%d mism_rha=%d mism_trunc=%d\n",
                   dt_name(odt), mrne, mrha, mtrunc);
        }
    }
    // Part B: realistic shift=9 with dense weights producing q beyond [-128,127]
    {
        const int H = 1, W = 1;
        std::vector<int8_t> in_q(C), w_q((size_t)OC * C);
        int8_t inv2[16] = {127, -128, 100, -100, 64, -64, 33, -33, 17, -17, 9, -9, 5, -5, 3, -3};
        for (int i = 0; i < C; i++) in_q[i] = inv2[i];
        for (int oc = 0; oc < OC; oc++)
            for (int ic = 0; ic < C; ic++)
                w_q[(size_t)oc * C + ic] = (int8_t)(((oc * 37 + ic * 53) % 121) - 60);
        int acc[16] = {0}, bsum[16];
        for (int oc = 0; oc < OC; oc++) {
            int s = 0;
            for (int ic = 0; ic < C; ic++) s += (int)in_q[ic] * (int)w_q[(size_t)oc * C + ic];
            acc[oc] = s;
            bsum[oc] = (oc - 8) * 53 + 7;
        }
        const int outdts[4] = {DT_INT8, DT_UINT8, DT_HALF, DT_FLOAT};
        for (int act_on = 0; act_on < 2; act_on++) {
            for (int oi = 0; oi < 4; oi++) {
                int odt = outdts[oi];
                ConvCfg c;
                c.H = H; c.W = W; c.C = C; c.OC = OC; c.KH = 1; c.KW = 1; c.S = 1; c.P = 0;
                c.in_dt = DT_INT8; c.w_dt = DT_INT8; c.out_dt = odt; c.int8_path = true;
                c.in_scale = 1.0f; c.out_scale = 1.0f; c.wscale.assign(OC, 1.0f);
                c.xs.assign(OC, 1.0f / 512.0f);
                c.xb.assign(OC, 0.0f);
                for (int oc = 0; oc < OC; oc++) c.xb[oc] = (float)bsum[oc] / 512.0f;
                for (int i = 0; i < 10; i++) c.ea[i] = 0;
                c.ea[0] = 2; c.ea[1] = 2; c.ea[2] = act_on ? 1 : 0;
                c.ea[4] = 1; c.ea[5] = 1; c.ea[6] = 1; c.ea[8] = 1; c.ea[9] = 1;
                c.cs = 1.0f; c.cb = 0.0f; c.ews = 1.0f; c.ewb = 0.0f; c.acts = 1.0f;
                c.in_host = in_q.data(); c.in_bytes = in_q.size();
                c.w_host = w_q.data(); c.w_bytes = w_q.size();
                ConvRun r;
                int rc = run_conv_case(g_dev, g_xh, g_stream, c, r);
                if (r.create_rc || r.launch_rc || r.sync_rc || rc) {
                    printf("[SCALED act=%d outdt=%s] FAIL rc=%d rs=%d wr=%d reorder=%d create=%d inst=%d launch=%d sync=%d\n",
                           act_on, dt_name(odt), rc, r.reorder_size_rc, r.wsize, r.reorder_rc,
                           r.create_rc, r.inst_rc, r.launch_rc, r.sync_rc);
                    continue;
                }
                int m_rne = 0, m_rha = 0, m_trunc = 0, m_f16raw = 0, m_f16clamp = 0;
                int m_f32raw = 0, m_f32clamp = 0, m_relu = 0, first = 0;
                printf("[SCALED act=%d outdt=%s] create=%d launch=%d sync=%d\n",
                       act_on, dt_name(odt), r.create_rc, r.launch_rc, r.sync_rc);
                for (int oc = 0; oc < OC; oc++) {
                    double q = ((double)acc[oc] + (double)bsum[oc]) / 512.0;
                    // exact float32 ops as kernel likely computes: acc*xs + xb
                    float qf = ((float)acc[oc] * (1.0f / 512.0f) + (float)bsum[oc] / 512.0f) * 1.0f;
                    double got = read_out_f(r.out, oc, odt);
                    int rne_i = clamp_i8(rne(q));
                    int rha_i = clamp_i8(rha(q));
                    int tr_i = clamp_i8(trunc(q));
                    double cand_f16 = (double)h2f(f2h((float)q));
                    double cand_f16c = (double)h2f(f2h((float)rne_i));
                    double cand_f32 = (double)(float)q;
                    double cand_f32c = (double)(float)rne_i;
                    double rlq = q > 0 ? q : 0;
                    if (odt == DT_INT8) {
                        int goti = (int)got;
                        if (goti != rne_i) m_rne++;
                        if (goti != rha_i) m_rha++;
                        if (goti != tr_i) m_trunc++;
                        if (goti != clamp_i8(rne(rlq))) m_relu++;
                    } else if (odt == DT_UINT8) {
                        int goti = (int)got;
                        if (goti != clamp_u8(rne(q))) m_rne++;
                        if (goti != clamp_u8(rha(q))) m_rha++;
                        if (goti != clamp_u8(trunc(q))) m_trunc++;
                        if (goti != clamp_u8(rne(rlq))) m_relu++;
                    } else if (odt == DT_HALF) {
                        if (got != cand_f16) m_f16raw++;
                        if (got != cand_f16c) m_f16clamp++;
                        if (got != (double)h2f(f2h((float)rlq))) m_relu++;
                    } else {
                        if (got != cand_f32) m_f32raw++;
                        if (got != cand_f32c) m_f32clamp++;
                        if (got != (double)(float)rlq) m_relu++;
                    }
                    if (!first && ((odt == DT_HALF && got != cand_f16) ||
                                   (odt == DT_FLOAT && got != cand_f32) ||
                                   (odt == DT_INT8 && (int)got != rne_i) ||
                                   (odt == DT_UINT8 && (int)got != clamp_u8(rne(q))))) {
                        first = 1;
                        printf("    firstdiff oc=%2d acc=%6d b=%4d q=%9.4f got=%.7g rne_i=%d rha_i=%d f16q=%.6g\n",
                               oc, acc[oc], bsum[oc], q, got, rne_i, rha_i, cand_f16);
                    }
                }
                printf("  SCALED_SUM %s act=%d mism:", dt_name(odt), act_on);
                if (odt == DT_INT8 || odt == DT_UINT8)
                    printf(" rne=%d rha=%d trunc=%d relu=%d", m_rne, m_rha, m_trunc, m_relu);
                else if (odt == DT_HALF)
                    printf(" f16(q)=%d f16(clamp_i8_rne(q))=%d relu=%d", m_f16raw, m_f16clamp, m_relu);
                else
                    printf(" f32(q)=%d f32(clamp_i8_rne(q))=%d relu=%d", m_f32raw, m_f32clamp, m_relu);
                printf("\n");
                if (odt == DT_INT8 || odt == DT_UINT8 || odt == DT_HALF || odt == DT_FLOAT) {
                    printf("    vals got:");
                    for (int oc = 0; oc < OC; oc++) printf(" %.5g", read_out_f(r.out, oc, odt));
                    printf("\n    vals q  :");
                    for (int oc = 0; oc < OC; oc++) printf(" %.5g", ((double)acc[oc] + bsum[oc]) / 512.0);
                    printf("\n");
                }
            }
        }
    }
    return 0;
}

// ---------- mode reorder: ConvDataReorder w/SDP dependence on epilogue params/dtypes ----------
static int mode_reorder(const std::map<std::string, std::string> &opts) {
    (void)opts;
    printf("== mode reorder: xnnlConvGetDataReorderSize/DataReorder vs epilogue/dtype ==\n");
    const int C = 16, OC = 16;
    std::vector<int8_t> in_q(C, 3);
    std::vector<int8_t> w_q((size_t)OC * C, 0);
    for (int oc = 0; oc < OC; oc++) w_q[(size_t)oc * C + oc] = 1;
    struct RC {
        const char *name; int odt; float xs0, cs; float out_scale; int act1, act2, ew; int zero_epl;
    };
    const RC cases[] = {
        {"i8_zeroepl", DT_INT8, 1.0f, 1.0f, 1.0f, 0, 0, 0, 1},
        {"i8_fg4",     DT_INT8, 1.0f / 512.0f, 1.0f, 1.0f, 0, 0, 0, 0},
        {"i8_act1",    DT_INT8, 1.0f / 512.0f, 1.0f, 1.0f, 1, 0, 0, 0},
        {"i8_act2",    DT_UINT8, 1.0f / 512.0f, 1.0f, 1.0f, 0, 1, 0, 0},
        {"u8_fg4",     DT_UINT8, 1.0f / 512.0f, 1.0f, 1.0f, 0, 0, 0, 0},
        {"u8_act1",    DT_UINT8, 1.0f / 512.0f, 1.0f, 1.0f, 1, 0, 0, 0},
        {"u8_ewmax",   DT_UINT8, 1.0f / 512.0f, 1.0f, 1.0f, 0, 0, 4, 0},
        {"u8_cs2",     DT_UINT8, 1.0f / 512.0f, 2.0f, 1.0f, 0, 0, 0, 0},
        {"u8_xs2",     DT_UINT8, 2.0f / 512.0f, 1.0f, 1.0f, 0, 0, 0, 0},
        {"u8_os2",     DT_UINT8, 1.0f / 512.0f, 1.0f, 2.0f, 0, 0, 0, 0},
        {"half_fg4",   DT_HALF, 1.0f / 512.0f, 1.0f, 1.0f, 0, 0, 0, 0},
        {"half_act1",  DT_HALF, 1.0f / 512.0f, 1.0f, 1.0f, 1, 0, 0, 0},
        {"half_cs2",   DT_HALF, 1.0f / 512.0f, 2.0f, 1.0f, 0, 0, 0, 0},
        {"half_os2",   DT_HALF, 1.0f / 512.0f, 1.0f, 2.0f, 0, 0, 0, 0},
        {"float_fg4",  DT_FLOAT, 1.0f / 512.0f, 1.0f, 1.0f, 0, 0, 0, 0},
        {"float_act1", DT_FLOAT, 1.0f / 512.0f, 1.0f, 1.0f, 1, 0, 0, 0},
        {"float_os2",  DT_FLOAT, 1.0f / 512.0f, 1.0f, 2.0f, 0, 0, 0, 0},
    };
    std::vector<uint8_t> refw[4], refs[4]; // indexed by dtype group: 0=i8,1=u8,2=half,3=float
    auto dgrp = [](int dt) { return dt == DT_INT8 ? 0 : dt == DT_UINT8 ? 1 : dt == DT_HALF ? 2 : 3; };
    for (const RC &rc : cases) {
        ConvCfg c;
        c.H = 1; c.W = 1; c.C = C; c.OC = OC; c.KH = 1; c.KW = 1; c.S = 1; c.P = 0;
        c.in_dt = DT_INT8; c.w_dt = DT_INT8; c.out_dt = rc.odt; c.int8_path = true;
        c.in_scale = 1.0f; c.out_scale = rc.out_scale; c.wscale.assign(OC, 1.0f);
        c.xs.assign(OC, rc.xs0);
        for (int oc = 0; oc < OC; oc++) c.xs[oc] = rc.xs0 * (float)(1 + (oc % 4)) / 1.0f;
        c.xb.assign(OC, 0.0f);
        for (int oc = 0; oc < OC; oc++) c.xb[oc] = (float)(oc - 8) * 0.125f;
        if (rc.zero_epl) { for (int i = 0; i < 10; i++) c.ea[i] = 0; }
        else {
            for (int i = 0; i < 10; i++) c.ea[i] = 0;
            c.ea[0] = 2; c.ea[1] = 2; c.ea[2] = rc.act1; c.ea[3] = rc.ew;
            c.ea[4] = 1; c.ea[5] = 1; c.ea[6] = 1; c.ea[7] = rc.act2; c.ea[8] = 1; c.ea[9] = 1;
        }
        c.cs = rc.cs; c.cb = 0.0f; c.ews = 1.0f; c.ewb = 127.0f; c.acts = 1.0f;
        c.in_host = in_q.data(); c.in_bytes = in_q.size();
        c.w_host = w_q.data(); c.w_bytes = w_q.size();
        ConvRun r;
        int rr = run_conv_case(g_dev, g_xh, g_stream, c, r);
        int g = dgrp(rc.odt);
        int wdiff = refw[g].empty() ? -2 : byte_diff(r.wdst, refw[g]);
        int sdiff = refs[g].empty() ? -2 : byte_diff(r.sdp, refs[g]);
        if (refw[g].empty() && !r.wdst.empty()) { refw[g] = r.wdst; refs[g] = r.sdp; }
        printf("REORDER %-11s outdt=%-5s rc=%d rs_rc=%d reorder_rc=%d wsize=%u sdp=%u wdiff=%d sdiff=%d "
               "whash=%016llx shash=%016llx\n",
               rc.name, dt_name(rc.odt), rr, r.reorder_size_rc, r.reorder_rc, r.wsize, r.sdpsize,
               wdiff, sdiff, (unsigned long long)fnv1a(r.wdst), (unsigned long long)fnv1a(r.sdp));
        if (!strcmp(rc.name, "i8_zeroepl") || !strcmp(rc.name, "i8_fg4") ||
            !strcmp(rc.name, "u8_fg4") || !strcmp(rc.name, "half_fg4") ||
            !strcmp(rc.name, "float_fg4"))
            print_sdp(rc.name, r.sdp, 48);
    }
    return 0;
}

// ---------- mode quant2: Quantize rounding/clamp/dtype combos ----------
static int run_qcase(const char *tag, int in_dt, int out_dt, int scale_dt, float scale_v,
                     const void *in_host, size_t in_bytes, int8_t zp_i8, uint8_t zp_u8,
                     int zp_dt, const float *vals, int N, const double *expect_in) {
    buf_t bin, bsc, bzp, bout;
    void *id = 0, *sd = 0, *zd = 0, *od = 0, *sub = 0, *exec = 0;
    int rc = -99, inst = -99, lr = -99, sr = -99;
    std::vector<uint8_t> out(N, 0);
    size_t sc_bytes = scale_dt == DT_FLOAT ? 4 : 2;
    size_t zp_bytes = dt_esize(zp_dt);
    if (!buf_alloc(g_dev, &bin, in_bytes, "q2_in") && !buf_alloc(g_dev, &bsc, sc_bytes, "q2_sc") &&
        !buf_alloc(g_dev, &bzp, zp_bytes, "q2_zp") && !buf_alloc(g_dev, &bout, N, "q2_out")) {
        buf_write(&bin, in_host, in_bytes);
        if (scale_dt == DT_FLOAT) { float s = scale_v; buf_write(&bsc, &s, 4); }
        else { uint16_t s = f2h(scale_v); buf_write(&bsc, &s, 2); }
        if (zp_dt == DT_UINT8) buf_write(&bzp, &zp_u8, 1);
        else if (zp_dt == DT_INT8) buf_write(&bzp, &zp_i8, 1);
        else { int32_t z = zp_i8; buf_write(&bzp, &z, 4); }
        buf_fill(&bout, 0x5A, N);
        A->create_desc(&id); A->create_desc(&sd); A->create_desc(&zd); A->create_desc(&od);
        int dims4[4] = {1, 1, 1, N};
        int dims1[1] = {1};
        A->set_desc(id, dims4, 4, LAYOUT_NHWC, in_dt, 0, std::string("q2_in"));
        A->set_desc(sd, dims1, 1, LAYOUT_NHWC, scale_dt, 0, std::string("q2_scale"));
        A->set_desc(zd, dims1, 1, LAYOUT_NHWC, zp_dt, 0, std::string("q2_zp"));
        A->set_desc(od, dims4, 4, LAYOUT_NHWC, out_dt, 0, std::string("q2_out"));
        A->sub_create(&sub, g_dev, nullptr);
        rc = A->quantize(g_xh, sub, 3, 1, 0, id, (void *)bin.va, sd, (void *)bsc.va,
                         zd, (void *)bzp.va, od, (void *)bout.va);
        if (rc == 0) {
            midaSubgraphExecParams ep; memset(&ep, 0, sizeof ep);
            inst = A->sub_instantiate(&exec, sub, &ep);
            if (inst == 0) {
                midaLaunchConfig lc; memset(&lc, 0, sizeof lc);
                lc.cu_num = 2; lc.performance_level = 2; lc.ddr_ratio = 1.0f; lc.fw_timeout = 10000;
                lc.name = "epl_quant";
                lr = A->stream_launch(exec, &lc, g_stream);
                sr = lr == 0 ? A->stream_sync(g_stream) : lr;
                if (lr == 0 && sr == 0) buf_read(&bout, out.data(), N);
            }
        }
    }
    printf("QUANT2 %-10s in=%s out=%s scl=%s(%.4g) zpdt=%s(%d) create=%d inst=%d launch=%d sync=%d\n",
           tag, dt_name(in_dt), dt_name(out_dt), dt_name(scale_dt), scale_v, dt_name(zp_dt),
           zp_dt == DT_UINT8 ? (int)zp_u8 : (int)zp_i8, rc, inst, lr, sr);
    if (rc == 0 && lr == 0 && sr == 0) {
        int m_div_rne = 0, m_div_rha = 0, m_mul_rne = 0, m_mul_rha = 0;
        int got_min = 9999, got_max = -9999;
        for (int i = 0; i < N; i++) {
            double x = expect_in[i];
            double q_div = x / (double)scale_v, q_mul = x * (double)scale_v;
            double zpv = (zp_dt == DT_UINT8) ? (double)zp_u8 : (double)zp_i8;
            int ed_rne, ed_rha, em_rne, em_rha;
            if (out_dt == DT_UINT8) {
                ed_rne = clamp_u8(rne(q_div) + zpv); ed_rha = clamp_u8(rha(q_div) + zpv);
                em_rne = clamp_u8(rne(q_mul) + zpv); em_rha = clamp_u8(rha(q_mul) + zpv);
            } else {
                ed_rne = clamp_i8(rne(q_div) + zpv); ed_rha = clamp_i8(rha(q_div) + zpv);
                em_rne = clamp_i8(rne(q_mul) + zpv); em_rha = clamp_i8(rha(q_mul) + zpv);
            }
            int got = out_dt == DT_UINT8 ? (int)out[i] : (int)(int8_t)out[i];
            if (got < got_min) got_min = got;
            if (got > got_max) got_max = got;
            if (got != ed_rne) m_div_rne++;
            if (got != ed_rha) m_div_rha++;
            if (got != em_rne) m_mul_rne++;
            if (got != em_rha) m_mul_rha++;
            printf("  %-10s x=%9.4g got=%4d div_rne=%4d div_rha=%4d mul_rne=%4d mul_rha=%4d\n",
                   tag, x, got, ed_rne, ed_rha, em_rne, em_rha);
        }
        printf("  QUANT2_SUM %-10s mism_div_rne=%d div_rha=%d mul_rne=%d mul_rha=%d range=[%d,%d]\n",
               tag, m_div_rne, m_div_rha, m_mul_rne, m_mul_rha, got_min, got_max);
    }
    if (exec) A->sub_exec_destroy(exec);
    if (sub) A->sub_destroy(sub);
    if (id) A->destroy_desc(id);
    if (sd) A->destroy_desc(sd);
    if (zd) A->destroy_desc(zd);
    if (od) A->destroy_desc(od);
    if (bin.mem) A->mem_free(bin.mem);
    if (bsc.mem) A->mem_free(bsc.mem);
    if (bzp.mem) A->mem_free(bzp.mem);
    if (bout.mem) A->mem_free(bout.mem);
    return rc;
}

static int mode_quant2(const std::map<std::string, std::string> &opts) {
    (void)opts;
    printf("== mode quant2: Quantize rounding/clamp/dtype combos ==\n");
    const int N = 29;
    float fv[N] = {-300.f, -256.f, -2.f, -1.5f, -1.f, -0.5f, -0.25f, -0.0001f, 0.f, 0.0001f,
                   0.25f, 0.5f, 1.f, 1.5f, 2.f, 2.5f, 7.49f, 7.5f, 7.51f, 127.f, 127.5f,
                   128.f, 128.5f, 200.f, 254.5f, 255.f, 255.5f, 256.f, 300.f};
    double dv[N];
    for (int i = 0; i < N; i++) dv[i] = (double)fv[i];
    std::vector<uint16_t> inh(N);
    for (int i = 0; i < N; i++) inh[i] = f2h(fv[i]);
    std::vector<float> inf(N);
    for (int i = 0; i < N; i++) inf[i] = fv[i];
    run_qcase("h2u8_s1", DT_HALF, DT_UINT8, DT_HALF, 1.0f, inh.data(), N * 2,
              0, 0, DT_UINT8, fv, N, dv);
    // scale 2 mult/div discriminator with small integer values
    {
        const int M = 8;
        float xv[M] = {0.f, 1.f, 2.f, 3.f, 4.f, 5.f, 7.f, 9.f};
        double xd[M];
        uint16_t xh[M];
        for (int i = 0; i < M; i++) { xd[i] = xv[i]; xh[i] = f2h(xv[i]); }
        run_qcase("h2u8_s2", DT_HALF, DT_UINT8, DT_HALF, 2.0f, xh, M * 2,
                  0, 0, DT_UINT8, xv, M, xd);
    }
    run_qcase("h2u8_zp3", DT_HALF, DT_UINT8, DT_HALF, 1.0f, inh.data(), N * 2,
              0, 3, DT_UINT8, fv, N, dv);
    {
        int8_t zp = 0;
        run_qcase("h2i8_zp0", DT_HALF, DT_INT8, DT_HALF, 1.0f, inh.data(), N * 2,
                  zp, 0, DT_INT8, fv, N, dv);
        zp = -128;
        run_qcase("h2i8_zm128", DT_HALF, DT_INT8, DT_HALF, 1.0f, inh.data(), N * 2,
                  zp, 0, DT_INT8, fv, N, dv);
    }
    run_qcase("f2u8_s1", DT_FLOAT, DT_UINT8, DT_FLOAT, 1.0f, inf.data(), N * 4,
              0, 0, DT_UINT8, fv, N, dv);
    run_qcase("f2i8_zp0", DT_FLOAT, DT_INT8, DT_FLOAT, 1.0f, inf.data(), N * 4,
              0, 0, DT_INT8, fv, N, dv);
    run_qcase("f2u8_sh1", DT_FLOAT, DT_UINT8, DT_HALF, 1.0f, inf.data(), N * 4,
              0, 0, DT_UINT8, fv, N, dv);
    return 0;
}

int main(int argc, char **argv) {
    std::map<std::string, std::string> opts;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a.size() > 2 && a[0] == '-' && a[1] == '-') {
            if (i + 1 < argc && !(argv[i + 1][0] == '-' && argv[i + 1][1] == '-'))
                opts[a] = argv[++i];
            else
                opts[a] = "1";
        }
    }
    std::string mode = gets(opts, "--mode", "shape");
    load_libs();
    bind_api();
    if (const char *le = getenv("PROBE_LOG")) {
        int lv = atoi(le);
        int (*getll)() = (int (*)())dlsym(g_hxnnl, "_ZN10XNNLLogger13get_log_levelEv");
        void (*setll)(int) = (void (*)(int))dlsym(g_hxnnl, "_ZN10XNNLLogger13set_log_levelE12XNNLLogLevel");
        if (setll) setll(lv);
        printf("xnnl log level before=%d set=%d after=%d\n", getll ? getll() : -1, lv,
               getll ? getll() : -1);
    }
    midaDeviceConfig dcfg; memset(&dcfg, 0, sizeof dcfg);
    int rc = A->device_get(&g_dev, 0, &dcfg);
    printf("midaDeviceGet -> %d dev=%p\n", rc, g_dev);
    if (rc || !g_dev) return 3;
    rc = A->xcreate(&g_xh, g_dev);
    printf("xnnlCreate -> %d handle=%p\n", rc, g_xh);
    if (rc || !g_xh) return 3;
    midaStreamConfig scfg; memset(&scfg, 0, sizeof scfg); scfg.type = 1;
    rc = A->stream_create(&g_stream, g_dev, &scfg);
    printf("midaStreamCreate -> %d stream=%p\n", rc, g_stream);
    if (rc || !g_stream) return 3;
    read_freq();
    printf("probe2 mode=%s\n", mode.c_str());
    if (mode == "shape") mode_shape(opts);
    else if (mode == "half") mode_half(opts);
    else if (mode == "asym") mode_asym(opts);
    else if (mode == "u8formula") mode_u8formula(opts);
    else if (mode == "pc") mode_pc(opts);
    else if (mode == "quant") mode_quant(opts);
    else if (mode == "act") mode_act(opts);
    else if (mode == "epi") mode_epi(opts);
    else if (mode == "scaled") mode_scaled(opts);
    else if (mode == "reorder") mode_reorder(opts);
    else if (mode == "quant2") mode_quant2(opts);
    else { fprintf(stderr, "unknown mode %s\n", mode.c_str()); return 10; }
    fflush(stdout);
    A->stream_destroy(g_stream);
    A->xdestroy(g_xh);
    A->device_release(g_dev);
    return 0;
}
