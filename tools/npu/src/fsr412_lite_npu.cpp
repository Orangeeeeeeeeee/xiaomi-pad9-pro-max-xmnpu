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

static int run_conv(ctx_t &C, const conv_t &cv, const int8_t *inptr, int H, int W,
                    std::vector<int8_t> &out, int *OH_out, int *OW_out) {
    int IC = cv.ic, OC = cv.oc, KH = cv.kh, KW = cv.kw, S = cv.stride, P = cv.pad;
    int OH = (H + 2 * P - KH) / S + 1;
    int OW = (W + 2 * P - KW) / S + 1;
    if (OH_out) *OH_out = OH;
    if (OW_out) *OW_out = OW;
    void *cd = nullptr, *di = nullptr, *dw = nullptr, *dout = nullptr;
    void *epl = nullptr, *ep = nullptr;
    int ksize[2] = {KH, KW};
    int strv[2] = {S, S};
    int padv[4] = {P, P, P, P};
    int dilv[2] = {1, 1};
    float in_scale = 1.0f, out_scale = 1.0f;
    std::vector<float> wscale(OC);
    float ws = ldexpf(1.0f, -cv.shift);
    for (int i = 0; i < OC; i++) wscale[i] = ws;
    int ea[10] = {2, 2, 0, 0, 1, 1, 1, 0, 1, 1};
    std::vector<float> xs(OC), xb(OC);
    for (int i = 0; i < OC; i++) {
        xs[i] = ws;
        xb[i] = (float)cv.bias[i] * ws;
    }
    float ews = 1.0f, ewb = 0.0f, acts = 1.0f, cs = 1.0f, cb = 0.0f;

    // The O3 xnnl conv kernel rejects some H/W shapes ("currently dont support handle residue").
    // Pad the bottom/right with zeros until the validator accepts: because the padding is zero and
    // the conv is causal at cropped rows/cols, cropping the output back is exact.
    int Hp = H, Wp = W, OHp = OH, OWp = OW;
    uint32_t s1 = 0, s2 = 0;
    int rr = -1, found = 0;
    // NOTE: xnnlSetTensorDescriptor stores the dims pointer (does not copy), so these arrays must
    // outlive the loop.
    int in_dims[4] = {1, H, W, IC};
    int w_dims[4] = {OC, KH, KW, IC};
    int out_dims[4] = {1, OH, OW, OC};
    for (int dh = 0; dh <= 16 && !found; dh++) {
        for (int dxp = 0; dxp <= 16 && !found; dxp++) {
            Hp = H + dh; Wp = W + dxp;
            if (Hp * Wp * IC > (int64_t)C.bin.cap) continue;
            OHp = (Hp + 2 * P - KH) / S + 1;
            OWp = (Wp + 2 * P - KW) / S + 1;
            if ((size_t)OHp * OWp * OC > C.bout.cap) continue;
            cd = nullptr; di = nullptr; dw = nullptr; dout = nullptr;
            A->create_conv_desc(&cd); A->create_desc(&di); A->create_desc(&dw); A->create_desc(&dout);
            A->set_conv_desc(cd, 4, ksize, padv, strv, dilv, 1, 0, 0, 0);
            in_dims[1] = Hp; in_dims[2] = Wp; in_dims[3] = IC;
            out_dims[1] = OHp; out_dims[2] = OWp; out_dims[3] = OC;
            A->set_desc(di, in_dims, 4, XNNL_TENSOR_NHWC, XNNL_DATA_INT8, XNNL_MEM_DDR, std::string("in"));
            A->set_desc(dw, w_dims, 4, XNNL_TENSOR_NHWC, XNNL_DATA_INT8, XNNL_MEM_DDR, std::string("w"));
            A->set_desc(dout, out_dims, 4, XNNL_TENSOR_NHWC, XNNL_DATA_INT8, XNNL_MEM_DDR, std::string("out"));
            A->set_quant(di, false, false, &in_scale, nullptr, XNNL_DATA_FLOAT, XNNL_DATA_FLOAT);
            A->set_quant(dw, true, false, wscale.data(), nullptr, XNNL_DATA_FLOAT, XNNL_DATA_FLOAT);
            A->set_quant(dout, false, false, &out_scale, nullptr, XNNL_DATA_FLOAT, XNNL_DATA_FLOAT);
            if (!epl) {
                A->create_epl_desc(&epl); A->create_epl_params(&ep);
                A->set_epl_desc(epl, ea[0], ea[1], ea[2], ea[3], ea[4], ea[5], ea[6], ea[7], ea[8], ea[9]);
                A->set_epl_params(ep, xs.data(), xb.data(), &ews, &ewb, &acts, &cs, &cb);
            }
            s1 = 0; s2 = 0;
            rr = A->conv_reorder_size(cd, di, dw, nullptr, dout, epl, &s1, &s2);
            if (rr == 0 && s1 > 0 && s1 <= C.bw.cap) { found = 1; break; }
            A->destroy_desc(di); A->destroy_desc(dw); A->destroy_desc(dout); A->destroy_conv_desc(cd);
            cd = nullptr; di = nullptr; dw = nullptr; dout = nullptr;
        }
    }
    if (!found) {
        fprintf(stderr, "  reorder_size %s @%dx%dx%d -> no valid padded shape (last rr=%d s1=%u s2=%u)\n",
                cv.name.c_str(), H, W, IC, rr, s1, s2);
        A->destroy_epl_params(ep); A->destroy_epl_desc(epl);
        return -1;
    }
    if (Hp != H || Wp != W)
        printf("  [pad] %s %dx%d -> %dx%d\n", cv.name.c_str(), H, W, Hp, Wp);

    size_t in_bytes = (size_t)Hp * Wp * IC;
    size_t out_bytes = (size_t)OHp * OWp * OC;
    if (in_bytes > C.bin.cap || out_bytes > C.bout.cap) { fprintf(stderr, "buffer too small\n"); return -1; }
    std::vector<uint8_t> wdst(s1, 0xAA);
    uint32_t ssize = s2 ? s2 : 1024u;
    if (ssize > C.bsdp.cap) { fprintf(stderr, "  sdp too big %u\n", ssize); return -1; }
    std::vector<uint8_t> sdp(ssize, 0xBB);
    int rd = A->conv_reorder(cd, di, dw, (void *)cv.w.data(), nullptr, nullptr, dout, epl, ep,
                             wdst.data(), sdp.data());
    if (rd != 0) { fprintf(stderr, "  reorder %s -> %d\n", cv.name.c_str(), rd); return -1; }

    // upload
    if (A->mem_cache_start) A->mem_cache_start(C.bin.mem);
    memset(C.bin.cpu, 0, in_bytes);
    for (int y = 0; y < H; y++)
        memcpy((int8_t *)C.bin.cpu + (size_t)y * Wp * IC, inptr + (size_t)y * W * IC, (size_t)W * IC);
    if (A->mem_cache_end) A->mem_cache_end(C.bin.mem);
    if (A->mem_cache_start) A->mem_cache_start(C.bw.mem);
    memcpy(C.bw.cpu, wdst.data(), s1);
    if (A->mem_cache_end) A->mem_cache_end(C.bw.mem);
    if (A->mem_cache_start) A->mem_cache_start(C.bsdp.mem);
    memcpy(C.bsdp.cpu, sdp.data(), ssize);
    if (A->mem_cache_end) A->mem_cache_end(C.bsdp.mem);
    if (A->mem_cache_start) A->mem_cache_start(C.bout.mem);
    memset(C.bout.cpu, 0, out_bytes);
    if (A->mem_cache_end) A->mem_cache_end(C.bout.mem);

    void *sub = nullptr;
    int rc = A->sub_create(&sub, C.dev, nullptr);
    if (rc || !sub) { fprintf(stderr, "  sub_create %s -> %d\n", cv.name.c_str(), rc); return -1; }

    double t0 = now_ms();
    int st = A->conv_create(C.xh, sub, (uint32_t)C.l2b, cd, di, (void *)C.bin.va, dw, (void *)C.bw.va,
                            epl, (void *)C.bsdp.va, dout, (void *)C.bout.va);
    if (st != 0) { fprintf(stderr, "  conv_create %s -> %d\n", cv.name.c_str(), st); return -1; }
    midaSubgraphExecParams eparams;
    memset(&eparams, 0, sizeof eparams);
    void *exec = nullptr;
    rc = A->sub_instantiate(&exec, sub, &eparams);
    if (rc || !exec) { fprintf(stderr, "  instantiate %s -> %d\n", cv.name.c_str(), rc); return -1; }
    midaLaunchConfig lc;
    memset(&lc, 0, sizeof lc);
    lc.cu_num = 1; lc.performance_level = 0; lc.ddr_ratio = 1.0f; lc.fw_timeout = 10000;
    lc.name = "fsr412_lite";
    int lr = A->stream_launch(exec, &lc, C.stream);
    int sr = lr == 0 ? A->stream_sync(C.stream) : lr;
    double dt = now_ms() - t0;
    if (lr != 0 || sr != 0) { fprintf(stderr, "  launch %s -> %d/%d\n", cv.name.c_str(), lr, sr); return -1; }

    if (A->mem_cache_start) A->mem_cache_start(C.bout.mem);
    out.resize((size_t)OH * OW * OC);
    for (int y = 0; y < OH; y++)
        memcpy(out.data() + (size_t)y * OW * OC, (int8_t *)C.bout.cpu + (size_t)y * OWp * OC, (size_t)OW * OC);
    if (A->mem_cache_end) A->mem_cache_end(C.bout.mem);

    A->sub_exec_destroy(exec);
    A->sub_destroy(sub);
    A->destroy_epl_params(ep);
    A->destroy_epl_desc(epl);
    A->destroy_desc(di); A->destroy_desc(dw); A->destroy_desc(dout);
    A->destroy_conv_desc(cd);
    printf("  %-9s %dx%dx%d->%dx%dx%d k%dx%d s%d p%d sh%d  %.2f ms\n", cv.name.c_str(),
           H, W, IC, OH, OW, OC, KH, KW, S, P, cv.shift, dt);
    return 0;
}

static void dump_file(const char *dir, const std::string &name, const std::vector<int8_t> &v) {
    if (!dir) return;
    char path[512];
    snprintf(path, sizeof path, "%s/%s.bin", dir, name.c_str());
    FILE *f = fopen(path, "wb");
    if (f) { fwrite(v.data(), 1, v.size(), f); fclose(f); }
}

static void usage() {
    fprintf(stderr, "usage: fsr412_lite_npu --h H --w W --input in.bin [--weights w.bin] --output out.bin [--dump-dir DIR]\n");
    exit(1);
}

int main(int argc, char **argv) {
    int H = 0, W = 0;
    const char *in_path = nullptr, *out_path = nullptr, *dump_dir = nullptr;
    const char *w_path = "lite_weights.bin";
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--h") && i + 1 < argc) H = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--w") && i + 1 < argc) W = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--input") && i + 1 < argc) in_path = argv[++i];
        else if (!strcmp(argv[i], "--output") && i + 1 < argc) out_path = argv[++i];
        else if (!strcmp(argv[i], "--weights") && i + 1 < argc) w_path = argv[++i];
        else if (!strcmp(argv[i], "--dump-dir") && i + 1 < argc) dump_dir = argv[++i];
        else usage();
    }
    if (!H || !W || !in_path || !out_path) usage();
    if ((H & 1) || (W & 1)) { fprintf(stderr, "H and W must be even\n"); return 1; }

    std::vector<conv_t> convs;
    if (!load_weights_file(w_path, convs)) return 1;
    if (convs.size() != 15) { fprintf(stderr, "expected 15 convs, got %zu\n", convs.size()); return 1; }

    std::vector<int8_t> x0((size_t)H * W * 16);
    FILE *fi = fopen(in_path, "rb");
    if (!fi) { perror(in_path); return 1; }
    if (fread(x0.data(), 1, x0.size(), fi) != x0.size()) { fprintf(stderr, "short input\n"); fclose(fi); return 1; }
    fclose(fi);

    load_libs();
    bind_api();

    ctx_t C;
    midaDeviceConfig devcfg;
    memset(&devcfg, 0, sizeof devcfg);
    int rc = A->device_get(&C.dev, 0, &devcfg);
    if (rc || !C.dev) { fprintf(stderr, "midaDeviceGet -> %d\n", rc); return 2; }
    rc = A->xcreate(&C.xh, C.dev);
    if (rc || !C.xh) { fprintf(stderr, "xnnlCreate -> %d\n", rc); return 2; }
    midaStreamConfig scfg;
    memset(&scfg, 0, sizeof scfg);
    scfg.type = 1;
    rc = A->stream_create(&C.stream, C.dev, &scfg);
    if (rc || !C.stream) { fprintf(stderr, "midaStreamCreate -> %d\n", rc); return 2; }

    size_t max_in = 0, max_out = 0;
    for (auto &c : convs) {
        int OH = (H + 2 * c.pad - c.kh) / c.stride + 1;
        int OW = (W + 2 * c.pad - c.kw) / c.stride + 1;
        // note: intermediate resolutions differ; this run needs per-conv shape, handled in sequence below.
        (void)OH; (void)OW;
    }
    // allocate generous buffers based on full input area
    uint64_t bufsz = (uint64_t)H * W * 64 + 4096;
    if (buf_alloc(C.dev, &C.bin, bufsz, "in") || buf_alloc(C.dev, &C.bw, 65536, "w") ||
        buf_alloc(C.dev, &C.bsdp, 65536, "sdp") || buf_alloc(C.dev, &C.bout, bufsz, "out")) return 3;
    printf("device=%p stream=%p in_va=0x%llx w_va=0x%llx sdp_va=0x%llx out_va=0x%llx\n",
           C.dev, C.stream, (unsigned long long)C.bin.va, (unsigned long long)C.bw.va,
           (unsigned long long)C.bsdp.va, (unsigned long long)C.bout.va);

    int Hh = H, Ww = W;
    std::vector<int8_t> h1, m1, f1, r, d0_lo, d0_hi, h2, c2, m2, f2_lo, f2_hi, e0_lo, e0_hi;
    std::vector<int8_t> h3, c3, m3, f3_lo, f3_hi, z3_lo, z3_hi, up_lo, up_hi, up_sum, up_d2s, out;
    int oh, ow;
    double t_all = now_ms();

    if (run_conv(C, convs[0], x0.data(), H, W, h1, &oh, &ow)) return 4;
    dump_file(dump_dir, "h1", h1);
    if (run_conv(C, convs[1], h1.data(), H, W, m1, &oh, &ow)) return 4;
    op_relu(m1); dump_file(dump_dir, "m1", m1);
    if (run_conv(C, convs[2], m1.data(), H, W, f1, &oh, &ow)) return 4;
    dump_file(dump_dir, "f1", f1);
    op_add(f1, 1, x0, 0, r, 1); dump_file(dump_dir, "r", r);
    if (run_conv(C, convs[3], r.data(), H, W, d0_lo, &oh, &ow)) return 4;
    dump_file(dump_dir, "d0_lo", d0_lo);
    if (run_conv(C, convs[4], r.data(), H, W, d0_hi, &oh, &ow)) return 4;
    dump_file(dump_dir, "d0_hi", d0_hi);
    Hh = oh; Ww = ow; // now H/2, W/2

    if (run_conv(C, convs[5], d0_lo.data(), Hh, Ww, h2, &oh, &ow)) return 4;
    dump_file(dump_dir, "h2", h2);
    op_concat(h2, 16, d0_hi, 16, Hh, Ww, c2);
    if (run_conv(C, convs[6], c2.data(), Hh, Ww, m2, &oh, &ow)) return 4;
    op_relu(m2); dump_file(dump_dir, "m2", m2);
    if (run_conv(C, convs[7], m2.data(), Hh, Ww, f2_lo, &oh, &ow)) return 4;
    dump_file(dump_dir, "f2_lo", f2_lo);
    if (run_conv(C, convs[8], m2.data(), Hh, Ww, f2_hi, &oh, &ow)) return 4;
    dump_file(dump_dir, "f2_hi", f2_hi);
    op_add(f2_lo, 1, d0_lo, 0, e0_lo, 1); dump_file(dump_dir, "e0_lo", e0_lo);
    op_add(f2_hi, 1, d0_hi, 0, e0_hi, 1); dump_file(dump_dir, "e0_hi", e0_hi);

    if (run_conv(C, convs[9], e0_lo.data(), Hh, Ww, h3, &oh, &ow)) return 4;
    dump_file(dump_dir, "h3", h3);
    op_concat(h3, 16, e0_hi, 16, Hh, Ww, c3);
    if (run_conv(C, convs[10], c3.data(), Hh, Ww, m3, &oh, &ow)) return 4;
    op_relu(m3); dump_file(dump_dir, "m3", m3);
    if (run_conv(C, convs[11], m3.data(), Hh, Ww, f3_lo, &oh, &ow)) return 4;
    dump_file(dump_dir, "f3_lo", f3_lo);
    if (run_conv(C, convs[12], m3.data(), Hh, Ww, f3_hi, &oh, &ow)) return 4;
    dump_file(dump_dir, "f3_hi", f3_hi);
    op_add(f3_lo, 1, e0_lo, 1, z3_lo, 1); dump_file(dump_dir, "z3_lo", z3_lo);
    op_add(f3_hi, 0, e0_hi, 1, z3_hi, 0); dump_file(dump_dir, "z3_hi", z3_hi);

    if (run_conv(C, convs[13], z3_lo.data(), Hh, Ww, up_lo, &oh, &ow)) return 4;
    dump_file(dump_dir, "up_lo", up_lo);
    if (run_conv(C, convs[14], z3_hi.data(), Hh, Ww, up_hi, &oh, &ow)) return 4;
    dump_file(dump_dir, "up_hi", up_hi);
    op_add(up_lo, 1, up_hi, 1, up_sum, 1);
    op_depth_to_space2(up_sum, Hh, Ww, up_d2s);
    op_add(up_d2s, 1, r, 1, out, 1);

    double total = now_ms() - t_all;
    FILE *fo = fopen(out_path, "wb");
    if (!fo) { perror(out_path); return 5; }
    fwrite(out.data(), 1, out.size(), fo);
    fclose(fo);
    long long sum = 0; int mn = 127, mx = -128, nz = 0;
    for (int8_t v : out) { sum += v; mn = std::min(mn, (int)v); mx = std::max(mx, (int)v); if (v) nz++; }
    printf("out: n=%zu sum=%lld min=%d max=%d mean=%.3f nonzero=%d\n", out.size(), sum, mn, mx,
           (double)sum / (double)out.size(), nz);
    printf("TOTAL %.1f ms (out=%s)\n", total, out_path);

    A->stream_destroy(C.stream);
    A->xdestroy(C.xh);
    A->mem_free(C.bin.mem); A->mem_free(C.bw.mem); A->mem_free(C.bsdp.mem); A->mem_free(C.bout.mem);
    A->device_release(C.dev);
    return 0;
}
