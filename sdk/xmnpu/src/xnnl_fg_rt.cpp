// xnnl_fg_rt.cpp - on-device runtime for full-graph plans emitted by
// tools/npu/xnnlc_fg.py (format XNNLFG1).
//
// Runs FSR 4.1.2 Lite entirely on the XRing O3 NPU inside ONE xnnl subgraph:
//   - 15 int8 convs (xnnlConvCreateGraph, weights/SDP reordered on device)
//   - 3 relu blocks: identity 1x1 conv int8->HALF, Activation(RELU, HALF),
//     Quantize(HALF->INT8, scale=1, zp=0)
//   - 6 add_shift + 3 concat: ScatterNd flat row concat (2 scatters) + 1x1
//     conv add (weights 2^ea/2^eb, shift=eo)
//   - zero-fill of padded level-1 pixels before 3x3 convs (ScatterNd)
//   - depth-to-space-2 via Gather(axis=0)
// Host does only: stage input into the zero-padded [Hp0,Wp0,16] buffer and
// crop the valid [H,W,16] output region.
//
// Build (NDK r27c) example:
//   $NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android35-clang++ \
//     -std=c++17 -O3 -fPIE -pie -Wl,--dynamic-linker=/system/bin/linker64 \
//     -Wl,--allow-shlib-undefined -Wl,-rpath,/vendor/lib64:/system/lib64 \
//     tools/npu/src/xnnl_fg_rt.cpp -o tools/npu/out/xnnl_fg_rt
//
// Usage:
//   xnnl_fg_rt --plan fsr412_lite.xfg --input in.bin --output out.bin
//   (plan bakes H,W; in/out are H*W*16 int8 NHWC)

#include <dlfcn.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <unistd.h>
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

enum { DT_FLOAT = 0, DT_HALF = 1, DT_INT8 = 4, DT_INT32 = 8 };
enum { LAYOUT_LINEAR = 0, LAYOUT_NHWC = 2 };
enum { CLS_L0 = 0, CLS_L1 = 1, CLS_CONST = 2, CLS_SCRATCH = 3 };
enum { OP_CONV = 1, OP_ACT = 2, OP_QUANT = 3, OP_SCATTER = 4, OP_GATHER = 5 };

struct api_t {
    int (*device_get)(void **, uint32_t, midaDeviceConfig *);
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
    int (*gather)(void *, void *, int, void *, void *, void *, void *, void *, void *);
    int (*scatternd)(void *, void *, void *, void *, void *, void *, void *, void *,
                     void *, void *, int);
};

static api_t *A;
static void *g_hnumd, *g_hxnnl;

template <typename T>
static void need(void *lib, T &fn, const char *name) {
    fn = reinterpret_cast<T>(dlsym(lib, name));
    if (!fn) { fprintf(stderr, "missing symbol %s\n", name); exit(2); }
}

static void load_libs() {
    const char *pnumd = getenv("XNUMD_LIB"); if (!pnumd) pnumd = "/vendor/lib64/libxnumd.so";
    const char *pxnnl = getenv("XNNL_LIB"); if (!pxnnl) pxnnl = "/vendor/lib64/libxnnl.so";
    g_hnumd = dlopen(pnumd, RTLD_NOW | RTLD_GLOBAL);
    if (!g_hnumd) { fprintf(stderr, "dlopen %s: %s\n", pnumd, dlerror()); exit(2); }
    g_hxnnl = dlopen(pxnnl, RTLD_NOW | RTLD_GLOBAL);
    if (!g_hxnnl) { fprintf(stderr, "dlopen %s: %s\n", pxnnl, dlerror()); exit(2); }
}

static void bind_api() {
    A = (api_t *)calloc(1, sizeof(api_t));
    need(g_hnumd, A->device_get, "midaDeviceGet");
    need(g_hnumd, A->mem_alloc, "midaMemoryAlloc");
    need(g_hnumd, A->mem_free, "midaMemoryFree");
    need(g_hnumd, A->mem_ptr, "midaMemoryGetPtr");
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
    need(g_hxnnl, A->activation, "xnnlActivationCreateGraph");
    need(g_hxnnl, A->quantize, "xnnlQuantizeCreateGraph");
    need(g_hxnnl, A->gather, "xnnlGatherCreateGraph");
    need(g_hxnnl, A->scatternd, "xnnlScatterNdCreateGraph");
}

static int env_int(const char *k, int dflt) {
    const char *s = getenv(k);
    return s && *s ? atoi(s) : dflt;
}
static double now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

struct buf_t {
    void *mem = nullptr;
    void *cpu = nullptr;
    uint64_t va = 0;
    uint64_t cap = 0;
};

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
    if (env_int("XNNLC_ALLOC_CLEAN", 1)) {
        if (A->mem_cache_start) A->mem_cache_start(b->mem);
        if (A->mem_cache_end) A->mem_cache_end(b->mem);
    }
    return 0;
}

static int buf_write(buf_t &b, const void *src, size_t n) {
    if (A->mem_cache_start) A->mem_cache_start(b.mem);
    if (src) memcpy(b.cpu, src, n); else memset(b.cpu, 0, n);
    if (A->mem_cache_end) A->mem_cache_end(b.mem);
    return 0;
}
static int buf_read(buf_t &b, void *dst, size_t n, bool flush = true) {
    if (A->mem_cache_start) A->mem_cache_start(b.mem);
    memcpy(dst, b.cpu, n);
    if (flush && A->mem_cache_end) A->mem_cache_end(b.mem);
    return 0;
}

// ---------------------------------------------------------------------------
// Plan structures
// ---------------------------------------------------------------------------
struct fg_tensor {
    uint32_t cls = 0, dtype = 0, C = 0;
    uint32_t blob_off = 0, blob_len = 0;
    uint64_t bytes = 0;
    int H = 0, W = 0;      // pixel dims for cls 0/1 tensors (0 for flat/const)
    buf_t buf;
};
struct fg_conv {
    int ic = 0, oc = 0, kh = 0, kw = 0, stride = 1, pad = 0, shift = 0, out_dtype = DT_INT8;
    uint32_t woff = 0, wlen = 0, boff = 0, blen = 0;
    int in_t = 0, out_t = 0;
    std::string name;
};
struct fg_op {
    uint32_t kind = 0, a = 0, b = 0, out = 0, p0 = 0, p1 = 0, p2 = 0, p3 = 0;
    uint32_t p4 = 0, p5 = 0, p6 = 0, p7 = 0;
};

struct fg_plan {
    uint32_t H = 0, W = 0, Hp1 = 0, Wp1 = 0;
    uint32_t input_id = 0, output_id = 0;
    std::vector<fg_tensor> tensors;
    std::vector<fg_conv> convs;
    std::vector<fg_op> ops;
    std::vector<uint8_t> blob;
};

static uint32_t rd_u32(const std::vector<uint8_t> &d, size_t &off, bool &ok) {
    if (off + 4 > d.size()) { ok = false; return 0; }
    uint32_t v; memcpy(&v, d.data() + off, 4); off += 4; return v;
}

static bool load_fg_plan(const char *path, fg_plan &P) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return false; }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> d((size_t)sz);
    if (fread(d.data(), 1, d.size(), f) != d.size()) { fclose(f); return false; }
    fclose(f);
    if (d.size() < 8 + 44 || memcmp(d.data(), "XNNLFG1\0", 8) != 0) {
        fprintf(stderr, "bad XNNLFG1 magic\n"); return false;
    }
    size_t off = 8; bool ok = true;
    uint32_t ver = rd_u32(d, off, ok);
    P.H = rd_u32(d, off, ok); P.W = rd_u32(d, off, ok);
    P.Hp1 = rd_u32(d, off, ok); P.Wp1 = rd_u32(d, off, ok);
    uint32_t nt = rd_u32(d, off, ok), nc = rd_u32(d, off, ok), no = rd_u32(d, off, ok);
    P.input_id = rd_u32(d, off, ok); P.output_id = rd_u32(d, off, ok);
    uint32_t blob_size = rd_u32(d, off, ok);
    if (!ok || ver != 1) { fprintf(stderr, "bad XNNLFG1 header\n"); return false; }
    P.tensors.resize(nt);
    for (uint32_t i = 0; i < nt; i++) {
        fg_tensor t;
        uint32_t id = rd_u32(d, off, ok);
        t.cls = rd_u32(d, off, ok); t.dtype = rd_u32(d, off, ok); t.C = rd_u32(d, off, ok);
        t.blob_off = rd_u32(d, off, ok); t.blob_len = rd_u32(d, off, ok);
        if (!ok || id != i) { fprintf(stderr, "bad tensor table\n"); return false; }
        P.tensors[i] = t;
    }
    P.convs.resize(nc);
    for (uint32_t i = 0; i < nc; i++) {
        fg_conv c;
        c.ic = rd_u32(d, off, ok); c.oc = rd_u32(d, off, ok);
        c.kh = rd_u32(d, off, ok); c.kw = rd_u32(d, off, ok);
        c.stride = rd_u32(d, off, ok); c.pad = rd_u32(d, off, ok); c.shift = rd_u32(d, off, ok);
        c.out_dtype = rd_u32(d, off, ok);
        c.woff = rd_u32(d, off, ok); c.wlen = rd_u32(d, off, ok);
        c.boff = rd_u32(d, off, ok); c.blen = rd_u32(d, off, ok);
        c.in_t = rd_u32(d, off, ok); c.out_t = rd_u32(d, off, ok);
        uint32_t nl = rd_u32(d, off, ok);
        if (!ok || off + nl > d.size()) { fprintf(stderr, "bad conv table\n"); return false; }
        c.name.assign((const char *)d.data() + off, nl); off += nl;
        while (off % 4) off++;
        P.convs[i] = c;
    }
    P.ops.resize(no);
    for (uint32_t i = 0; i < no; i++) {
        fg_op o;
        o.kind = rd_u32(d, off, ok); o.a = rd_u32(d, off, ok);
        o.b = rd_u32(d, off, ok); o.out = rd_u32(d, off, ok);
        o.p0 = rd_u32(d, off, ok); o.p1 = rd_u32(d, off, ok);
        o.p2 = rd_u32(d, off, ok); o.p3 = rd_u32(d, off, ok);
        o.p4 = rd_u32(d, off, ok); o.p5 = rd_u32(d, off, ok);
        o.p6 = rd_u32(d, off, ok); o.p7 = rd_u32(d, off, ok);
        P.ops[i] = o;
    }
    if (!ok || off + blob_size != d.size()) {
        fprintf(stderr, "plan size mismatch off=%zu blob=%u file=%zu\n", off, blob_size, d.size());
        return false;
    }
    P.blob.assign(d.begin() + off, d.end());
    return true;
}

// ---------------------------------------------------------------------------
// Runtime state
// ---------------------------------------------------------------------------
struct cplan {
    const fg_conv *cp = nullptr;
    int H = 0, W = 0, IC = 0, OC = 0, KH = 0, KW = 0, S = 1, P = 0;
    int OH = 0, OW = 0;
    int ksize[2], strv[2], padv[4], dilv[2], in_dims[4], w_dims[4], out_dims[4];
    float in_scale = 1.0f, out_scale = 1.0f, ews = 1.0f, ewb = 0.0f, acts = 1.0f, cs = 1.0f, cb = 0.0f;
    int ea[10] = {2, 2, 0, 0, 1, 1, 1, 0, 1, 1};
    std::vector<float> wscale, xs, xb;
    void *cd = nullptr, *di = nullptr, *dw = nullptr, *dout = nullptr, *epl = nullptr, *ep = nullptr;
    buf_t w_buf, sdp_buf;
    int in_t = 0, out_t = 0;
};

struct fg_rt {
    void *dev = nullptr, *xh = nullptr, *stream = nullptr, *sub = nullptr, *exec = nullptr;
    int l2b = 0x100000;
    fg_plan P;
    std::vector<cplan> cp;
    std::vector<void *> keep_desc;
    std::vector<buf_t> keep_buf;
};

static void *mkdesc(fg_rt &R, const int *dims, int rank, int layout, int dtype, const char *name) {
    void *d = nullptr;
    int rc = A->create_desc(&d);
    if (rc || !d) { fprintf(stderr, "create_desc(%s) -> %d\n", name, rc); return nullptr; }
    rc = A->set_desc(d, dims, (unsigned)rank, layout, dtype, 0, std::string(name));
    if (rc) { fprintf(stderr, "set_desc(%s) -> %d\n", name, rc); return nullptr; }
    R.keep_desc.push_back(d);
    return d;
}

static int tens_dtype_size(int dt) {
    switch (dt) { case DT_HALF: return 2; case DT_FLOAT: return 4; case DT_INT32: return 4; default: return 1; }
}

static int init_conv(fg_rt &R, int ci) {
    const fg_conv &cv = R.P.convs[ci];
    cplan &pl = R.cp[ci];
    pl.cp = &cv;
    const fg_tensor &tin = R.P.tensors[cv.in_t], &tout = R.P.tensors[cv.out_t];
    int H = tin.H, W = tin.W;
    if (!tin.W || tin.cls > CLS_L1) { fprintf(stderr, "conv %s: bad input tensor\n", cv.name.c_str()); return -1; }
    pl.in_t = cv.in_t; pl.out_t = cv.out_t;
    pl.H = H; pl.W = W; pl.IC = cv.ic; pl.OC = cv.oc; pl.KH = cv.kh; pl.KW = cv.kw;
    pl.S = cv.stride; pl.P = cv.pad;
    if ((H + 2 * pl.P - pl.KH) < 0 || (H + 2 * pl.P - pl.KH) % pl.S != 0 ||
        (W + 2 * pl.P - pl.KW) < 0 || (W + 2 * pl.P - pl.KW) % pl.S != 0) {
        fprintf(stderr, "conv %s: shape %dx%d incompatible k=%dx%d s=%d p=%d\n",
                cv.name.c_str(), H, W, pl.KH, pl.KW, pl.S, pl.P);
        return -1;
    }
    pl.OH = (H + 2 * pl.P - pl.KH) / pl.S + 1;
    pl.OW = (W + 2 * pl.P - pl.KW) / pl.S + 1;
    if (pl.OH != tout.H || pl.OW != tout.W || tout.C != (uint32_t)cv.oc) {
        fprintf(stderr, "conv %s: out shape %dx%dx%u != computed %dx%dx%d\n",
                cv.name.c_str(), tout.H, tout.W, tout.C, pl.OH, pl.OW, cv.oc);
        return -1;
    }
    if ((int)tin.C != cv.ic) { fprintf(stderr, "conv %s: in C mismatch\n", cv.name.c_str()); return -1; }
    pl.ksize[0] = cv.kh; pl.ksize[1] = cv.kw;
    pl.strv[0] = cv.stride; pl.strv[1] = cv.stride;
    pl.padv[0] = pl.padv[1] = pl.padv[2] = pl.padv[3] = cv.pad;
    pl.dilv[0] = pl.dilv[1] = 1;
    pl.w_dims[0] = cv.oc; pl.w_dims[1] = cv.kh; pl.w_dims[2] = cv.kw; pl.w_dims[3] = cv.ic;
    pl.wscale.resize(cv.oc);
    float ws = ldexpf(1.0f, -cv.shift);
    for (int i = 0; i < cv.oc; i++) pl.wscale[i] = ws;
    pl.xs.resize(cv.oc); pl.xb.resize(cv.oc);
    const int32_t *bp = (const int32_t *)(R.P.blob.data() + cv.boff);
    for (int i = 0; i < cv.oc; i++) { pl.xs[i] = ws; pl.xb[i] = (float)bp[i] * ws; }

    A->create_conv_desc(&pl.cd); A->create_desc(&pl.di); A->create_desc(&pl.dw);
    A->create_desc(&pl.dout);
    A->set_conv_desc(pl.cd, 4, pl.ksize, pl.padv, pl.strv, pl.dilv, 1, 0, 0, 0);
    pl.in_dims[0] = 1; pl.in_dims[1] = H; pl.in_dims[2] = W; pl.in_dims[3] = pl.IC;
    pl.out_dims[0] = 1; pl.out_dims[1] = pl.OH; pl.out_dims[2] = pl.OW; pl.out_dims[3] = pl.OC;
    A->set_desc(pl.di, pl.in_dims, 4, LAYOUT_NHWC, DT_INT8, 0, std::string("in"));
    A->set_desc(pl.dw, pl.w_dims, 4, LAYOUT_NHWC, DT_INT8, 0, std::string("w"));
    A->set_desc(pl.dout, pl.out_dims, 4, LAYOUT_NHWC, cv.out_dtype, 0, std::string("out"));
    A->set_quant(pl.di, false, false, &pl.in_scale, nullptr, DT_FLOAT, DT_FLOAT);
    A->set_quant(pl.dw, true, false, pl.wscale.data(), nullptr, DT_FLOAT, DT_FLOAT);
    A->set_quant(pl.dout, false, false, &pl.out_scale, nullptr, DT_FLOAT, DT_FLOAT);
    A->create_epl_desc(&pl.epl); A->create_epl_params(&pl.ep);
    A->set_epl_desc(pl.epl, pl.ea[0], pl.ea[1], pl.ea[2], pl.ea[3], pl.ea[4],
                    pl.ea[5], pl.ea[6], pl.ea[7], pl.ea[8], pl.ea[9]);
    A->set_epl_params(pl.ep, pl.xs.data(), pl.xb.data(), &pl.ews, &pl.ewb, &pl.acts, &pl.cs, &pl.cb);
    uint32_t t1 = 0, t2 = 0;
    int rr = A->conv_reorder_size(pl.cd, pl.di, pl.dw, nullptr, pl.dout, pl.epl, &t1, &t2);
    if (rr != 0 || t1 == 0) {
        fprintf(stderr, "conv %s (out_dtype=%d): reorder_size -> %d t1=%u t2=%u (shape %dx%d)\n",
                cv.name.c_str(), cv.out_dtype, rr, t1, t2, H, W);
        return -1;
    }
    uint32_t ss = t2 ? t2 : 1024u;
    std::vector<uint8_t> wdst(t1, 0xAA), sdp(ss, 0xBB);
    const void *wptr = R.P.blob.data() + cv.woff;
    int rd = A->conv_reorder(pl.cd, pl.di, pl.dw, (void *)wptr, nullptr, nullptr, pl.dout,
                             pl.epl, pl.ep, wdst.data(), sdp.data());
    if (rd != 0) { fprintf(stderr, "conv %s: reorder -> %d\n", cv.name.c_str(), rd); return -1; }
    if (buf_alloc(R.dev, &pl.w_buf, t1, (cv.name + "_w").c_str())) return -1;
    if (buf_alloc(R.dev, &pl.sdp_buf, ss, (cv.name + "_sdp").c_str())) return -1;
    buf_write(pl.w_buf, wdst.data(), t1);
    buf_write(pl.sdp_buf, sdp.data(), ss);
    return 0;
}

static int launch_exec(fg_rt &R) {
    midaLaunchConfig lc; memset(&lc, 0, sizeof lc);
    lc.cu_num = (uint32_t)env_int("O3NPU_CU", 2);
    lc.performance_level = (uint32_t)env_int("O3NPU_PERF", 2);
    lc.ddr_ratio = 1.0f; lc.fw_timeout = 10000; lc.name = "fsr412_lite_fg";
    int lr = A->stream_launch(R.exec, &lc, R.stream);
    int sr = lr == 0 ? A->stream_sync(R.stream) : lr;
    int su = env_int("XNNLFG_SETTLE_US", 0);
    if (su > 0) usleep((useconds_t)su);
    return lr != 0 ? lr : sr;
}

static int build_ops(fg_rt &R) {
    int flat_layout = env_int("XNNLFG_FLAT_LAYOUT", LAYOUT_NHWC);
    int l2b = env_int("XNNLFG_L2B", R.l2b);
    int max_ops = env_int("XNNLFG_PREFIX", -1);
    for (size_t oi = 0; oi < R.P.ops.size(); oi++) {
        if (max_ops >= 0 && (int)oi >= max_ops) break;
        const fg_op &op = R.P.ops[oi];
        if (op.kind == OP_CONV) {
            if (op.a >= R.cp.size()) { fprintf(stderr, "op%zu bad conv\n", oi); return -1; }
            cplan &pl = R.cp[op.a];
            const fg_tensor &tin = R.P.tensors[pl.in_t], &tout = R.P.tensors[pl.out_t];
            int r = A->conv_create(R.xh, R.sub, (uint32_t)l2b, pl.cd, pl.di, (void *)tin.buf.va,
                                   pl.dw, (void *)pl.w_buf.va, pl.epl, (void *)pl.sdp_buf.va,
                                   pl.dout, (void *)tout.buf.va);
            if (r) {
                fprintf(stderr, "op%zu conv_create %s -> %d\n", oi, pl.cp->name.c_str(), r);
                return -1;
            }
        } else if (op.kind == OP_ACT) {
            const fg_tensor &ti = R.P.tensors[op.a], &to = R.P.tensors[op.out];
            if (!ti.W || ti.C != to.C || ti.H != to.H || ti.W != to.W ||
                ti.dtype != DT_HALF || to.dtype != DT_HALF) {
                fprintf(stderr, "op%zu act bad tensors\n", oi); return -1;
            }
            int dims[4] = {1, ti.H, ti.W, (int)ti.C};
            void *id = mkdesc(R, dims, 4, LAYOUT_NHWC, DT_HALF, "act_in");
            void *od = mkdesc(R, dims, 4, LAYOUT_NHWC, DT_HALF, "act_out");
            if (!id || !od) return -1;
            int r = A->activation(R.xh, R.sub, l2b, id, (void *)ti.buf.va, od,
                                  (void *)to.buf.va, (int)op.p0, 0);
            if (r) { fprintf(stderr, "op%zu activation -> %d\n", oi, r); return -1; }
        } else if (op.kind == OP_QUANT) {
            const fg_tensor &ti = R.P.tensors[op.a], &to = R.P.tensors[op.out];
            const fg_tensor &ts = R.P.tensors[op.p0], &tz = R.P.tensors[op.p1];
            if (!ti.W || ti.C != to.C || ti.H != to.H || ti.W != to.W ||
                ti.dtype != DT_HALF || to.dtype != DT_INT8 ||
                ts.cls != CLS_CONST || tz.cls != CLS_CONST) {
                fprintf(stderr, "op%zu quant bad tensors\n", oi); return -1;
            }
            int dims[4] = {1, ti.H, ti.W, (int)ti.C};
            int sdims[1] = {1};
            void *id = mkdesc(R, dims, 4, LAYOUT_NHWC, DT_HALF, "q_in");
            void *od = mkdesc(R, dims, 4, LAYOUT_NHWC, DT_INT8, "q_out");
            void *sd = mkdesc(R, sdims, 1, LAYOUT_NHWC, DT_HALF, "q_scale");
            void *zd = mkdesc(R, sdims, 1, LAYOUT_NHWC, DT_INT8, "q_zp");
            if (!id || !od || !sd || !zd) return -1;
            int r = A->quantize(R.xh, R.sub, (int)op.p2, (int)op.p3, (int)op.p4,
                                id, (void *)ti.buf.va, sd, (void *)ts.buf.va,
                                zd, (void *)tz.buf.va, od, (void *)to.buf.va);
            if (r) { fprintf(stderr, "op%zu quantize -> %d\n", oi, r); return -1; }
        } else if (op.kind == OP_SCATTER) {
            const fg_tensor &td = R.P.tensors[op.a], &tu = R.P.tensors[op.b];
            const fg_tensor &ti = R.P.tensors[op.p0], &to = R.P.tensors[op.out];
            int crow = (int)op.p1;
            if (crow <= 0 || td.bytes % (uint64_t)crow || to.bytes != td.bytes || ti.blob_len % 4) {
                fprintf(stderr, "op%zu scatter bad sizes\n", oi); return -1;
            }
            uint32_t Rr = (uint32_t)(td.bytes / crow);
            uint32_t K = ti.blob_len / 4;
            if (tu.bytes != (uint64_t)K * crow) {
                fprintf(stderr, "op%zu scatter updates bytes %llu != %u*%d\n", oi,
                        (unsigned long long)tu.bytes, K, crow); return -1;
            }
            int ddims[2] = {(int)Rr, crow};
            int idims[2] = {(int)K, 1};
            int udims[2] = {(int)K, crow};
            void *dd = mkdesc(R, ddims, 2, flat_layout, DT_INT8, "sc_data");
            void *id = mkdesc(R, idims, 2, LAYOUT_LINEAR, DT_INT32, "sc_ind");
            void *ud = mkdesc(R, udims, 2, flat_layout, DT_INT8, "sc_upd");
            void *od = mkdesc(R, ddims, 2, flat_layout, DT_INT8, "sc_out");
            if (!dd || !id || !ud || !od) return -1;
            int r = A->scatternd(R.xh, R.sub, dd, (void *)td.buf.va, id, (void *)ti.buf.va,
                                 ud, (void *)tu.buf.va, od, (void *)to.buf.va, 0);
            if (r) { fprintf(stderr, "op%zu scatternd -> %d\n", oi, r); return -1; }
        } else if (op.kind == OP_GATHER) {
            const fg_tensor &td = R.P.tensors[op.a], &ti = R.P.tensors[op.p0];
            const fg_tensor &to = R.P.tensors[op.out];
            int crow = (int)op.p1, axis = (int)op.p2;
            if (crow <= 0 || td.bytes % (uint64_t)crow || ti.blob_len % 4) {
                fprintf(stderr, "op%zu gather bad sizes\n", oi); return -1;
            }
            uint32_t D = (uint32_t)(td.bytes / crow);
            uint32_t K = ti.blob_len / 4;
            if (to.bytes != (uint64_t)K * crow) {
                fprintf(stderr, "op%zu gather out bytes != K*crow\n", oi); return -1;
            }
            int ddims[2] = {(int)D, crow};
            int idims[1] = {(int)K};
            int odims[2] = {(int)K, crow};
            void *dd = mkdesc(R, ddims, 2, flat_layout, DT_INT8, "ga_data");
            void *id = mkdesc(R, idims, 1, LAYOUT_LINEAR, DT_INT32, "ga_ind");
            void *od = mkdesc(R, odims, 2, flat_layout, DT_INT8, "ga_out");
            if (!dd || !id || !od) return -1;
            int r = A->gather(R.xh, R.sub, axis, dd, (void *)td.buf.va, id, (void *)ti.buf.va,
                              od, (void *)to.buf.va);
            if (r) { fprintf(stderr, "op%zu gather -> %d\n", oi, r); return -1; }
        } else {
            fprintf(stderr, "op%zu unknown kind %u\n", oi, op.kind); return -1;
        }
    }
    return 0;
}

int main(int argc, char **argv) {
    const char *plan_path = nullptr, *in_path = nullptr, *out_path = nullptr;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--plan") && i + 1 < argc) plan_path = argv[++i];
        else if (!strcmp(argv[i], "--input") && i + 1 < argc) in_path = argv[++i];
        else if (!strcmp(argv[i], "--output") && i + 1 < argc) out_path = argv[++i];
        else if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
            fprintf(stderr, "usage: xnnl_fg_rt --plan P.xfg --input in.bin --output out.bin\n");
            return 0;
        } else { fprintf(stderr, "unknown arg %s\n", argv[i]); return 2; }
    }
    if (!plan_path || !in_path || !out_path) {
        fprintf(stderr, "usage: xnnl_fg_rt --plan P.xfg --input in.bin --output out.bin\n");
        return 2;
    }
    fg_rt R;
    if (!load_fg_plan(plan_path, R.P)) return 2;
    uint32_t H = R.P.H, W = R.P.W, Hp1 = R.P.Hp1, Wp1 = R.P.Wp1;
    uint32_t Hp0 = 2 * Hp1, Wp0 = 2 * Wp1;
    double t0 = now_ms();

    // ---- tensor metadata + buffers (allocated after device init) ----
    for (size_t i = 0; i < R.P.tensors.size(); i++) {
        fg_tensor &t = R.P.tensors[i];
        if (t.cls == CLS_L0) { t.H = (int)Hp0; t.W = (int)Wp0; t.bytes = (uint64_t)Hp0 * Wp0 * t.C * tens_dtype_size(t.dtype); }
        else if (t.cls == CLS_L1) { t.H = (int)Hp1; t.W = (int)Wp1; t.bytes = (uint64_t)Hp1 * Wp1 * t.C * tens_dtype_size(t.dtype); }
        else if (t.cls == CLS_CONST) { t.bytes = t.blob_len; }
        else if (t.cls == CLS_SCRATCH) { t.bytes = t.blob_len; }
        else { fprintf(stderr, "tensor %zu bad cls %u\n", i, t.cls); return 2; }
    }

    load_libs(); bind_api();
    midaDeviceConfig devcfg; memset(&devcfg, 0, sizeof devcfg);
    int rc = A->device_get(&R.dev, 0, &devcfg);
    if (rc || !R.dev) { fprintf(stderr, "midaDeviceGet -> %d\n", rc); return 3; }
    rc = A->xcreate(&R.xh, R.dev);
    if (rc || !R.xh) { fprintf(stderr, "xnnlCreate -> %d\n", rc); return 3; }
    midaStreamConfig scfg; memset(&scfg, 0, sizeof scfg); scfg.type = 1;
    rc = A->stream_create(&R.stream, R.dev, &scfg);
    if (rc || !R.stream) { fprintf(stderr, "midaStreamCreate -> %d\n", rc); return 3; }

    double t_alloc0 = now_ms();
    uint64_t total_bytes = 0;
    for (size_t i = 0; i < R.P.tensors.size(); i++) {
        fg_tensor &t = R.P.tensors[i];
        if (t.bytes == 0) t.bytes = 1;
        char nm[32]; snprintf(nm, sizeof nm, "t%zu", i);
        if (buf_alloc(R.dev, &t.buf, t.bytes, nm)) return 3;
        total_bytes += t.bytes;
        if (t.cls == CLS_CONST) buf_write(t.buf, R.P.blob.data() + t.blob_off, t.blob_len);
    }
    double t_alloc = now_ms() - t_alloc0;

    double t_re0 = now_ms();
    R.cp.resize(R.P.convs.size());
    for (size_t ci = 0; ci < R.P.convs.size(); ci++) {
        if (init_conv(R, (int)ci)) return 4;
    }
    double t_re = now_ms() - t_re0;

    double t_sub0 = now_ms();
    if (A->sub_create(&R.sub, R.dev, nullptr) || !R.sub) { fprintf(stderr, "sub_create failed\n"); return 5; }
    if (build_ops(R)) return 5;
    midaSubgraphExecParams eparams; memset(&eparams, 0, sizeof eparams);
    eparams.l2bSize = (uint32_t)env_int("XNNLFG_L2B", 0);
    eparams.vaSize = (uint32_t)env_int("XNNLFG_VA", 0);
    eparams.regFenceFlag = (uint32_t)env_int("XNNLFG_FENCE", 0);
    if (A->sub_instantiate(&R.exec, R.sub, &eparams) || !R.exec) {
        fprintf(stderr, "sub_instantiate failed\n"); return 5;
    }
    double t_sub = now_ms() - t_sub0;

    // ---- stage input into padded x0 ----
    fg_tensor &tin = R.P.tensors[R.P.input_id], &tout = R.P.tensors[R.P.output_id];
    if (tin.H != (int)Hp0 || tin.W != (int)Wp0 || tin.C != 16 || tout.H != (int)Hp0 ||
        tout.W != (int)Wp0 || tout.C != 16) {
        fprintf(stderr, "input/output tensor shape mismatch\n"); return 2;
    }
    size_t want = (size_t)H * W * 16, got = 0;
    std::vector<uint8_t> inbuf(want);
    {
        FILE *fi = fopen(in_path, "rb");
        if (!fi) { perror(in_path); return 1; }
        got = fread(inbuf.data(), 1, want, fi);
        fclose(fi);
        if (got != want) { fprintf(stderr, "short input %zu/%zu\n", got, want); return 1; }
    }
    double t_in0 = now_ms();
    if (A->mem_cache_start) A->mem_cache_start(tin.buf.mem);
    memset(tin.buf.cpu, 0, tin.bytes);
    for (uint32_t y = 0; y < H; y++)
        memcpy((uint8_t *)tin.buf.cpu + (size_t)y * Wp0 * 16,
               inbuf.data() + (size_t)y * W * 16, (size_t)W * 16);
    if (A->mem_cache_end) A->mem_cache_end(tin.buf.mem);
    double t_in = now_ms() - t_in0;

    if (env_int("XNNLFG_DRY", 0)) {
        printf("xnnl_fg_rt: DRY BUILT tensors=%zu convs=%zu ops=%zu bytes=%llu alloc=%.1f re=%.1f sub=%.1f\n",
               R.P.tensors.size(), R.P.convs.size(), R.P.ops.size(),
               (unsigned long long)total_bytes, t_alloc, t_re, t_sub);
        return 0;
    }

    double t_run0 = now_ms();
    int lr = launch_exec(R);
    double t_run = now_ms() - t_run0;

    double t_out0 = now_ms();
    std::vector<uint8_t> outbuf(want);
    if (A->mem_cache_start) A->mem_cache_start(tout.buf.mem);
    for (uint32_t y = 0; y < H; y++)
        memcpy(outbuf.data() + (size_t)y * W * 16,
               (uint8_t *)tout.buf.cpu + (size_t)y * Wp0 * 16, (size_t)W * 16);
    if (A->mem_cache_end) A->mem_cache_end(tout.buf.mem);
    double t_out = now_ms() - t_out0;
    {
        FILE *fo = fopen(out_path, "wb");
        if (!fo) { perror(out_path); return 1; }
        fwrite(outbuf.data(), 1, want, fo);
        fclose(fo);
    }
    printf("xnnl_fg_rt: launch=%d run=%.1f ms | alloc=%.1f re=%.1f sub=%.1f in=%.1f out=%.1f | "
           "init_total=%.1f ms | tensors=%zu convs=%zu ops=%zu buf=%.1f MB | H=%u W=%u Hp0=%u Wp0=%u\n",
           lr, t_run, t_alloc, t_re, t_sub, t_in, t_out, now_ms() - t0,
           R.P.tensors.size(), R.P.convs.size(), R.P.ops.size(),
           (double)total_bytes / 1e6, H, W, Hp0, Wp0);
    return lr == 0 ? 0 : 6;
}
