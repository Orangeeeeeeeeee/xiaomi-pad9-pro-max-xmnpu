// xnnl_rt.cpp - device runtime for plans emitted by tools/npu/xnnlc.py.
//
// Loads a self-contained .xplan (XNNLC1 binary plan), runs shape/padding planning
// on-device (xnnlConvGetDataReorderSize), reorders weights/SDP with libxnnl
// (xnnlConvDataReorder), builds xnnl subgraphs (auto-grouping consecutive convs)
// and executes the op program. CPU glue ops implement RNE integer arithmetic
// (relu/add_shift/concat/d2s_add) compatible with the FSR 4.1.2 Lite reference.
//
// Build (NDK r27c):
//   $NDK/aarch64-linux-android35-clang++ -std=c++17 -O3 -fPIE -pie \
//     -Wl,--dynamic-linker=/system/bin/linker64 -Wl,-rpath,/vendor/lib64:/system/lib64 \
//     tools/npu/src/xnnl_rt.cpp -o tools/npu/out/xnnl_rt
//
// Usage:
//   xnnl_rt --plan model.xplan --h H --w W --input in.bin --output out.bin

#include <dlfcn.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <unistd.h>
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
    XNNL_DATA_INT8 = 4,
    XNNL_TENSOR_NHWC = 2,
    XNNL_MEM_DDR = 0,
};
enum { OP_CONV = 1, OP_RELU = 2, OP_ADD_SHIFT = 3, OP_CONCAT = 4, OP_D2S_ADD = 5 };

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
    // Flush any dirty cache lines left by the dmabuf allocator/zeroing before the NPU
    // first writes this buffer: otherwise a later CacheStart() would write stale zeros
    // back to DDR on top of the NPU output (non-deterministic zero 64B chunks).
    if (env_int("XNNLC_ALLOC_CLEAN", 1)) {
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

// ----------------------------------------------------------------------------
// Plan structures
// ----------------------------------------------------------------------------
struct conv_p {
    std::string name;
    int ic = 0, oc = 0, kh = 0, kw = 0, stride = 1, pad = 0, shift = 0;
    uint32_t woff = 0, wlen = 0, boff = 0, blen = 0;
    int in_t = 0, out_t = 0;
};
struct op_p {
    uint32_t kind = 0, a = 0, b = 0, out = 0, p0 = 0, p1 = 0, p2 = 0, p3 = 0;
};
struct plan_file {
    std::string name;
    uint32_t input_id = 0, output_id = 0;
    std::vector<conv_p> convs;
    std::vector<int> tensor_C;
    std::vector<op_p> ops;
    std::vector<uint8_t> blob;
};

static uint32_t rd_u32(const std::vector<uint8_t> &d, size_t &off) {
    if (off + 4 > d.size()) { fprintf(stderr, "plan truncated\n"); exit(2); }
    uint32_t v; memcpy(&v, d.data() + off, 4); off += 4; return v;
}

static bool load_plan_file(const char *path, plan_file &pl) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return false; }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> d((size_t)sz);
    if (fread(d.data(), 1, d.size(), f) != d.size()) { fclose(f); return false; }
    fclose(f);
    if (d.size() < 8 + 28 || memcmp(d.data(), "XNNLC1\0\0", 8) != 0) { fprintf(stderr, "bad plan magic\n"); return false; }
    size_t off = 8;
    uint32_t ver = rd_u32(d, off);
    uint32_t nconvs = rd_u32(d, off), nops = rd_u32(d, off), ntens = rd_u32(d, off);
    uint32_t in_id = rd_u32(d, off), out_id = rd_u32(d, off), blob_size = rd_u32(d, off);
    if (ver != 1) { fprintf(stderr, "unsupported plan version %u\n", ver); return false; }
    pl.input_id = in_id; pl.output_id = out_id;
    for (uint32_t i = 0; i < nconvs; i++) {
        conv_p c;
        c.ic = (int)rd_u32(d, off); c.oc = (int)rd_u32(d, off);
        c.kh = (int)rd_u32(d, off); c.kw = (int)rd_u32(d, off);
        c.stride = (int)rd_u32(d, off); c.pad = (int)rd_u32(d, off); c.shift = (int)rd_u32(d, off);
        c.woff = rd_u32(d, off); c.wlen = rd_u32(d, off); c.boff = rd_u32(d, off); c.blen = rd_u32(d, off);
        c.in_t = (int)rd_u32(d, off); c.out_t = (int)rd_u32(d, off);
        uint32_t nl = rd_u32(d, off);
        if (off + nl > d.size()) { fprintf(stderr, "plan truncated name\n"); return false; }
        c.name.assign((const char *)d.data() + off, nl); off += nl;
        while (off % 4) off++;
        pl.convs.push_back(c);
    }
    pl.tensor_C.resize(ntens, -1);
    for (uint32_t i = 0; i < ntens; i++) {
        uint32_t tid = rd_u32(d, off), C = rd_u32(d, off);
        if (tid >= ntens) { fprintf(stderr, "bad tensor id\n"); return false; }
        pl.tensor_C[tid] = (int)C;
    }
    for (uint32_t i = 0; i < nops; i++) {
        op_p o;
        o.kind = rd_u32(d, off); o.a = rd_u32(d, off); o.b = rd_u32(d, off); o.out = rd_u32(d, off);
        o.p0 = rd_u32(d, off); o.p1 = rd_u32(d, off); o.p2 = rd_u32(d, off); o.p3 = rd_u32(d, off);
        pl.ops.push_back(o);
    }
    if (off + blob_size != d.size()) {
        fprintf(stderr, "plan blob size mismatch: off=%zu blob=%u file=%zu\n", off, blob_size, d.size());
        return false;
    }
    pl.blob.assign(d.begin() + off, d.end());
    return true;
}

// ----------------------------------------------------------------------------
// Runtime state
// ----------------------------------------------------------------------------
struct tstate {
    int H = 0, W = 0, C = 0;      // logical dims
    int storH = 0, storW = 0;     // storage dims (may be padded for conv outputs)
    buf_t buf;
    bool produced_by_conv = false;
    bool npu_written = false;
};
struct cplan {
    const conv_p *cp = nullptr;
    int H = 0, W = 0, IC = 0, OC = 0, KH = 0, KW = 0, S = 1, P = 0;
    int OH = 0, OW = 0, Hp = 0, Wp = 0, OHp = 0, OWp = 0;
    int ksize[2], strv[2], padv[4], dilv[2], in_dims[4], w_dims[4], out_dims[4];
    float in_scale = 1.0f, out_scale = 1.0f, ews = 1.0f, ewb = 0.0f, acts = 1.0f, cs = 1.0f, cb = 0.0f;
    int ea[10] = {2, 2, 0, 0, 1, 1, 1, 0, 1, 1};
    std::vector<float> wscale, xs, xb;
    void *cd = nullptr, *di = nullptr, *dw = nullptr, *dout = nullptr, *epl = nullptr, *ep = nullptr;
    buf_t w_buf, sdp_buf;
    bool own_in = false;
    buf_t in_buf;
    void *in_va = nullptr;
    uint64_t in_size = 0, out_size = 0;
    int in_t = 0, out_t = 0;
};
struct group_t {
    std::vector<int> convs;
    void *sub = nullptr, *exec = nullptr;
    int start_op = -1;
    bool needs_copy = false;   // first conv requires CPU input copy
};
struct rt_t {
    void *dev = nullptr, *xh = nullptr, *stream = nullptr;
    int l2b = 0x100000;
    plan_file pl;
    std::vector<cplan> cp;
    std::vector<tstate> ts;
    std::vector<group_t> groups;
    std::vector<int> op_group;     // >=0: op is first conv of group; -2: conv inside group; -1: non-conv
    int32_t *bias_ptr(int ci) { return (int32_t *)(pl.blob.data() + pl.convs[ci].boff); }
};

static int init_conv(rt_t &R, int ci, const conv_p &cv, int H, int W) {
    cplan &pl = R.cp[ci];
    pl.cp = &cv;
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
    pl.ksize[0] = cv.kh; pl.ksize[1] = cv.kw;
    pl.strv[0] = cv.stride; pl.strv[1] = cv.stride;
    pl.padv[0] = pl.padv[1] = pl.padv[2] = pl.padv[3] = cv.pad;
    pl.dilv[0] = pl.dilv[1] = 1;
    pl.w_dims[0] = cv.oc; pl.w_dims[1] = cv.kh; pl.w_dims[2] = cv.kw; pl.w_dims[3] = cv.ic;
    pl.wscale.resize(cv.oc);
    float ws = ldexpf(1.0f, -cv.shift);
    for (int i = 0; i < cv.oc; i++) pl.wscale[i] = ws;
    pl.xs.resize(cv.oc); pl.xb.resize(cv.oc);
    int32_t *bp = R.bias_ptr(ci);
    for (int i = 0; i < cv.oc; i++) { pl.xs[i] = ws; pl.xb[i] = (float)bp[i] * ws; }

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
            if (rr == 0 && t1 > 0) {
                found = 1; s1 = t1; s2 = t2; pl.Hp = Hp; pl.Wp = Wp; pl.OHp = OHp; pl.OWp = OWp; break;
            }
            A->destroy_desc(pl.di); A->destroy_desc(pl.dw); A->destroy_desc(pl.dout);
            A->destroy_conv_desc(pl.cd); A->destroy_epl_desc(pl.epl); A->destroy_epl_params(pl.ep);
        }
    }
    if (!found) { fprintf(stderr, "conv %s: no valid padded shape (rr=%d)\n", cv.name.c_str(), rr); return -1; }
    pl.in_size = (uint64_t)pl.Hp * pl.Wp * pl.IC;
    pl.out_size = (uint64_t)pl.OHp * pl.OWp * pl.OC;
    uint32_t ss = s2 ? s2 : 1024u;
    std::vector<uint8_t> wdst(s1, 0xAA), sdp(ss, 0xBB);
    const void *wptr = R.pl.blob.data() + cv.woff;
    int rd = A->conv_reorder(pl.cd, pl.di, pl.dw, (void *)wptr, nullptr, nullptr, pl.dout, pl.epl, pl.ep,
                             wdst.data(), sdp.data());
    if (rd != 0) { fprintf(stderr, "conv %s: reorder -> %d\n", cv.name.c_str(), rd); return -1; }
    if (buf_alloc(R.dev, &pl.w_buf, s1, (cv.name + "_w").c_str())) return -1;
    if (buf_alloc(R.dev, &pl.sdp_buf, ss, (cv.name + "_sdp").c_str())) return -1;
    if (A->mem_cache_start) A->mem_cache_start(pl.w_buf.mem);
    memcpy(pl.w_buf.cpu, wdst.data(), s1);
    if (A->mem_cache_end) A->mem_cache_end(pl.w_buf.mem);
    if (A->mem_cache_start) A->mem_cache_start(pl.sdp_buf.mem);
    memcpy(pl.sdp_buf.cpu, sdp.data(), ss);
    if (A->mem_cache_end) A->mem_cache_end(pl.sdp_buf.mem);
    if (pl.Hp != H || pl.Wp != W)
        printf("[plan] conv %-8s in %dx%d -> padded %dx%d (out %dx%d)\n", cv.name.c_str(), H, W, pl.Hp, pl.Wp, pl.OHp, pl.OWp);
    return 0;
}

static int launch_exec(void *exec, rt_t &R, const char *name) {
    midaLaunchConfig lc; memset(&lc, 0, sizeof lc);
    lc.cu_num = (uint32_t)env_int("O3NPU_CU", 2);
    lc.performance_level = (uint32_t)env_int("O3NPU_PERF", 2);
    lc.ddr_ratio = 1.0f; lc.fw_timeout = 10000; lc.name = name;
    int lr = A->stream_launch(exec, &lc, R.stream);
    int sr = lr == 0 ? A->stream_sync(R.stream) : lr;
    { int su = env_int("XNNLC_SETTLE_US", 0); if (su > 0) usleep((useconds_t)su); }
    return lr != 0 ? lr : sr;
}

// ----------------------------------------------------------------------------
// Glue ops (CPU, NHWC int8) with per-row strides
// ----------------------------------------------------------------------------
static void exec_relu(rt_t &R, const op_p &op) {
    tstate &t = R.ts[op.a];
    if (A->mem_cache_start) A->mem_cache_start(t.buf.mem);
    int W = t.W, C = t.C;
    for (int y = 0; y < t.H; y++) {
        int8_t *row = (int8_t *)t.buf.cpu + (size_t)y * t.storW * C;
        size_t n = (size_t)W * C;
        for (size_t i = 0; i < n; i++) if (row[i] < 0) row[i] = 0;
    }
    if (A->mem_cache_end) A->mem_cache_end(t.buf.mem);
    t.npu_written = false;
}

static void exec_add_shift(rt_t &R, const op_p &op) {
    tstate &a = R.ts[op.a], &b = R.ts[op.b], &o = R.ts[op.out];
    int ea = (int)op.p0, eb = (int)op.p1, eo = (int)op.p2;
    if (a.npu_written && A->mem_cache_start) A->mem_cache_start(a.buf.mem);
    if (b.npu_written && A->mem_cache_start) A->mem_cache_start(b.buf.mem);
    if (A->mem_cache_start) A->mem_cache_start(o.buf.mem);
    int W = o.W, C = o.C;
    bool fast_2a_b = (ea == 1 && eb == 0 && eo == 1);
    bool fast_add = (ea == 1 && eb == 1 && eo == 1);
    bool fast_a2b = (ea == 0 && eb == 1 && eo == 0);
    for (int y = 0; y < o.H; y++) {
        const int8_t *ra = (const int8_t *)a.buf.cpu + (size_t)y * a.storW * C;
        const int8_t *rb = (const int8_t *)b.buf.cpu + (size_t)y * b.storW * C;
        int8_t *ro = (int8_t *)o.buf.cpu + (size_t)y * o.storW * C;
        size_t n = (size_t)W * C;
        if (fast_2a_b) {
            for (size_t i = 0; i < n; i++) {
                int x = ((int)ra[i] << 1) + (int)rb[i];
                ro[i] = clamp_i8((x + ((x >> 1) & 1)) >> 1);
            }
        } else if (fast_add) {
            for (size_t i = 0; i < n; i++) ro[i] = clamp_i8((int)ra[i] + (int)rb[i]);
        } else if (fast_a2b) {
            for (size_t i = 0; i < n; i++) ro[i] = clamp_i8((int)ra[i] + 2 * (int)rb[i]);
        } else {
            for (size_t i = 0; i < n; i++) ro[i] = clamp_i8(rne_scaled_add(ra[i], ea, rb[i], eb, eo));
        }
    }
    if (A->mem_cache_end) A->mem_cache_end(o.buf.mem);
    o.npu_written = false;
}

static void exec_concat(rt_t &R, const op_p &op) {
    tstate &a = R.ts[op.a], &b = R.ts[op.b], &o = R.ts[op.out];
    if (a.npu_written && A->mem_cache_start) A->mem_cache_start(a.buf.mem);
    if (b.npu_written && A->mem_cache_start) A->mem_cache_start(b.buf.mem);
    if (A->mem_cache_start) A->mem_cache_start(o.buf.mem);
    int ca = a.C, cb = b.C, co = o.C;
    for (int y = 0; y < o.H; y++) {
        const int8_t *ra = (const int8_t *)a.buf.cpu + (size_t)y * a.storW * ca;
        const int8_t *rb = (const int8_t *)b.buf.cpu + (size_t)y * b.storW * cb;
        int8_t *ro = (int8_t *)o.buf.cpu + (size_t)y * o.storW * co;
        for (int x = 0; x < o.W; x++) {
            memcpy(ro + (size_t)x * co, ra + (size_t)x * ca, ca);
            memcpy(ro + (size_t)x * co + ca, rb + (size_t)x * cb, cb);
        }
    }
    if (A->mem_cache_end) A->mem_cache_end(o.buf.mem);
    o.npu_written = false;
}

static void exec_d2s_add(rt_t &R, const op_p &op) {
    tstate &up = R.ts[op.a], &r = R.ts[op.b], &o = R.ts[op.out];
    if (up.npu_written && A->mem_cache_start) A->mem_cache_start(up.buf.mem);
    if (r.npu_written && A->mem_cache_start) A->mem_cache_start(r.buf.mem);
    if (A->mem_cache_start) A->mem_cache_start(o.buf.mem);
    int OC = o.C;           // 16
    int W2 = o.W;
    (void)W2;
    for (int y = 0; y < up.H; y++) {
        for (int x = 0; x < up.W; x++) {
            const int8_t *u = (const int8_t *)up.buf.cpu + ((size_t)y * up.storW + x) * up.C;
            for (int dy = 0; dy < 2; dy++) {
                for (int dx = 0; dx < 2; dx++) {
                    size_t oi = ((size_t)(2 * y + dy) * o.storW + (2 * x + dx)) * OC;
                    const int8_t *ru = (const int8_t *)r.buf.cpu + oi;
                    const int8_t *uu = u + (dy * 2 + dx) * OC;
                    int8_t *oo = (int8_t *)o.buf.cpu + oi;
                    for (int c = 0; c < OC; c++) oo[c] = clamp_i8((int)ru[c] + (int)uu[c]);
                }
            }
        }
    }
    if (A->mem_cache_end) A->mem_cache_end(o.buf.mem);
    o.npu_written = false;
}

static void copy_to_conv_input(rt_t &R, cplan &pl) {
    tstate &src = R.ts[pl.in_t];
    if (src.npu_written && A->mem_cache_start) A->mem_cache_start(src.buf.mem);
    if (A->mem_cache_start) A->mem_cache_start(pl.in_buf.mem);
    int C = pl.IC;
    int srcRow = src.storW;
    for (int y = 0; y < pl.H; y++) {
        memcpy((int8_t *)pl.in_buf.cpu + (size_t)y * pl.Wp * C,
               (const int8_t *)src.buf.cpu + (size_t)y * srcRow * C,
               (size_t)pl.W * C);
    }
    if (A->mem_cache_end) A->mem_cache_end(pl.in_buf.mem);
}

static void usage() {
    fprintf(stderr, "usage: xnnl_rt --plan PLAN --h H --w W --input in.bin --output out.bin\n");
    exit(1);
}

int main(int argc, char **argv) {
    const char *plan_path = nullptr, *in_path = nullptr, *out_path = nullptr;
    int H = 0, W = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--plan") && i + 1 < argc) plan_path = argv[++i];
        else if (!strcmp(argv[i], "--h") && i + 1 < argc) H = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--w") && i + 1 < argc) W = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--input") && i + 1 < argc) in_path = argv[++i];
        else if (!strcmp(argv[i], "--output") && i + 1 < argc) out_path = argv[++i];
        else usage();
    }
    if (!plan_path || !H || !W || !in_path || !out_path) usage();
    double t_all = now_ms();

    rt_t R;
    if (!load_plan_file(plan_path, R.pl)) return 2;
    plan_file &P = R.pl;
    int nT = (int)P.tensor_C.size();
    int nC = (int)P.convs.size();
    R.ts.resize(nT);
    R.cp.resize(nC);
    if (P.input_id >= (uint32_t)nT || P.output_id >= (uint32_t)nT) { fprintf(stderr, "bad input/output id\n"); return 2; }

    // ---- shape simulation ----
    for (int t = 0; t < nT; t++) { R.ts[t].C = P.tensor_C[t]; }
    R.ts[P.input_id].H = H; R.ts[P.input_id].W = W;
    R.ts[P.input_id].storH = H; R.ts[P.input_id].storW = W;
    for (const op_p &op : P.ops) {
        if (op.kind == OP_CONV) {
            if (op.a >= (uint32_t)nC) { fprintf(stderr, "bad conv idx\n"); return 2; }
            const conv_p &cv = P.convs[op.a];
            tstate &in = R.ts[cv.in_t];
            if (in.H <= 0 || in.W <= 0) { fprintf(stderr, "conv %s: input shape unknown\n", cv.name.c_str()); return 2; }
            if (in.C != cv.ic) { fprintf(stderr, "conv %s: ic mismatch tensor C=%d\n", cv.name.c_str(), in.C); return 2; }
            if ((in.H + 2 * cv.pad - cv.kh) < 0 || (in.H + 2 * cv.pad - cv.kh) % cv.stride != 0 ||
                (in.W + 2 * cv.pad - cv.kw) < 0 || (in.W + 2 * cv.pad - cv.kw) % cv.stride != 0) {
                fprintf(stderr, "conv %s: invalid shape %dx%d k=%dx%d s=%d p=%d\n", cv.name.c_str(),
                        in.H, in.W, cv.kh, cv.kw, cv.stride, cv.pad);
                return 2;
            }
            tstate &out = R.ts[cv.out_t];
            out.H = (in.H + 2 * cv.pad - cv.kh) / cv.stride + 1;
            out.W = (in.W + 2 * cv.pad - cv.kw) / cv.stride + 1;
            if (out.C != cv.oc) { fprintf(stderr, "conv %s: oc mismatch\n", cv.name.c_str()); return 2; }
        } else if (op.kind == OP_RELU) {
            // in place
        } else if (op.kind == OP_ADD_SHIFT) {
            tstate &a = R.ts[op.a], &b = R.ts[op.b], &o = R.ts[op.out];
            if (a.H != b.H || a.W != b.W || a.C != b.C) { fprintf(stderr, "add_shift shape mismatch\n"); return 2; }
            o.H = a.H; o.W = a.W; o.C = a.C; o.storH = o.H; o.storW = o.W;
        } else if (op.kind == OP_CONCAT) {
            tstate &a = R.ts[op.a], &b = R.ts[op.b], &o = R.ts[op.out];
            if (a.H != b.H || a.W != b.W) { fprintf(stderr, "concat H/W mismatch\n"); return 2; }
            o.H = a.H; o.W = a.W; o.C = a.C + b.C; o.storH = o.H; o.storW = o.W;
        } else if (op.kind == OP_D2S_ADD) {
            tstate &u = R.ts[op.a], &r = R.ts[op.b], &o = R.ts[op.out];
            if (u.C % 4 != 0) { fprintf(stderr, "d2s: C%%4 != 0\n"); return 2; }
            int OC = u.C / 4;
            o.C = OC; o.H = u.H * 2; o.W = u.W * 2; o.storH = o.H; o.storW = o.W;
            if (r.H != o.H || r.W != o.W || r.C != OC) { fprintf(stderr, "d2s residual shape mismatch\n"); return 2; }
        } else {
            fprintf(stderr, "unknown op kind %u\n", op.kind); return 2;
        }
    }
    for (int t = 0; t < nT; t++) {
        if (R.ts[t].H == 0) { fprintf(stderr, "tensor %d shape never produced\n", t); return 2; }
        if (!R.ts[t].produced_by_conv) { R.ts[t].storH = R.ts[t].H; R.ts[t].storW = R.ts[t].W; }
    }

    // ---- device / libxnnl init ----
    load_libs(); bind_api();
    midaDeviceConfig devcfg; memset(&devcfg, 0, sizeof devcfg);
    int rc = A->device_get(&R.dev, 0, &devcfg);
    if (rc || !R.dev) { fprintf(stderr, "midaDeviceGet -> %d\n", rc); return 2; }
    rc = A->xcreate(&R.xh, R.dev);
    if (rc || !R.xh) { fprintf(stderr, "xnnlCreate -> %d\n", rc); return 2; }
    midaStreamConfig scfg; memset(&scfg, 0, sizeof scfg); scfg.type = 1;
    rc = A->stream_create(&R.stream, R.dev, &scfg);
    if (rc || !R.stream) { fprintf(stderr, "midaStreamCreate -> %d\n", rc); return 2; }

    double t_init0 = now_ms();
    // ---- per-conv planning (padding search + weight reorder) ----
    for (int ci = 0; ci < nC; ci++) {
        const conv_p &cv = P.convs[ci];
        tstate &in = R.ts[cv.in_t];
        if (init_conv(R, ci, cv, in.H, in.W)) return 3;
        cplan &pl = R.cp[ci];
        tstate &out = R.ts[cv.out_t];
        out.produced_by_conv = true;
        out.storH = pl.OHp; out.storW = pl.OWp;
    }
    // ---- allocate tensor buffers ----
    for (int t = 0; t < nT; t++) {
        tstate &ts = R.ts[t];
        uint64_t bytes = (uint64_t)ts.storH * ts.storW * ts.C;
        if (buf_alloc(R.dev, &ts.buf, bytes, ("t" + std::to_string(t)).c_str())) return 3;
    }
    // ---- decide conv input wiring ----
    for (int ci = 0; ci < nC; ci++) {
        cplan &pl = R.cp[ci];
        tstate &src = R.ts[pl.in_t];
        bool needs_pad = (pl.Hp != pl.H || pl.Wp != pl.W);
        bool direct = false;
        if (!needs_pad) {
            if (src.produced_by_conv) {
                // packed NPU layout requires row stride == logical width W
                if (src.storW == pl.W) direct = true;
            } else {
                direct = true;
            }
        }
        if (direct) {
            pl.own_in = false;
            pl.in_va = (void *)src.buf.va;
        } else {
            pl.own_in = true;
            if (buf_alloc(R.dev, &pl.in_buf, pl.in_size, (P.convs[ci].name + "_in").c_str())) return 3;
            if (A->mem_cache_start) A->mem_cache_start(pl.in_buf.mem);
            memset(pl.in_buf.cpu, 0, pl.in_size);
            if (A->mem_cache_end) A->mem_cache_end(pl.in_buf.mem);
            pl.in_va = (void *)pl.in_buf.va;
        }
    }
    // ---- auto-group consecutive conv ops; split before conv that needs input copy ----
    R.op_group.assign(P.ops.size(), -1);
    int cur = -1;
    for (size_t oi = 0; oi < P.ops.size(); oi++) {
        const op_p &op = P.ops[oi];
        if (op.kind != OP_CONV) { cur = -1; continue; }
        int ci = (int)op.a;
        cplan &pl = R.cp[ci];
        if (cur < 0 || pl.own_in || env_int("XNNLC_NO_GROUP", 0)) {
            group_t g;
            g.start_op = (int)oi;
            g.needs_copy = pl.own_in;
            R.groups.push_back(g);
            cur = (int)R.groups.size() - 1;
            R.op_group[oi] = cur;
        } else {
            R.op_group[oi] = -2;
        }
        R.groups[cur].convs.push_back(ci);
    }
    // ---- build subgraphs ----
    for (group_t &g : R.groups) {
        if (A->sub_create(&g.sub, R.dev, nullptr) || !g.sub) { fprintf(stderr, "sub_create failed\n"); return 4; }
        for (int ci : g.convs) {
            cplan &pl = R.cp[ci];
            tstate &out = R.ts[pl.out_t];
            int r = A->conv_create(R.xh, g.sub, (uint32_t)R.l2b, pl.cd, pl.di, pl.in_va, pl.dw,
                                   (void *)pl.w_buf.va, pl.epl, (void *)pl.sdp_buf.va, pl.dout, (void *)out.buf.va);
            if (r) { fprintf(stderr, "conv_create %s -> %d\n", P.convs[ci].name.c_str(), r); return 4; }
        }
        midaSubgraphExecParams eparams; memset(&eparams, 0, sizeof eparams);
        eparams.l2bSize = (uint32_t)env_int("XNNLC_L2B", 0);
        eparams.vaSize = (uint32_t)env_int("XNNLC_VA", 0);
        eparams.regFenceFlag = (uint32_t)env_int("XNNLC_FENCE", 0);
        if (A->sub_instantiate(&g.exec, g.sub, &eparams) || !g.exec) { fprintf(stderr, "sub_instantiate failed\n"); return 4; }
    }
    double t_init = now_ms() - t_init0;
    printf("xnnl_rt: plan=%s tensors=%d convs=%d ops=%d groups=%d init=%.1f ms\n",
           plan_path, nT, nC, (int)P.ops.size(), (int)R.groups.size(), t_init);

    // ---- load input ----
    tstate &tin = R.ts[P.input_id];
    std::vector<int8_t> in0((size_t)H * W * tin.C);
    {
        FILE *fi = fopen(in_path, "rb");
        if (!fi) { perror(in_path); return 1; }
        if (fread(in0.data(), 1, in0.size(), fi) != in0.size()) { fprintf(stderr, "short input (%zu expected)\n", in0.size()); fclose(fi); return 1; }
        fclose(fi);
    }
    if (A->mem_cache_start) A->mem_cache_start(tin.buf.mem);
    memcpy(tin.buf.cpu, in0.data(), in0.size());
    if (A->mem_cache_end) A->mem_cache_end(tin.buf.mem);
    tin.npu_written = false;
    int prime_pm = env_int("XNNLC_PRIME_OUT", 0);
    if (prime_pm) {
        tstate &tp = R.ts[P.output_id];
        size_t nb = (size_t)H * W * tp.C;
        if (prime_pm == 4) {
            memset(tp.buf.cpu, 0x55, nb);
        } else if (prime_pm == 5) {
            volatile uint8_t s = 0; const volatile uint8_t *p = (const volatile uint8_t *)tp.buf.cpu;
            for (size_t i = 0; i < nb; i += 64) s ^= p[i]; (void)s;
        } else if (prime_pm == 6) {
            if (A->mem_cache_start) A->mem_cache_start(tp.buf.mem);
            if (A->mem_cache_end) A->mem_cache_end(tp.buf.mem);
        } else {
            if (A->mem_cache_start) A->mem_cache_start(tp.buf.mem);
            if (prime_pm == 1 || prime_pm == 3) memset(tp.buf.cpu, 0x55, nb);
            else if (prime_pm == 2) { volatile uint8_t s = 0; const volatile uint8_t *p = (const volatile uint8_t *)tp.buf.cpu; for (size_t i = 0; i < nb; i += 64) s ^= p[i]; (void)s; }
            if (A->mem_cache_end) A->mem_cache_end(tp.buf.mem);
        }
    }

    // ---- execute op program ----
    double t_frame = now_ms();
    double t_launch = 0, t_glue = 0, t_copy = 0;
    for (size_t oi = 0; oi < P.ops.size(); oi++) {
        const op_p &op = P.ops[oi];
        if (op.kind == OP_CONV) {
            int gidx = R.op_group[oi];
            if (gidx < 0) continue;   // member of an already-launched group
            group_t &g = R.groups[gidx];
            if (g.needs_copy) {
                double s = now_ms();
                copy_to_conv_input(R, R.cp[g.convs[0]]);
                t_copy += now_ms() - s;
            }
            double s = now_ms();
            int r = launch_exec(g.exec, R, "xnnlc");
            t_launch += now_ms() - s;
            if (r) { fprintf(stderr, "launch group %d -> %d\n", gidx, r); return 5; }
            for (int ci : g.convs) R.ts[R.cp[ci].out_t].npu_written = true;
        } else {
            double s = now_ms();
            if (op.kind == OP_RELU) exec_relu(R, op);
            else if (op.kind == OP_ADD_SHIFT) exec_add_shift(R, op);
            else if (op.kind == OP_CONCAT) exec_concat(R, op);
            else if (op.kind == OP_D2S_ADD) exec_d2s_add(R, op);
            else { fprintf(stderr, "unknown op in run\n"); return 5; }
            t_glue += now_ms() - s;
        }
    }
    double t_frame_total = now_ms() - t_frame;
    double t_wall = now_ms() - t_all;

    // ---- read output ----
    tstate &tout = R.ts[P.output_id];
    size_t nout = (size_t)H * W * tout.C;
    if (P.output_id == P.input_id) nout = (size_t)tout.H * tout.W * tout.C;
    if (getenv("XNNLC_READ_TEST") && tout.npu_written && A->mem_cache_start && A->mem_cache_end) {
        std::vector<int8_t> bA(nout), bB(nout), bC(nout), bD(nout), bE(nout);
        std::vector<uint8_t> evict(64u << 20, 0x5a);
        auto do_evict = [&]() { volatile uint64_t s = 0; for (size_t i = 0; i < evict.size(); i += 64) { evict[i] = (uint8_t)(i * 7 + 1); s += evict[i]; } (void)s; };
        // A: documented order start -> copy -> end
        int rA = A->mem_cache_start(tout.buf.mem);
        memcpy(bA.data(), tout.buf.cpu, nout);
        int rA2 = A->mem_cache_end(tout.buf.mem);
        do_evict();
        // B: end first -> copy -> start
        int rB = A->mem_cache_end(tout.buf.mem);
        memcpy(bB.data(), tout.buf.cpu, nout);
        int rB2 = A->mem_cache_start(tout.buf.mem);
        do_evict();
        // C: start -> end -> copy
        int rC = A->mem_cache_start(tout.buf.mem);
        int rC2 = A->mem_cache_end(tout.buf.mem);
        memcpy(bC.data(), tout.buf.cpu, nout);
        do_evict();
        // D: no cache ops, after eviction
        memcpy(bD.data(), tout.buf.cpu, nout);
        do_evict();
        // E: after eviction, start -> copy
        int rE = A->mem_cache_start(tout.buf.mem);
        memcpy(bE.data(), tout.buf.cpu, nout);
        fprintf(stderr, "readtest rc A=%d,%d B=%d,%d C=%d,%d E=%d\n", rA, rA2, rB, rB2, rC, rC2, rE);
        const char *names[5] = {"/data/local/tmp/rt_A.bin", "/data/local/tmp/rt_B.bin",
                                "/data/local/tmp/rt_C.bin", "/data/local/tmp/rt_D.bin",
                                "/data/local/tmp/rt_E.bin"};
        const std::vector<int8_t> *bs[5] = {&bA, &bB, &bC, &bD, &bE};
        for (int k = 0; k < 5; k++) {
            FILE *f = fopen(names[k], "wb");
            if (f) { fwrite(bs[k]->data(), 1, nout, f); fclose(f); }
        }
    }
    if (tout.npu_written && A->mem_cache_start) A->mem_cache_start(tout.buf.mem);
    FILE *fo = fopen(out_path, "wb");
    if (!fo) { perror(out_path); return 5; }
    fwrite(tout.buf.cpu, 1, nout, fo);
    fclose(fo);
    long long sum = 0; int mn = 127, mx = -128, nz = 0;
    const int8_t *outp = (const int8_t *)tout.buf.cpu;
    for (size_t i = 0; i < nout; i++) { int8_t v = outp[i]; sum += v; mn = std::min(mn, (int)v); mx = std::max(mx, (int)v); if (v) nz++; }
    printf("out: n=%zu sum=%lld min=%d max=%d mean=%.3f nonzero=%d\n", nout, sum, mn, mx, (double)sum / (double)nout, nz);
    if (const char *dd = getenv("XNNLC_DUMP")) {
        for (int t = 0; t < nT; t++) {
            tstate &ts = R.ts[t];
            if (ts.H <= 0 || !ts.buf.cpu) continue;
            if (ts.npu_written && A->mem_cache_start) A->mem_cache_start(ts.buf.mem);
            char path[512];
            snprintf(path, sizeof path, "%s/t%d_%dx%dx%d.bin", dd, t, ts.H, ts.W, ts.C);
            FILE *fd = fopen(path, "wb");
            if (fd) {
                for (int y = 0; y < ts.H; y++)
                    fwrite((const int8_t *)ts.buf.cpu + (size_t)y * ts.storW * ts.C, 1, (size_t)ts.W * ts.C, fd);
                fclose(fd);
            }
        }
    }
    printf("frame: total=%.1f ms (launch+sync=%.1f, glue=%.1f, copy=%.1f, other=%.1f) wall=%.1f ms\n",
           t_frame_total, t_launch, t_glue, t_copy, t_frame_total - t_launch - t_glue - t_copy, t_wall);
    return 0;
}
