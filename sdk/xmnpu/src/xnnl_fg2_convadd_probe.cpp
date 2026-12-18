// xnnl_fg2_convadd_probe.cpp - validate 1x1 int8 conv as ADD_SHIFT (a|b -> out),
// VA offset views, timing, and check int8 crop/pad feasibility separately.
//
// Build (same flags as xnnl_conv_probe.cpp):
//   aarch64-linux-android35-clang++ -std=c++17 -O2 -fPIE -pie \
//     -Wl,--dynamic-linker=/system/bin/linker64 -Wl,--allow-shlib-undefined \
//     -Wl,-rpath,/vendor/lib64:/system/lib64 \
//     -o tools/npu/out/xnnl_fg2_convadd_probe tools/npu/src/xnnl_fg2_convadd_probe.cpp -ldl
//
// Usage: ./xnnl_fg2_convadd_probe [all|correct|timing|offset]

#include <dlfcn.h>
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <algorithm>
#include <string>
#include <vector>

struct midaDeviceConfig {
    uint32_t type, reserved04, mode, flag, count, dsmem_large, power_policy;
};
struct midaStreamConfig {
    uint32_t priority, type;
    uint8_t drm_protect, pad[3];
};
struct midaSubgraphStackInfo { uint64_t stack_size; void *stack_mem; };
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
    XNNL_DATA_FLOAT = 0, XNNL_DATA_HALF = 1, XNNL_DATA_INT4 = 2, XNNL_DATA_UINT4 = 3,
    XNNL_DATA_INT8 = 4, XNNL_DATA_UINT8 = 5, XNNL_DATA_INT16 = 6, XNNL_DATA_UINT16 = 7,
    XNNL_DATA_INT32 = 8,
    XNNL_TENSOR_LINEAR = 0, XNNL_TENSOR_NCHW = 1, XNNL_TENSOR_NHWC = 2,
    XNNL_MEM_DDR = 0,
};

struct api_t {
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
    need(g_hxnnl, A->conv_reorder_size, "xnnlConvGetDataReorderSize");
    need(g_hxnnl, A->conv_reorder, "xnnlConvDataReorder");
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
    uint64_t bytes = 0;
};

static int buf_alloc(void *dev, buf_t *b, uint64_t bytes, const char *name) {
    uint64_t want = (bytes + 0xfff) & ~0xfffull;
    int flag = env_int("O3NPU_MEM_FLAG", 5);
    int rc = A->mem_alloc(&b->mem, dev, want, (uint32_t)flag, 0, name);
    if (rc != 0 || !b->mem) {
        fprintf(stderr, "midaMemoryAlloc(%s,%llu) -> %d\n", name,
                (unsigned long long)want, rc);
        return -1;
    }
    b->cpu = A->mem_ptr(b->mem);
    b->va = A->mem_va ? A->mem_va(b->mem) : 0;
    b->bytes = want;
    // cache-clean fix: flush stale/dirty CPU lines immediately after allocation
    if (A->mem_cache_start) A->mem_cache_start(b->mem);
    if (A->mem_cache_end) A->mem_cache_end(b->mem);
    printf("alloc %-10s bytes=%llu cpu=%p va=0x%llx\n", name,
           (unsigned long long)bytes, b->cpu, (unsigned long long)b->va);
    if (!b->cpu || b->va == 0) { fprintf(stderr, "alloc %s: bad cpu/va\n", name); return -1; }
    return 0;
}

static void mem_write(const buf_t &b, size_t off, const void *data, size_t len) {
    if (A->mem_cache_start) A->mem_cache_start(b.mem);
    if (len) memcpy((char *)b.cpu + off, data, len);
    if (A->mem_cache_end) A->mem_cache_end(b.mem);
}

static void mem_fill(const buf_t &b, size_t off, size_t len, uint8_t v) {
    if (A->mem_cache_start) A->mem_cache_start(b.mem);
    if (len) memset((char *)b.cpu + off, v, len);
    if (A->mem_cache_end) A->mem_cache_end(b.mem);
}

static void mem_read(const buf_t &b, size_t off, void *dst, size_t len) {
    if (A->mem_cache_start) A->mem_cache_start(b.mem);
    memcpy(dst, (char *)b.cpu + off, len);
    if (A->mem_cache_end) A->mem_cache_end(b.mem);
}

// ---------------------------------------------------------------------------
// MD5 (compact public-domain style implementation)
// ---------------------------------------------------------------------------
struct MD5 {
    uint32_t a0, b0, c0, d0;
    uint64_t total;
    uint8_t buf[64];
    size_t used;
    MD5() { a0 = 0x67452301; b0 = 0xefcdab89; c0 = 0x98badcfe; d0 = 0x10325476; total = 0; used = 0; }
    static uint32_t rot(uint32_t x, int c) { return (x << c) | (x >> (32 - c)); }
    void block(const uint8_t *p) {
        uint32_t M[16];
        memcpy(M, p, 64);
        uint32_t a = a0, b = b0, c = c0, d = d0;
        static const uint32_t K[64] = {
            0xd76aa478,0xe8c7b756,0x242070db,0xc1bdceee,0xf57c0faf,0x4787c62a,0xa8304613,0xfd469501,
            0x698098d8,0x8b44f7af,0xffff5bb1,0x895cd7be,0x6b901122,0xfd987193,0xa679438e,0x49b40821,
            0xf61e2562,0xc040b340,0x265e5a51,0xe9b6c7aa,0xd62f105d,0x02441453,0xd8a1e681,0xe7d3fbc8,
            0x21e1cde6,0xc33707d6,0xf4d50d87,0x455a14ed,0xa9e3e905,0xfcefa3f8,0x676f02d9,0x8d2a4c8a,
            0xfffa3942,0x8771f681,0x6d9d6122,0xfde5380c,0xa4beea44,0x4bdecfa9,0xf6bb4b60,0xbebfbc70,
            0x289b7ec6,0xeaa127fa,0xd4ef3085,0x04881d05,0xd9d4d039,0xe6db99e5,0x1fa27cf8,0xc4ac5665,
            0xf4292244,0x432aff97,0xab9423a7,0xfc93a039,0x655b59c3,0x8f0ccc92,0xffeff47d,0x85845dd1,
            0x6fa87e4f,0xfe2ce6e0,0xa3014314,0x4e0811a1,0xf7537e82,0xbd3af235,0x2ad7d2bb,0xeb86d391 };
        static const int S[64] = {
            7,12,17,22,7,12,17,22,7,12,17,22,7,12,17,22,
            5,9,14,20,5,9,14,20,5,9,14,20,5,9,14,20,
            4,11,16,23,4,11,16,23,4,11,16,23,4,11,16,23,
            6,10,15,21,6,10,15,21,6,10,15,21,6,10,15,21 };
        for (int i = 0; i < 64; i++) {
            uint32_t F, g;
            if (i < 16) { F = (b & c) | (~b & d); g = i; }
            else if (i < 32) { F = (d & b) | (~d & c); g = (5 * i + 1) & 15; }
            else if (i < 48) { F = b ^ c ^ d; g = (3 * i + 5) & 15; }
            else { F = c ^ (b | ~d); g = (7 * i) & 15; }
            F = F + a + K[i] + M[g];
            a = d; d = c; c = b;
            b = b + rot(F, S[i]);
        }
        a0 += a; b0 += b; c0 += c; d0 += d;
    }
    void update(const void *data, size_t len) {
        const uint8_t *p = (const uint8_t *)data;
        total += len;
        while (len) {
            size_t n = 64 - used; if (n > len) n = len;
            memcpy(buf + used, p, n); used += n; p += n; len -= n;
            if (used == 64) { block(buf); used = 0; }
        }
    }
    std::string hex() {
        uint64_t bits = total * 8;
        uint8_t pad = 0x80; update(&pad, 1);
        uint8_t zero = 0;
        while (used != 56) update(&zero, 1);
        uint8_t lenb[8];
        for (int i = 0; i < 8; i++) lenb[i] = (uint8_t)(bits >> (8 * i));
        update(lenb, 8);
        uint32_t w[4] = {a0, b0, c0, d0};
        uint8_t out[16]; memcpy(out, w, 16);
        char s[33];
        for (int i = 0; i < 16; i++) sprintf(s + 2 * i, "%02x", out[i]);
        s[32] = 0;
        return std::string(s);
    }
};

static std::string md5_of(const void *p, size_t n) {
    MD5 m; m.update(p, n); return m.hex();
}

// ---------------------------------------------------------------------------
// CPU reference
// ---------------------------------------------------------------------------
static inline int clamp_i8(int x) { return x < -128 ? -128 : (x > 127 ? 127 : x); }

static int rne_shift_clamp(int32_t acc, int eo) {
    int32_t q, r;
    if (eo == 0) { q = acc; r = 0; }
    else {
        int32_t D = 1 << eo;
        q = acc / D;
        r = acc % D;
        if (r < 0) { q -= 1; r += D; }
        int32_t twice = 2 * r;
        if (twice > D) q++;
        else if (twice == D && (q & 1)) q++;
    }
    return clamp_i8(q);
}

static uint32_t g_rng = 0x12345678u;
static uint32_t rng_next() {
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 17; g_rng ^= g_rng << 5;
    return g_rng;
}

static void gen_input(std::vector<int8_t> &in, int H, int W) {
    size_t npix = (size_t)H * W;
    in.resize(npix * 32);
    for (size_t p = 0; p < npix; p++) {
        int8_t *px = &in[p * 32];
        for (int c = 0; c < 16; c++) {
            px[c] = (int8_t)(rng_next() & 0xff);
            px[16 + c] = (int8_t)(rng_next() & 0xff);
        }
    }
    // pixel 0: extreme pairs across all channels
    static const int ex[16][2] = {
        {-128,-128},{-128,-127},{-127,-128},{-128,127},{127,-128},{127,127},
        {-128,0},{0,-128},{127,0},{0,127},{-1,0},{0,1},{1,0},{-1,1},{1,1},{1,-1} };
    for (int c = 0; c < 16; c++) { in[c] = (int8_t)ex[c][0]; in[16 + c] = (int8_t)ex[c][1]; }
    // pixel 1: tie / boundary pairs
    static const int ex2[16][2] = {
        {0,1},{1,0},{-1,0},{0,-1},{1,1},{-1,-1},{1,-1},{-1,1},
        {-128,-1},{127,1},{-128,1},{127,-1},{-64,1},{63,1},{-2,1},{2,-1} };
    for (int c = 0; c < 16; c++) { in[32 + c] = (int8_t)ex2[c][0]; in[32 + 16 + c] = (int8_t)ex2[c][1]; }
    // pixel 2: max/min saturation corners
    for (int c = 0; c < 16; c++) { in[64 + c] = (c & 1) ? 127 : -128; in[64 + 16 + c] = (c & 2) ? -128 : 127; }
    // pixel 3: all 127 / all -128
    for (int c = 0; c < 16; c++) { in[96 + c] = (c < 8) ? 127 : -128; in[96 + 16 + c] = (c < 8) ? 127 : -128; }
}

// kind: 0=W[2,1],shift=1; 1=W[1,1],shift=0; 2=W[1,2],shift=1;
//       3=channel permutation W[oc,(oc+3)%16]=1, W[oc,16+(oc+5)%16]=1, shift=0
static void ref_out(const std::vector<int8_t> &in, int H, int W, int kind,
                    std::vector<int8_t> &out) {
    out.resize((size_t)H * W * 16);
    int wA = 1, wB = 1, eo = 0;
    if (kind == 0) { wA = 2; wB = 1; eo = 1; }
    else if (kind == 1) { wA = 1; wB = 1; eo = 0; }
    else if (kind == 2) { wA = 1; wB = 2; eo = 1; }
    else { wA = 1; wB = 1; eo = 0; }
    for (int p = 0; p < H * W; p++) {
        const int8_t *px = &in[(size_t)p * 32];
        for (int oc = 0; oc < 16; oc++) {
            int32_t acc;
            if (kind == 3) acc = (int32_t)px[(oc + 3) % 16] + (int32_t)px[16 + (oc + 5) % 16];
            else acc = (int32_t)px[oc] * wA + (int32_t)px[16 + oc] * wB;
            out[(size_t)p * 16 + oc] = (int8_t)(eo ? rne_shift_clamp(acc, eo) : clamp_i8(acc));
        }
    }
}

// ---------------------------------------------------------------------------
// Conv pipeline setup / execution
// ---------------------------------------------------------------------------
struct conv_ctx {
    int H = 0, W = 0, kind = 0;
    // xnnl descriptors only store pointers to these arrays/scalars; keep them
    // alive for the whole descriptor/node/subgraph lifetime.
    int ksize[4] = {1, 1, 1, 1};
    int strv[4] = {1, 1, 1, 1};
    int padv[4] = {0, 0, 0, 0};
    int dilv[4] = {1, 1, 1, 1};
    int in_dims[4] = {0, 0, 0, 32};
    int w_dims[4] = {16, 1, 1, 32};
    int out_dims[4] = {0, 0, 0, 16};
    int ea[10] = {2, 2, 0, 0, 1, 1, 1, 0, 1, 1};
    float in_scale = 1.0f, out_scale = 1.0f;
    float wscale[16] = {0};
    float xs[16] = {0};
    float xb[16] = {0};
    float ews = 1.0f, ewb = 0.0f, acts = 1.0f, cs = 1.0f, cb = 0.0f;
    void *cd = nullptr, *di = nullptr, *dw = nullptr, *dout = nullptr;
    void *epl = nullptr, *ep = nullptr;
    buf_t wbuf, sdpbuf;
    uint32_t wsize = 0, sdpsize = 0;
};

static void destroy_conv(conv_ctx &c);

static int setup_conv(conv_ctx &c, void *dev, int H, int W, int kind, const char *tag) {
    memset(&c, 0, sizeof c);
    c.H = H; c.W = W; c.kind = kind;
    c.ksize[0] = 1; c.ksize[1] = 1; c.ksize[2] = 1; c.ksize[3] = 1;
    c.strv[0] = 1; c.strv[1] = 1; c.strv[2] = 1; c.strv[3] = 1;
    c.padv[0] = c.padv[1] = c.padv[2] = c.padv[3] = 0;
    c.dilv[0] = c.dilv[1] = c.dilv[2] = c.dilv[3] = 1;
    c.in_dims[0] = 1; c.in_dims[1] = H; c.in_dims[2] = W; c.in_dims[3] = 32;
    c.w_dims[0] = 16; c.w_dims[1] = 1; c.w_dims[2] = 1; c.w_dims[3] = 32;
    c.out_dims[0] = 1; c.out_dims[1] = H; c.out_dims[2] = W; c.out_dims[3] = 16;
    static const int ea_init[10] = {2, 2, 0, 0, 1, 1, 1, 0, 1, 1};
    memcpy(c.ea, ea_init, sizeof c.ea);
    c.in_scale = 1.0f; c.out_scale = 1.0f;
    c.ews = 1.0f; c.ewb = 0.0f; c.acts = 1.0f; c.cs = 1.0f; c.cb = 0.0f;
    A->create_conv_desc(&c.cd);
    A->create_desc(&c.di); A->create_desc(&c.dw); A->create_desc(&c.dout);
    int rc = A->set_conv_desc(c.cd, 4, c.ksize, c.padv, c.strv, c.dilv, 1, 0, 0, 0);
    rc |= A->set_desc(c.di, c.in_dims, 4, XNNL_TENSOR_NHWC, XNNL_DATA_INT8, XNNL_MEM_DDR, std::string("in"));
    rc |= A->set_desc(c.dw, c.w_dims, 4, XNNL_TENSOR_NHWC, XNNL_DATA_INT8, XNNL_MEM_DDR, std::string("w"));
    rc |= A->set_desc(c.dout, c.out_dims, 4, XNNL_TENSOR_NHWC, XNNL_DATA_INT8, XNNL_MEM_DDR, std::string("out"));
    float shift = (kind == 1 || kind == 3) ? 1.0f : 0.5f; // 2^-0 or 2^-1
    for (int i = 0; i < 16; i++) { c.wscale[i] = shift; c.xs[i] = shift; c.xb[i] = 0.0f; }
    rc |= A->set_quant(c.di, false, false, &c.in_scale, nullptr, XNNL_DATA_FLOAT, XNNL_DATA_FLOAT);
    rc |= A->set_quant(c.dw, true, false, c.wscale, nullptr, XNNL_DATA_FLOAT, XNNL_DATA_FLOAT);
    rc |= A->set_quant(c.dout, false, false, &c.out_scale, nullptr, XNNL_DATA_FLOAT, XNNL_DATA_FLOAT);
    A->create_epl_desc(&c.epl);
    rc |= A->set_epl_desc(c.epl, c.ea[0], c.ea[1], c.ea[2], c.ea[3], c.ea[4],
                          c.ea[5], c.ea[6], c.ea[7], c.ea[8], c.ea[9]);
    A->create_epl_params(&c.ep);
    rc |= A->set_epl_params(c.ep, c.xs, c.xb, &c.ews, &c.ewb, &c.acts, &c.cs, &c.cb);
    if (rc) { fprintf(stderr, "[%s] descriptor setup rc=%d\n", tag, rc); destroy_conv(c); return -1; }
    // allocate device buffers before reorder? reorder_size/reorder only need host buffers.
    // logical weights OIHW [oc][1][1][ic], ic in 0..31
    std::vector<int8_t> wlog(16 * 32, 0);
    int wA = 1, wB = 1;
    if (kind == 0) { wA = 2; wB = 1; }
    else if (kind == 2) { wA = 1; wB = 2; }
    for (int oc = 0; oc < 16; oc++) {
        if (kind == 3) {
            wlog[oc * 32 + ((oc + 3) % 16)] = 1;
            wlog[oc * 32 + 16 + ((oc + 5) % 16)] = 1;
        } else {
            wlog[oc * 32 + oc] = (int8_t)wA;
            wlog[oc * 32 + 16 + oc] = (int8_t)wB;
        }
    }
    uint32_t s1 = 0, s2 = 0;
    rc = A->conv_reorder_size(c.cd, c.di, c.dw, nullptr, c.dout, c.epl, &s1, &s2);
    if (rc || !s1) {
        fprintf(stderr, "[%s] reorder_size rc=%d s1=%u s2=%u\n", tag, rc, s1, s2);
        destroy_conv(c);
        return -1;
    }
    uint32_t ss = s2 ? s2 : 4096u;
    std::vector<uint8_t> wdst(s1, 0xAA), sdp(ss, 0xBB);
    rc = A->conv_reorder(c.cd, c.di, c.dw, wlog.data(), nullptr, nullptr, c.dout, c.epl, c.ep,
                         wdst.data(), sdp.data());
    if (rc) { fprintf(stderr, "[%s] conv_reorder rc=%d\n", tag, rc); destroy_conv(c); return -1; }
    c.wsize = s1; c.sdpsize = ss;
    printf("[%s] setup H=%d W=%d kind=%d weightSize=%u sdpSize=%u wdst[0..7]=", tag, H, W, kind, s1, s2);
    for (int i = 0; i < 8 && i < (int)s1; i++) printf("%02x", wdst[i]);
    printf(" sdp[0..7]=");
    for (int i = 0; i < 8 && i < (int)ss; i++) printf("%02x", sdp[i]);
    printf("\n");
    if (buf_alloc(dev, &c.wbuf, s1, (std::string(tag) + "_w").c_str())) { destroy_conv(c); return -1; }
    if (buf_alloc(dev, &c.sdpbuf, ss, (std::string(tag) + "_sdp").c_str())) { destroy_conv(c); return -1; }
    mem_write(c.wbuf, 0, wdst.data(), s1);
    mem_write(c.sdpbuf, 0, sdp.data(), ss);
    return 0;
}

static void destroy_conv(conv_ctx &c) {
    if (c.wbuf.mem) A->mem_free(c.wbuf.mem);
    if (c.sdpbuf.mem) A->mem_free(c.sdpbuf.mem);
    if (c.ep) A->destroy_epl_params(c.ep);
    if (c.epl) A->destroy_epl_desc(c.epl);
    if (c.cd) A->destroy_conv_desc(c.cd);
    if (c.di) A->destroy_desc(c.di);
    if (c.dw) A->destroy_desc(c.dw);
    if (c.dout) A->destroy_desc(c.dout);
    memset(&c, 0, sizeof c);
}

struct run_stats { double avg_ms = 0, min_ms = 0; int iters = 0; };

static int run_conv_dev(conv_ctx &c, void *dev, void *xh, void *stream,
                        uint64_t in_va, uint64_t out_va, int iters, int cu, int perf,
                        run_stats *stats, const char *tag) {
    void *sub = nullptr, *exec = nullptr;
    int rc = A->sub_create(&sub, dev, nullptr);
    if (rc || !sub) { fprintf(stderr, "[%s] sub_create -> %d\n", tag, rc); return -1; }
    uint32_t l2b = (uint32_t)env_int("FG2_L2B", 0x100000);
    rc = A->conv_create(xh, sub, l2b, c.cd, c.di, (void *)in_va, c.dw, (void *)c.wbuf.va,
                        c.epl, (void *)c.sdpbuf.va, c.dout, (void *)out_va);
    if (rc) { fprintf(stderr, "[%s] conv_create -> %d\n", tag, rc); A->sub_destroy(sub); return -1; }
    midaSubgraphExecParams ep;
    memset(&ep, 0, sizeof ep);
    rc = A->sub_instantiate(&exec, sub, &ep);
    if (rc || !exec) { fprintf(stderr, "[%s] instantiate -> %d\n", tag, rc); A->sub_destroy(sub); return -1; }
    midaLaunchConfig lc;
    memset(&lc, 0, sizeof lc);
    lc.cu_num = (uint32_t)cu;
    lc.performance_level = (uint32_t)perf;
    lc.ddr_ratio = 1.0f;
    lc.fw_timeout = 10000;
    lc.name = "fg2_convadd";
    double sum = 0, mn = 1e18;
    for (int it = 0; it < iters; it++) {
        double t0 = now_ms();
        int lr = A->stream_launch(exec, &lc, stream);
        int sr = lr == 0 ? A->stream_sync(stream) : lr;
        double dt = now_ms() - t0;
        if (lr != 0 || sr != 0) {
            fprintf(stderr, "[%s] iter %d launch=%d sync=%d\n", tag, it, lr, sr);
            A->sub_exec_destroy(exec); A->sub_destroy(sub);
            return -1;
        }
        sum += dt; if (dt < mn) mn = dt;
    }
    if (stats) { stats->avg_ms = sum / (iters ? iters : 1); stats->min_ms = mn; stats->iters = iters; }
    A->sub_exec_destroy(exec);
    A->sub_destroy(sub);
    return 0;
}

static int compare_out(const std::vector<int8_t> &got, const std::vector<int8_t> &ref,
                       int H, int W, const char *tag, bool print_mismatch = true) {
    size_t n = ref.size();
    int mism = 0;
    for (size_t i = 0; i < n; i++) {
        if (got[i] != ref[i]) {
            if (mism < 6) {
                size_t p = i / 16, oc = i % 16;
                printf("  MISMATCH [%s] pix=%zu oc=%zu got=%d ref=%d\n",
                       tag, p, oc, (int)got[i], (int)ref[i]);
            }
            mism++;
        }
    }
    if (print_mismatch || mism) {
        printf("  [%s] n=%zu mismatches=%d md5_out=%s md5_ref=%s\n", tag, n, mism,
               md5_of(got.data(), n).c_str(), md5_of(ref.data(), n).c_str());
    }
    return mism;
}

// Try exact HxW first; if xnnl rejects the residual tile (e.g. H=270), search
// bottom/right zero padding up to +16. Returns chosen stored dims in Hp,Wp.
static int find_setup(conv_ctx &c, void *dev, int H, int W, int kind, const char *tag,
                      int *Hp, int *Wp) {
    if (setup_conv(c, dev, H, W, kind, tag) == 0) { *Hp = H; *Wp = W; return 0; }
    for (int dh = 1; dh <= 16; dh++) {
        if (setup_conv(c, dev, H + dh, W, kind, tag) == 0) { *Hp = H + dh; *Wp = W; return 0; }
    }
    for (int dw = 1; dw <= 16; dw++) {
        if (setup_conv(c, dev, H, W + dw, kind, tag) == 0) { *Hp = H; *Wp = W + dw; return 0; }
    }
    for (int dh = 1; dh <= 16; dh++)
        for (int dw = 1; dw <= 16; dw++)
            if (setup_conv(c, dev, H + dh, W + dw, kind, tag) == 0) {
                *Hp = H + dh; *Wp = W + dw; return 0;
            }
    return -1;
}

static int do_correct_one(void *dev, void *xh, void *stream, int H, int W, int kind,
                          std::vector<int8_t> *in_keep = nullptr) {
    conv_ctx c;
    char tag[64];
    int Hp = H, Wp = W;
    snprintf(tag, sizeof tag, "c%d_%dx%d", kind, H, W);
    if (find_setup(c, dev, H, W, kind, tag, &Hp, &Wp)) {
        fprintf(stderr, "[%s] all padded setups failed\n", tag);
        return -1;
    }
    if (Hp != H || Wp != W)
        printf("  [%s] store shape padded to %dx%d\n", tag, Hp, Wp);
    buf_t in, out;
    size_t in_bytes = (size_t)Hp * Wp * 32, out_bytes = (size_t)Hp * Wp * 16;
    if (buf_alloc(dev, &in, in_bytes, "in")) return -1;
    if (buf_alloc(dev, &out, out_bytes, "out")) return -1;
    std::vector<int8_t> in_data, ref;
    gen_input(in_data, Hp, Wp);
    if (Hp > H || Wp > W) {
        for (int y = H; y < Hp; y++)
            memset(&in_data[(size_t)y * Wp * 32], 0, (size_t)Wp * 32);
        if (Wp > W) {
            // only H rows are compared; zero right pad columns for all rows
            for (int y = 0; y < Hp; y++)
                memset(&in_data[((size_t)y * Wp + W) * 32], 0, (size_t)(Wp - W) * 32);
        }
    }
    ref_out(in_data, H, W, kind, ref);
    mem_write(in, 0, in_data.data(), in_bytes);
    mem_fill(out, 0, out_bytes, 0x5A);
    int rc = run_conv_dev(c, dev, xh, stream, in.va, out.va, 1, 2, 2, nullptr, tag);
    if (rc) { fprintf(stderr, "[%s] run failed\n", tag); return -1; }
    std::vector<int8_t> got(out_bytes);
    mem_read(out, 0, got.data(), out_bytes);
    std::vector<int8_t> got_valid((size_t)H * W * 16);
    for (int y = 0; y < H; y++)
        memcpy(&got_valid[(size_t)y * W * 16], &got[(size_t)y * Wp * 16], (size_t)W * 16);
    int mism = compare_out(got_valid, ref, H, W, tag);
    // count extreme/tie pixel region mismatches separately
    int mism_px0_3 = 0;
    for (int p = 0; p < 4 && p < H * W; p++)
        for (int oc = 0; oc < 16; oc++)
            if (got_valid[(size_t)p * 16 + oc] != ref[(size_t)p * 16 + oc]) mism_px0_3++;
    printf("  [%s] mismatches_px0_3=%d nonzero=%d\n", tag, mism_px0_3,
           (int)std::count_if(got.begin(), got.end(), [](int8_t v) { return v != 0; }));
    if (in_keep) *in_keep = in_data;
    A->mem_free(in.mem); A->mem_free(out.mem);
    destroy_conv(c);
    return mism;
}

static void do_timing(void *dev, void *xh, void *stream) {
    printf("\n==== TIMING (1x1 i8 C=32->OC=16, launch+sync wall ms) ====\n");
    const int shapes[][2] = {{8, 12}, {64, 40}, {270, 480}};
    const int cfgs[][2] = {{2, 2}, {1, 0}};
    int iters = env_int("FG2_ITERS", 20);
    int warm = env_int("FG2_WARMUP", 3);
    for (auto &sh : shapes) {
        int H = sh[0], W = sh[1];
        conv_ctx c;
        char tag[64];
        snprintf(tag, sizeof tag, "time_%dx%d", H, W);
        int Hp = H, Wp = W;
        if (find_setup(c, dev, H, W, 0, tag, &Hp, &Wp)) {
            printf("timing %dx%d: no valid stored shape within +16 pad\n", H, W);
            continue;
        }
        if (Hp != H || Wp != W)
            printf("timing %dx%d: stored padded shape %dx%d\n", H, W, Hp, Wp);
        buf_t in, out;
        if (buf_alloc(dev, &in, (size_t)Hp * Wp * 32, "tin")) continue;
        if (buf_alloc(dev, &out, (size_t)Hp * Wp * 16, "tout")) continue;
        std::vector<int8_t> in_data, ref, got((size_t)Hp * Wp * 16);
        gen_input(in_data, Hp, Wp);
        if (Hp > H || Wp > W) {
            for (int y = H; y < Hp; y++)
                memset(&in_data[(size_t)y * Wp * 32], 0, (size_t)Wp * 32);
            if (Wp > W)
                for (int y = 0; y < Hp; y++)
                    memset(&in_data[((size_t)y * Wp + W) * 32], 0, (size_t)(Wp - W) * 32);
        }
        ref_out(in_data, H, W, 0, ref);
        mem_write(in, 0, in_data.data(), in_data.size());
        for (auto &cf : cfgs) {
            run_stats st;
            int rc = run_conv_dev(c, dev, xh, stream, in.va, out.va, warm, cf[0], cf[1], nullptr, tag);
            if (rc) { printf("timing %dx%d CU=%d PERF=%d: warmup failed\n", H, W, cf[0], cf[1]); continue; }
            rc = run_conv_dev(c, dev, xh, stream, in.va, out.va, iters, cf[0], cf[1], &st, tag);
            if (rc) { printf("timing %dx%d CU=%d PERF=%d: failed\n", H, W, cf[0], cf[1]); continue; }
            mem_read(out, 0, got.data(), got.size());
            std::vector<int8_t> got_valid((size_t)H * W * 16);
            for (int y = 0; y < H; y++)
                memcpy(&got_valid[(size_t)y * W * 16], &got[(size_t)y * Wp * 16], (size_t)W * 16);
            int mism = compare_out(got_valid, ref, H, W, tag, false);
            printf("TIMING %dx%d CU=%d PERF=%d iters=%d avg=%.3f ms min=%.3f ms mismatches=%d\n",
                   H, W, cf[0], cf[1], iters, st.avg_ms, st.min_ms, mism);
        }
        A->mem_free(in.mem); A->mem_free(out.mem);
        destroy_conv(c);
    }
}

static void do_offsets(void *dev, void *xh, void *stream) {
    printf("\n==== OFFSET VIEW TESTS (H=64 W=40 kind=0 i8) ====\n");
    int H = 64, W = 40, kind = 0;
    size_t in_bytes = (size_t)H * W * 32, out_bytes = (size_t)H * W * 16;
    conv_ctx c;
    if (setup_conv(c, dev, H, W, kind, "off")) return;
    std::vector<int8_t> in_data, ref;
    gen_input(in_data, H, W);
    ref_out(in_data, H, W, kind, ref);

    // input offsets: single big buffer, same data written at each offset, output at separate buffer
    size_t max_off = 8192;
    buf_t inbig, out_sep;
    if (buf_alloc(dev, &inbig, in_bytes + max_off + 4096, "inbig")) return;
    if (buf_alloc(dev, &out_sep, out_bytes, "outsep")) return;
    mem_fill(inbig, 0, inbig.bytes, 0xCC);
    const size_t in_offsets[] = {0, 16, 32, 64, 128, 256, 512, 4096};
    for (size_t off : in_offsets) {
        if (off + in_bytes > inbig.bytes) continue;
        mem_write(inbig, off, in_data.data(), in_bytes);
        mem_fill(out_sep, 0, out_bytes, 0x5A);
        char tag[48]; snprintf(tag, sizeof tag, "inoff_%zu", off);
        int rc = run_conv_dev(c, dev, xh, stream, inbig.va + off, out_sep.va, 1, 2, 2, nullptr, tag);
        if (rc) { printf("IN_OFFSET %zu: run failed\n", off); continue; }
        std::vector<int8_t> got(out_bytes);
        mem_read(out_sep, 0, got.data(), out_bytes);
        int mism = 0;
        for (size_t i = 0; i < out_bytes; i++) if (got[i] != ref[i]) mism++;
        printf("IN_OFFSET %-5zu: mismatches=%d ok=%d\n", off, mism, mism == 0);
    }

    // output offsets: 3-block layout, middle block check; also small offsets
    size_t stride = (out_bytes + 511) & ~(size_t)511;
    buf_t outbig, in_sep;
    size_t outbig_bytes = 3 * stride + 8192;
    if (buf_alloc(dev, &outbig, outbig_bytes, "outbig")) return;
    if (buf_alloc(dev, &in_sep, in_bytes, "insep")) return;
    mem_write(in_sep, 0, in_data.data(), in_bytes);
    // output offsets to test (0..4096 plus middle block stride, stride+4096)
    std::vector<size_t> out_offsets = {0, 16, 32, 64, 128, 256, 512, 4096, stride, stride + 4096};
    for (size_t off : out_offsets) {
        if (off + out_bytes > outbig_bytes) continue;
        mem_fill(outbig, 0, outbig_bytes, 0xA5);
        char tag[48]; snprintf(tag, sizeof tag, "outoff_%zu", off);
        int rc = run_conv_dev(c, dev, xh, stream, in_sep.va, outbig.va + off, 1, 2, 2, nullptr, tag);
        if (rc) { printf("OUT_OFFSET %zu: run failed\n", off); continue; }
        std::vector<uint8_t> whole(outbig_bytes);
        mem_read(outbig, 0, whole.data(), outbig_bytes);
        int mism = 0;
        for (size_t i = 0; i < out_bytes; i++) if ((int8_t)whole[off + i] != ref[i]) mism++;
        bool pre_ok = true, post_ok = true;
        if (off > 0) {
            for (size_t i = 0; i < off && i < 4096; i++) if (whole[i] != 0xA5) { pre_ok = false; break; }
        }
        for (size_t i = off + out_bytes; i < outbig_bytes && i < off + out_bytes + 4096; i++)
            if (whole[i] != 0xA5) { post_ok = false; break; }
        printf("OUT_OFFSET %-6zu (stride=%zu): mismatches=%d pre_sentinel_ok=%d post_sentinel_ok=%d\n",
               off, stride, mism, pre_ok, post_ok);
    }
    A->mem_free(inbig.mem); A->mem_free(out_sep.mem);
    A->mem_free(outbig.mem); A->mem_free(in_sep.mem);
    destroy_conv(c);
}

int main(int argc, char **argv) {
    const char *mode = argc > 1 ? argv[1] : "all";
    load_libs();
    bind_api();
    void *dev = nullptr, *xh = nullptr, *stream = nullptr;
    midaDeviceConfig dcfg; memset(&dcfg, 0, sizeof dcfg);
    int rc = A->device_get(&dev, 0, &dcfg);
    printf("midaDeviceGet -> %d dev=%p\n", rc, dev);
    if (rc || !dev) return 3;
    rc = A->xcreate(&xh, dev);
    printf("xnnlCreate -> %d handle=%p\n", rc, xh);
    if (rc || !xh) return 3;
    midaStreamConfig scfg; memset(&scfg, 0, sizeof scfg); scfg.type = 1;
    rc = A->stream_create(&stream, dev, &scfg);
    printf("midaStreamCreate -> %d stream=%p\n", rc, stream);
    if (rc || !stream) return 3;

    bool all = !strcmp(mode, "all");
    int total_mism = 0;
    if (all || !strcmp(mode, "correct")) {
        printf("\n==== CORRECTNESS (1x1 i8 conv-add, CPU RNE bit-exact) ====\n");
        const int shapes[][2] = {{8, 12}, {64, 40}, {270, 480}};
        for (int kind = 0; kind < 4; kind++) {
            for (auto &sh : shapes) {
                int m = do_correct_one(dev, xh, stream, sh[0], sh[1], kind);
                if (m < 0) total_mism += 1000000;
                else total_mism += m;
            }
        }
        printf("CORRECTNESS TOTAL mismatches=%d\n", total_mism);
    }
    if (all || !strcmp(mode, "timing")) do_timing(dev, xh, stream);
    if (all || !strcmp(mode, "offset")) do_offsets(dev, xh, stream);

    A->stream_destroy(stream);
    A->xdestroy(xh);
    A->device_release(dev);
    return total_mism ? 1 : 0;
}
