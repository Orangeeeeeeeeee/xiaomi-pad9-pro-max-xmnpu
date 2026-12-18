// xnnl_matmul_probe.cpp - O3 NPU (bellv100) real-device probe for xnnlMatmulCreateGraph.
//
// Static ABI recovered from rom/vendor_root/lib64/libxnnl.so (0x5d386c):
//   int xnnlMatmulCreateGraph(
//       handle, subgraph,
//       inDesc, inPtr, wDesc, wPtr,
//       ewDataDesc, ewDataPtr, gwDesc, gwPtr,
//       outDesc, outPtr, eplDesc, bool transposedW, uint32_t flag);
//   obj offsets in ParamCheck (0x5cf8c0):
//     +0x20 handle, +0x28 sub, +0x30 inDesc, +0x38 wDesc, +0x40 ewDataDesc,
//     +0x48 outDesc, +0x50 inPtr, +0x58 wPtr, +0x60 ewDataPtr, +0x68 gwDesc,
//     +0x70 gwPtr, +0x78 outPtr, +0x80 eplDesc, +0x88 transposedW, +0x8c flag.
//   epilogue descriptor fields (xnnlSetEpilogueDescriptor(ep, xScaleMode, xBiasMode,
//     act1Op, ewOp, ewScaleMode, ewBiasMode, actScaleMode, act2Op, cScaleMode, cBiasMode)):
//     +0x00 act1Op, +0x04 act2Op, +0x08 ewOp, +0x0c xScaleMode, +0x10 xBiasMode,
//     +0x14 ewScaleMode, +0x18 ewBiasMode, +0x1c actScaleMode, +0x20 cScaleMode,
//     +0x24 cBiasMode.
//   ParamCheck: rank=4 layout=NHWC in=[1,1,M,K] out=[1,1,M,N]; w=[1,1,K,N] if tw=0
//     else [1,1,N,K]; in/out/ew dtype in {HALF,INT8,UINT8,INT16,UINT16};
//     eplDesc if non-null: act1Op=0, act2Op=0, ewOp in [0,6], actScaleMode=0.
//
// Build:
//   tools/android-ndk-r27c/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android35-clang++ \
//     -std=c++17 -O2 -fPIE -pie -Wl,--dynamic-linker=/system/bin/linker64 \
//     -Wl,--allow-shlib-undefined -Wl,-rpath,/vendor/lib64:/system/lib64 -ldl \
//     tools/npu/src/xnnl_matmul_probe.cpp -o tools/npu/out/xnnl_matmul_probe
// Run on tablet (one case per process; timeout 30 outer):
//   LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu/lib:/vendor/lib64:/system/lib64 \
//     timeout 30 /data/local/tmp/fsr4_npu/matmul/xnnl_matmul_probe basic
//   ... xnnl_matmul_probe add     (identity weights + ewData residual ADD)
// Env knobs: MM_M MM_K MM_N MM_DT_IN MM_DT_W MM_DT_OUT MM_DT_EW MM_TW
//   MM_EW(0/1) MM_EWOP(5=ADD,6=SUB,2=MUL) MM_EPL(0=none,1=ew/add epl) MM_FLAG
//   O3NPU_MEM_FLAG MM_L2B MM_VA MM_FW_TIMEOUT MM_CU MM_PERF MM_PREFILL
//   MM_W_FILL(0=random,1=identity) MM_VERBOSE

#include <dlfcn.h>
#include <signal.h>
#include <sys/wait.h>
#include <ucontext.h>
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
    DT_INT4 = 2,
    DT_UINT4 = 3,
    DT_INT8 = 4,
    DT_UINT8 = 5,
    DT_INT16 = 6,
    DT_UINT16 = 7,
    DT_INT32 = 8,
    DT_UINT32 = 9,
    LAYOUT_LINEAR = 0,
    LAYOUT_NCHW = 1,
    LAYOUT_NHWC = 2,
    MEM_DDR = 0,
};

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
    int (*stream_launch)(void *, midaLaunchConfig *, void *);
    int (*stream_sync)(void *);

    int (*xcreate)(void **, void *);
    int (*create_desc)(void **);
    int (*destroy_desc)(void *);
    int (*set_desc)(void *, const int *, unsigned, int, int, int, std::string);

    int (*mm_create)(void *, void *, const void *, const void *, const void *, const void *,
                     const void *, const void *, const void *, const void *, const void *,
                     const void *, const void *, bool, uint32_t);
    int (*create_epl_desc)(void **);
    int (*destroy_epl_desc)(void *);
    int (*set_epl_desc)(void *, int, int, int, int, int, int, int, int, int, int);
    int (*create_epl_params)(void **);
    int (*destroy_epl_params)(void *);
    int (*set_epl_params)(void *, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
    int (*mm_get_reorder_size)(void *, void *, void *);
    int (*mm_data_reorder)(void *, void *, void *, void *);
};

static api_t *A;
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
    void *h1 = dlopen(pnumd, RTLD_NOW | RTLD_GLOBAL);
    if (!h1) { fprintf(stderr, "dlopen %s: %s\n", pnumd, dlerror()); exit(2); }
    void *h2 = dlopen(pxnnl, RTLD_NOW | RTLD_GLOBAL);
    if (!h2) { fprintf(stderr, "dlopen %s: %s\n", pxnnl, dlerror()); exit(2); }
    A = (api_t *)calloc(1, sizeof(api_t));
    need(h1, A->device_get, "midaDeviceGet");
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
    need(h1, A->stream_launch, "midaStreamLaunchSubgraphAsync");
    need(h1, A->stream_sync, "midaStreamSynchronize");
    need(h2, A->xcreate, "xnnlCreate");
    need(h2, A->create_desc, "xnnlCreateTensorDescriptor");
    need(h2, A->destroy_desc, "xnnlDestroyTensorDescriptor");
    need(h2, A->set_desc, "xnnlSetTensorDescriptor");
    need(h2, A->mm_create, "xnnlMatmulCreateGraph");
    need(h2, A->create_epl_desc, "xnnlCreateEpilogueDescriptor");
    need(h2, A->destroy_epl_desc, "xnnlDestroyEpilogueDescriptor");
    need(h2, A->set_epl_desc, "xnnlSetEpilogueDescriptor");
    A->create_epl_params = reinterpret_cast<int (*)(void **)>(dlsym(h2, "xnnlCreateEpilogueParams"));
    A->destroy_epl_params = reinterpret_cast<int (*)(void *)>(dlsym(h2, "xnnlDestroyEpilogueParams"));
    A->set_epl_params = reinterpret_cast<int (*)(void *, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t,
                                                 uint64_t, uint64_t)>(dlsym(h2, "xnnlSetEpilogueParams"));
    A->mm_get_reorder_size = reinterpret_cast<int (*)(void *, void *, void *)>(dlsym(h2, "xnnlMatmulGetDataReorderSize"));
    A->mm_data_reorder = reinterpret_cast<int (*)(void *, void *, void *, void *)>(dlsym(h2, "xnnlMatmulDataReorder"));
}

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
    if (!b->cpu || b->va == 0) {
        fprintf(stderr, "alloc %s: bad cpu/va\n", name);
        return -1;
    }
    if (A->mem_cache_start) A->mem_cache_start(b->mem);
    if (A->mem_cache_end) A->mem_cache_end(b->mem);
    return 0;
}

static void buf_free(buf_t &b) {
    if (b.mem && A->mem_free) A->mem_free(b.mem);
    b.mem = nullptr;
    b.cpu = nullptr;
    b.va = 0;
}

static void buf_write(buf_t &b, const void *data, size_t n) {
    if (A->mem_cache_start) A->mem_cache_start(b.mem);
    memcpy(b.cpu, data, std::min((size_t)b.bytes, n));
    if (A->mem_cache_end) A->mem_cache_end(b.mem);
}

static void buf_fill(buf_t &b, uint8_t v) {
    if (A->mem_cache_start) A->mem_cache_start(b.mem);
    memset(b.cpu, v, (size_t)b.bytes);
    if (A->mem_cache_end) A->mem_cache_end(b.mem);
}

static void buf_read(buf_t &b, void *out, size_t n) {
    if (A->mem_cache_start) A->mem_cache_start(b.mem);
    memcpy(out, b.cpu, std::min((size_t)b.bytes, n));
    if (A->mem_cache_end) A->mem_cache_end(b.mem);
}

static void *new_sub(const char *label) {
    void *s = nullptr;
    int rc = A->sub_create(&s, g_dev, nullptr);
    if (rc != 0 || !s) {
        printf("[%s] sub_create -> rc=%d\n", label, rc);
        return nullptr;
    }
    return s;
}

static void *mkdesc(const int *dims, int rank, int layout, int dtype, const char *name) {
    void *d = nullptr;
    int rc = A->create_desc(&d);
    if (rc != 0 || !d) {
        printf("  create_desc(%s) -> %d\n", name, rc);
        return nullptr;
    }
    rc = A->set_desc(d, dims, (unsigned)rank, layout, dtype, MEM_DDR, std::string(name));
    if (rc != 0) printf("  set_desc(%s) -> %d\n", name, rc);
    return d;
}

static int dtsize(int dt) {
    switch (dt) {
    case DT_FLOAT: case DT_INT32: case DT_UINT32: return 4;
    case DT_HALF: case DT_INT16: case DT_UINT16: return 2;
    default: return 1;
    }
}

static uint16_t f2h(float f) {
    _Float16 h = (_Float16)f;
    uint16_t u;
    memcpy(&u, &h, 2);
    return u;
}
static float h2f(uint16_t u) {
    _Float16 h;
    memcpy(&h, &u, 2);
    return (float)h;
}

static double get_real(const uint8_t *p, int dt) {
    if (dt == DT_HALF) { uint16_t u; memcpy(&u, p, 2); return h2f(u); }
    if (dt == DT_FLOAT) { float f; memcpy(&f, p, 4); return f; }
    if (dt == DT_INT8) return (double)(int8_t)p[0];
    if (dt == DT_UINT8) return (double)p[0];
    if (dt == DT_INT16) { int16_t x; memcpy(&x, p, 2); return x; }
    if (dt == DT_UINT16) { uint16_t x; memcpy(&x, p, 2); return x; }
    if (dt == DT_INT32) { int32_t x; memcpy(&x, p, 4); return x; }
    if (dt == DT_UINT32) { uint32_t x; memcpy(&x, p, 4); return x; }
    return 0;
}

static void put_real(uint8_t *p, int dt, double v) {
    if (dt == DT_HALF) { uint16_t u = f2h((float)v); memcpy(p, &u, 2); }
    else if (dt == DT_FLOAT) { float f = (float)v; memcpy(p, &f, 4); }
    else if (dt == DT_INT8) p[0] = (uint8_t)(int8_t)llround(v);
    else if (dt == DT_UINT8) p[0] = (uint8_t)llround(v);
    else if (dt == DT_INT16) { int16_t x = (int16_t)llround(v); memcpy(p, &x, 2); }
    else if (dt == DT_UINT16) { uint16_t x = (uint16_t)llround(v); memcpy(p, &x, 2); }
    else if (dt == DT_INT32) { int32_t x = (int32_t)llround(v); memcpy(p, &x, 4); }
    else if (dt == DT_UINT32) { uint32_t x = (uint32_t)llround(v); memcpy(p, &x, 4); }
}

// Deterministic small integer-ish operand kept exactly representable in HALF.
static uint32_t g_lcg = 0x12345678u;
static int rnd_small(int lo, int hi) {
    g_lcg = g_lcg * 1664525u + 1013904223u;
    return lo + (int)((g_lcg >> 16) % (uint32_t)(hi - lo + 1));
}

struct cfg_t {
    int M = 64, K = 64, N = 64;
    int dt_in = DT_HALF, dt_w = DT_HALF, dt_out = DT_HALF, dt_ew = DT_HALF;
    int tw = 0;
    int use_ew = 0;      // ewDataDesc/ewDataPtr + epilogue ewOp
    int ewop = 5;        // XNNL_EW_OP_ADD
    int use_epl = 0;     // epilogue descriptor (with ewOp=ewop)
    int flag = 0;        // uint32 arg14
    int w_fill = 0;      // 0 random, 1 identity
    int prefill_out = 0; // prefill output buffer with 0xCD
    int rne_mode = 0;    // deterministic RNE/saturation check for INT8-out + HALF ew ADD
};

static bool is_int_dt(int dt) { return dt == DT_INT8 || dt == DT_UINT8 || dt == DT_INT16 || dt == DT_UINT16; }

static void read_cfg(cfg_t &c) {
    c.M = env_int("MM_M", c.M);
    c.K = env_int("MM_K", c.K);
    c.N = env_int("MM_N", c.N);
    c.dt_in = env_int("MM_DT_IN", c.dt_in);
    c.dt_w = env_int("MM_DT_W", c.dt_w);
    c.dt_out = env_int("MM_DT_OUT", c.dt_out);
    c.dt_ew = env_int("MM_DT_EW", c.dt_ew);
    c.tw = env_int("MM_TW", c.tw);
    c.ewop = env_int("MM_EWOP", c.ewop);
    c.use_ew = env_int("MM_EW", c.use_ew);
    c.use_epl = env_int("MM_EPL", c.use_epl);
    c.flag = env_int("MM_FLAG", c.flag);
    c.w_fill = env_int("MM_W_FILL", c.w_fill);
    c.prefill_out = env_int("MM_PREFILL", c.prefill_out);
}

static int run_case(const char *label, const cfg_t &c) {
    printf("== [%s] M=%d K=%d N=%d dt(in=%d w=%d out=%d ew=%d) tw=%d ew=%d ewop=%d epl=%d flag=%d wfill=%d prefill=%d\n",
           label, c.M, c.K, c.N, c.dt_in, c.dt_w, c.dt_out, c.dt_ew, c.tw, c.use_ew, c.ewop,
           c.use_epl, c.flag, c.w_fill, c.prefill_out);
    int M = c.M, K = c.K, N = c.N;
    int in_dims[4] = {1, 1, M, K};
    int w_dims[4] = {1, 1, c.tw ? N : K, c.tw ? K : N};
    int out_dims[4] = {1, 1, M, N};
    int ew_dims[4] = {1, 1, M, N};
    size_t in_sz = (size_t)M * K * dtsize(c.dt_in);
    size_t w_sz = (size_t)K * N * dtsize(c.dt_w);
    size_t out_sz = (size_t)M * N * dtsize(c.dt_out);
    size_t ew_sz = (size_t)M * N * dtsize(c.dt_ew);

    // ---- host data ----
    std::vector<uint8_t> in_b(in_sz), w_b(w_sz), ew_b(ew_sz), out_b(out_sz, 0);
    for (int r = 0; r < M; r++)
        for (int k = 0; k < K; k++) {
            double v;
            if (c.rne_mode) v = (double)((int)(((size_t)r * K + k) * 73 + 19) % 256 - 128);
            else if (is_int_dt(c.dt_in)) v = rnd_small(-3, 3);
            else v = rnd_small(-4, 4) * 0.5;
            put_real(&in_b[((size_t)r * K + k) * dtsize(c.dt_in)], c.dt_in, v);
        }
    if (c.w_fill == 1) {
        if (K != N) { printf("identity weight requires K==N\n"); return -1; }
        for (int k = 0; k < K; k++)
            for (int n = 0; n < N; n++) {
                double v = (k == n) ? 1.0 : 0.0;
                // tw=0: w desc [1,1,K,N], flat [k][n]; tw=1: desc [1,1,N,K], flat [n][k]
                size_t idx = c.tw ? ((size_t)n * K + k) : ((size_t)k * N + n);
                put_real(&w_b[idx * dtsize(c.dt_w)], c.dt_w, v);
            }
    } else {
        for (int k = 0; k < K; k++)
            for (int n = 0; n < N; n++) {
                double v = is_int_dt(c.dt_w) ? rnd_small(-2, 2) : rnd_small(-4, 4) * 0.5;
                size_t idx = c.tw ? ((size_t)n * K + k) : ((size_t)k * N + n);
                put_real(&w_b[idx * dtsize(c.dt_w)], c.dt_w, v);
            }
    }
    for (int r = 0; r < M; r++)
        for (int n = 0; n < N; n++) {
            double v;
            static const double tie_vals[16] = {0.5,-0.5,1.5,-1.5,2.5,-2.5,0.25,-0.25,0.75,-0.75,1.25,-1.25,100.0,-100.0,0.0,127.5};
            if (c.rne_mode) v = tie_vals[((size_t)r * N + n) % 16];
            else if (is_int_dt(c.dt_ew)) v = rnd_small(-8, 8);
            else v = rnd_small(-8, 8) * 0.25;
            put_real(&ew_b[((size_t)r * N + n) * dtsize(c.dt_ew)], c.dt_ew, v);
        }

    // ---- CPU reference ----
    std::vector<double> ref(M * N, 0.0);
    for (int r = 0; r < M; r++)
        for (int n = 0; n < N; n++) {
            double acc = 0.0;
            for (int k = 0; k < K; k++) {
                double a = get_real(&in_b[((size_t)r * K + k) * dtsize(c.dt_in)], c.dt_in);
                size_t idx = c.tw ? ((size_t)n * K + k) : ((size_t)k * N + n);
                double b = get_real(&w_b[idx * dtsize(c.dt_w)], c.dt_w);
                acc += a * b;
            }
            if (c.use_epl && c.ewop != 0) {
                double e = get_real(&ew_b[((size_t)r * N + n) * dtsize(c.dt_ew)], c.dt_ew);
                if (c.ewop == 5) acc = acc + e;
                else if (c.ewop == 6) acc = acc - e;
                else if (c.ewop == 2) acc = acc * e;
                else if (c.ewop == 3) acc = std::min(acc, e);
                else if (c.ewop == 4) acc = std::max(acc, e);
            }
            // The epilogue rounds+clamps to int8/uint8 for integer output tensors
            // (verified bit-exact for RNE+tie+saturation by the rne mode).
            if (is_int_dt(c.dt_out)) {
                double rr = std::rint(acc);
                if (c.dt_out == DT_UINT8) {
                    if (rr > 255.0) rr = 255.0;
                    if (rr < 0.0) rr = 0.0;
                } else {
                    if (rr > 127.0) rr = 127.0;
                    if (rr < -128.0) rr = -128.0;
                }
                acc = rr;
            }
            ref[r * N + n] = acc;
        }

    // ---- device setup ----
    void *sub = new_sub(label);
    if (!sub) return -1;
    buf_t bi{}, bw{}, bo{}, be{};
    int rc = -1, inst_rc = -999, launch_rc = -999, sync_rc = -999;
    double t0 = 0.0;
    void *id = mkdesc(in_dims, 4, LAYOUT_NHWC, c.dt_in, "mm_in");
    void *wd = mkdesc(w_dims, 4, LAYOUT_NHWC, c.dt_w, "mm_w");
    void *od = mkdesc(out_dims, 4, LAYOUT_NHWC, c.dt_out, "mm_out");
    void *ed = nullptr;
    if (c.use_ew || c.use_epl) ed = mkdesc(ew_dims, 4, LAYOUT_NHWC, c.dt_ew, "mm_ew");
    void *epl = nullptr;
    if (c.use_epl) {
        rc = A->create_epl_desc(&epl);
        printf("  create_epl_desc rc=%d epl=%p\n", rc, epl);
        if (rc == 0 && epl) {
            // ep, xScaleMode, xBiasMode, act1Op, ewOp, ewScaleMode, ewBiasMode, actScaleMode, act2Op, cScaleMode, cBiasMode
            rc = A->set_epl_desc(epl, 0, 0, 0, c.ewop, 0, 0, 0, 0, 0, 0);
            printf("  set_epl_desc(ewOp=%d) rc=%d\n", c.ewop, rc);
        }
    }
    if (!id || !wd || !od || ((c.use_ew || c.use_epl) && !ed)) {
        printf("  desc setup failed\n");
        goto cleanup_desc;
    }

    if (buf_alloc(g_dev, &bi, in_sz, "mm_in") != 0) goto cleanup_buf;
    if (buf_alloc(g_dev, &bw, w_sz, "mm_w") != 0) goto cleanup_buf;
    if (buf_alloc(g_dev, &bo, out_sz, "mm_out") != 0) goto cleanup_buf;
    if ((c.use_ew || c.use_epl) && buf_alloc(g_dev, &be, ew_sz, "mm_ew") != 0) goto cleanup_buf;
    buf_write(bi, in_b.data(), in_b.size());
    buf_write(bw, w_b.data(), w_b.size());
    if (c.use_ew || c.use_epl) buf_write(be, ew_b.data(), ew_b.size());
    if (c.prefill_out) buf_fill(bo, 0xCD);

    if (env_int("MM_VERBOSE", 1)) {
        printf("  ma in=0x%llx w=0x%llx out=0x%llx ew=0x%llx bytes(in=%zu w=%zu out=%zu ew=%zu)\n",
               (unsigned long long)bi.va, (unsigned long long)bw.va, (unsigned long long)bo.va,
               (unsigned long long)be.va, in_sz, w_sz, out_sz, ew_sz);
    }

    t0 = now_ms();
    rc = A->mm_create(g_xh, sub, id, (const void *)bi.va, wd, (const void *)bw.va,
                          (c.use_ew || c.use_epl) ? ed : nullptr,
                          (c.use_ew || c.use_epl) ? (const void *)be.va : nullptr,
                          nullptr, nullptr, od, (void *)bo.va, epl, c.tw != 0, (uint32_t)c.flag);
    printf("  xnnlMatmulCreateGraph -> rc=%d (%.3f ms)\n", rc, now_ms() - t0);
    if (rc == 0) {
        midaSubgraphExecParams ep;
        memset(&ep, 0, sizeof ep);
        ep.l2bSize = (uint32_t)env_int("MM_L2B", 0);
        ep.vaSize = (uint32_t)env_int("MM_VA", 0);
        void *exec = nullptr;
        inst_rc = A->sub_instantiate(&exec, sub, &ep);
        printf("  midaSubgraphInstantiate -> rc=%d exec=%p\n", inst_rc, exec);
        if (inst_rc == 0 && exec) {
            midaLaunchConfig lc;
            memset(&lc, 0, sizeof lc);
            lc.cu_num = (uint32_t)env_int("MM_CU", 1);
            lc.performance_level = (uint32_t)env_int("MM_PERF", 0);
            lc.ddr_ratio = 1.0f;
            lc.fw_timeout = (uint32_t)env_int("MM_FW_TIMEOUT", 10000);
            lc.name = "mmprobe";
            double t1 = now_ms();
            launch_rc = A->stream_launch(exec, &lc, g_stream);
            printf("  midaStreamLaunchSubgraphAsync -> rc=%d (%.3f ms)\n", launch_rc, now_ms() - t1);
            if (launch_rc == 0) {
                double t2 = now_ms();
                sync_rc = A->stream_sync(g_stream);
                printf("  midaStreamSynchronize -> rc=%d (%.3f ms)\n", sync_rc, now_ms() - t2);
            }
            A->sub_exec_destroy(exec);
        }
    }
    if (sync_rc == 0) {
        buf_read(bo, out_b.data(), out_sz);
        // stats
        size_t n_ok = 0, n_bad = 0, n_zero = 0;
        double max_abs = 0.0, max_rel = 0.0, sum_ref = 0.0, sum_out = 0.0;
        double first_bad_exp = 0, first_bad_got = 0;
        size_t first_bad_idx = (size_t)-1;
        for (int r = 0; r < M; r++)
            for (int n = 0; n < N; n++) {
                size_t i = (size_t)r * N + n;
                double got = get_real(&out_b[i * dtsize(c.dt_out)], c.dt_out);
                double exp = ref[i];
                double d = std::fabs(got - exp);
                sum_ref += exp; sum_out += got;
                if (d > max_abs) max_abs = d;
                if (std::fabs(exp) > 1e-6 && d / std::fabs(exp) > max_rel) max_rel = d / std::fabs(exp);
                bool ok = d <= (is_int_dt(c.dt_out) ? 0.01 : (1e-2 + 1e-2 * std::fabs(exp)));
                if (ok) n_ok++; else { n_bad++; if (first_bad_idx == (size_t)-1) { first_bad_idx = i; first_bad_exp = exp; first_bad_got = got; } }
                if (got == 0.0) n_zero++;
            }
        printf("  RESULT match=%zu/%d mismatch=%zu zeros=%zu max_abs_err=%.6g max_rel_err=%.6g\n",
               n_ok, M * N, n_bad, n_zero, max_abs, max_rel);
        if (c.rne_mode) {
            size_t rne_ok = 0, floor_ok = 0, away_ok = 0, trunc_ok = 0, sat_lo = 0, sat_hi = 0;
            for (int r = 0; r < M; r++)
                for (int n = 0; n < N; n++) {
                    double a = get_real(&in_b[((size_t)r * K + r) * dtsize(c.dt_in)], c.dt_in);
                    double e = get_real(&ew_b[((size_t)r * N + n) * dtsize(c.dt_ew)], c.dt_ew);
                    double s = a + e;
                    double got = get_real(&out_b[(size_t)(r * N + n) * dtsize(c.dt_out)], c.dt_out);
                    auto cl = [](double x) { return x > 127 ? 127.0 : (x < -128 ? -128.0 : x); };
                    if (got == cl(std::rint(s))) rne_ok++;
                    if (got == cl(std::floor(s))) floor_ok++;
                    if (got == cl(std::trunc(s))) trunc_ok++;
                    if (got == cl((s >= 0) ? std::floor(s + 0.5) : std::ceil(s - 0.5))) away_ok++;
                    if (s > 127 && got == 127) sat_hi++;
                    if (s < -128 && got == -128) sat_lo++;
                }
            printf("  RNE-STATS total=%d rne=%zu floor=%zu trunc=%zu half_away=%zu sat_hi_hits=%zu sat_lo_hits=%zu\n",
                   M * N, rne_ok, floor_ok, trunc_ok, away_ok, sat_hi, sat_lo);
        }
        printf("  sums: ref=%.6g out=%.6g   (out==unchanged? uninit-buffer check)\n", sum_ref, sum_out);
        if (first_bad_idx != (size_t)-1)
            printf("  first mismatch at %zu (r=%zu c=%zu): expected=%.6g got=%.6g\n",
                   first_bad_idx, first_bad_idx / N, first_bad_idx % N, first_bad_exp, first_bad_got);
        printf("  first 8 (row0): ");
        for (int n = 0; n < 8 && n < N; n++)
            printf("[exp %.4g got %.4g] ", ref[n], get_real(&out_b[(size_t)n * dtsize(c.dt_out)], c.dt_out));
        printf("\n  raw out[0..3]: ");
        for (int i = 0; i < 4; i++)
            printf("0x%x ", (unsigned)(out_b[i * dtsize(c.dt_out)] | (dtsize(c.dt_out) > 1 ? out_b[i * dtsize(c.dt_out) + 1] << 8 : 0)));
        printf("\n");
        // verify weights/input unchanged on device
        std::vector<uint8_t> wb2(w_sz), ib2(in_sz);
        buf_read(bw, wb2.data(), w_sz);
        buf_read(bi, ib2.data(), in_sz);
        size_t wchg = 0, ichg = 0;
        for (size_t i = 0; i < w_sz; i++) if (wb2[i] != w_b[i]) wchg++;
        for (size_t i = 0; i < in_sz; i++) if (ib2[i] != in_b[i]) ichg++;
        printf("  device buffers changed after run: weights=%zu/%zu input=%zu/%zu\n", wchg, w_sz, ichg, in_sz);
    }

cleanup_buf:
    buf_free(bi); buf_free(bw); buf_free(bo); buf_free(be);
cleanup_desc:
    if (epl && A->destroy_epl_desc) A->destroy_epl_desc(epl);
    if (id) A->destroy_desc(id);
    if (wd) A->destroy_desc(wd);
    if (od) A->destroy_desc(od);
    if (ed) A->destroy_desc(ed);
    A->sub_destroy(sub);
    return (sync_rc == 0 || rc != 0) ? 0 : -1;
}

int main(int argc, char **argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    setvbuf(stderr, nullptr, _IONBF, 0);
    const char *mode = argc > 1 ? argv[1] : "basic";
    printf("xnnl_matmul_probe mode=%s t0=%.1fms\n", mode, now_ms());
    load_libs();
    midaDeviceConfig dcfg;
    memset(&dcfg, 0, sizeof dcfg);
    int rc = A->device_get(&g_dev, 0, &dcfg);
    printf("midaDeviceGet -> %d dev=%p\n", rc, g_dev);
    if (rc || !g_dev) return 3;
    rc = A->xcreate(&g_xh, g_dev);
    printf("xnnlCreate -> %d handle=%p\n", rc, g_xh);
    if (rc || !g_xh) return 3;
    midaStreamConfig scfg;
    memset(&scfg, 0, sizeof scfg);
    scfg.type = 1;
    rc = A->stream_create(&g_stream, g_dev, &scfg);
    printf("midaStreamCreate -> %d stream=%p\n", rc, g_stream);
    if (rc || !g_stream) return 3;

    cfg_t c;
    if (!strcmp(mode, "add")) {
        // identity weight + residual ewData ADD: out = in + ew (requires K==N)
        c.use_epl = 1; c.use_ew = 1; c.ewop = 5; c.w_fill = 1;
    } else if (!strcmp(mode, "add_tw")) {
        c.use_epl = 1; c.use_ew = 1; c.ewop = 5; c.w_fill = 1; c.tw = 1;
    } else if (!strcmp(mode, "sub")) {
        c.use_epl = 1; c.use_ew = 1; c.ewop = 6; c.w_fill = 1;
    } else if (!strcmp(mode, "add_i8")) {
        c.use_epl = 1; c.use_ew = 1; c.ewop = 5; c.w_fill = 1;
        c.dt_in = DT_INT8; c.dt_w = DT_INT8; c.dt_out = DT_INT8; c.dt_ew = DT_INT8;
        c.M = 64; c.K = 64; c.N = 64;
    } else if (!strcmp(mode, "add_tw_out")) {
        // out stored as [1,1,N,M]? not allowed by ParamCheck; placeholder
    } else if (!strcmp(mode, "tw")) {
        c.tw = 1;
    } else if (!strcmp(mode, "rne")) {
        c.use_epl = 1; c.use_ew = 1; c.ewop = 5; c.w_fill = 1; c.rne_mode = 1;
        c.dt_in = DT_INT8; c.dt_w = DT_INT8; c.dt_out = DT_INT8; c.dt_ew = DT_HALF;
        c.M = 64; c.K = 64; c.N = 64;
    }
    read_cfg(c);
    int r = run_case(mode, c);
    printf("xnnl_matmul_probe: done rc=%d t=%.1fms\n", r, now_ms());
    return 0;
}
