// xnnl_ops_probe2.cpp - O3 NPU (bellv100) real-device probe for xnnl graph ops:
// Activation / Quantize / Transpose / Concat / Pad.
//
// Build (NDK r27c):
//   tools/android-ndk-r27c/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android35-clang++ \
//     -std=c++17 -O2 -fPIE -pie -Wl,--dynamic-linker=/system/bin/linker64 \
//     -Wl,--allow-shlib-undefined -Wl,-rpath,/vendor/lib64:/system/lib64 -ldl \
//     tools/npu/src/xnnl_ops_probe2.cpp -o tools/npu/out/xnnl_ops_probe2
// Run (on tablet):
//   LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu/lib:/vendor/lib64:/system/lib64 \
//     timeout 30 /data/local/tmp/fsr4_npu/ops2/xnnl_ops_probe2 [act|quant|transpose|concat|pad|all]
//
// Discovered signatures (libxnnl.so disassembly, see notes/xnnl-ops-probe2.md):
//   int xnnlActivationCreateGraph(handle, sub, int l2bMaxSize, outDesc, outPtr,
//                                 inDesc, inPtr, int unaryType, int lastFlag);
//   int xnnlQuantizeCreateGraph(handle, sub, int axis, int groupSize, int w4,
//                               inDesc, inPtr, scaleDesc, scalePtr, zpDesc, zpPtr,
//                               outDesc, outPtr);
//   int xnnlTransposeCreateGraph(handle, sub, int w2, inDesc, inPtr,
//                                outDesc, outPtr, const int* perm /*null=reverse*/);
//   int xnnlConcatCreateGraph(handle, sub, int axis, outDesc, outPtr,
//                             void** inDescs, void** inPtrs, int n, int arg8);
//   int xnnlPadCreateGraph(handle, sub, padDesc, inDesc, inPtr, outDesc, outPtr);
//   int xnnlSetPadDescriptor(padDesc, int* pads, int nPads, int* axes, int nAxes,
//                            void* constValPtr, int useConst /*w6*/, int mode /*w7, must=3*/);

#include <dlfcn.h>
#include <sys/wait.h>
#include <signal.h>
#include <ucontext.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <functional>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// mirrored structs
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
    // libxnumd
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

    // libxnnl common
    int (*xcreate)(void **, void *);
    int (*create_desc)(void **);
    int (*destroy_desc)(void *);
    int (*set_desc)(void *, const int *, unsigned, int, int, int, std::string);
    int (*set_quant)(void *, bool, bool, const void *, const void *, int, int);

    int (*activation)(void *, void *, int, void *, void *, void *, void *, int, int);
    int (*quantize)(void *, void *, int, int, int, void *, void *, void *, void *, void *,
                    void *, void *, void *);
    int (*transpose)(void *, void *, int, void *, void *, void *, void *, const int *);
    int (*concat)(void *, void *, int, void *, void *, void **, void **, int, int);
    int (*pad_create)(void *, void *, void *, void *, void *, void *, void *);
    int (*create_pad_desc)(void **);
    int (*set_pad_desc)(void *, const int64_t *, int, const int64_t *, int, const void *, int, int);
    int (*destroy_pad_desc)(void *);
    int (*gather)(void *, void *, int, void *, void *, void *, void *, void *, void *);
    int (*scatternd)(void *, void *, void *, void *, void *, void *, void *, void *,
                     void *, void *, int);
    int (*swizzle)(void *, void *, void *, void *, void *, void *, void *, void *);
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
    need(h2, A->set_quant, "xnnlSetTensorDescriptorQuantParam");
    need(h2, A->activation, "xnnlActivationCreateGraph");
    need(h2, A->quantize, "xnnlQuantizeCreateGraph");
    need(h2, A->transpose, "xnnlTransposeCreateGraph");
    need(h2, A->concat, "xnnlConcatCreateGraph");
    need(h2, A->pad_create, "xnnlPadCreateGraph");
    need(h2, A->create_pad_desc, "xnnlCreatePadDescriptor");
    need(h2, A->set_pad_desc, "xnnlSetPadDescriptor");
    A->destroy_pad_desc = reinterpret_cast<int (*)(void *)>(dlsym(h2, "xnnlDestroyPadDescriptor"));
    need(h2, A->gather, "xnnlGatherCreateGraph");
    need(h2, A->scatternd, "xnnlScatterNdCreateGraph");
    need(h2, A->swizzle, "xnnlSwizzleToLinearCreateGraph");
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
    memcpy(b.cpu, data, n);
    if (A->mem_cache_end) A->mem_cache_end(b.mem);
}

static void buf_zero(buf_t &b, uint8_t fill) {
    if (A->mem_cache_start) A->mem_cache_start(b.mem);
    memset(b.cpu, fill, (size_t)b.bytes);
    if (A->mem_cache_end) A->mem_cache_end(b.mem);
}

static void buf_read(buf_t &b, void *out, size_t n) {
    if (A->mem_cache_start) A->mem_cache_start(b.mem);
    memcpy(out, b.cpu, n);
    if (A->mem_cache_end) A->mem_cache_end(b.mem);
}

static int run_sub(void *sub, const char *label) {
    midaSubgraphExecParams ep;
    memset(&ep, 0, sizeof ep);
    void *exec = nullptr;
    int rc = A->sub_instantiate(&exec, sub, &ep);
    if (rc != 0 || !exec) {
        printf("[%s] instantiate -> rc=%d\n", label, rc);
        return rc ? rc : -1;
    }
    midaLaunchConfig lc;
    memset(&lc, 0, sizeof lc);
    lc.cu_num = 1;
    lc.performance_level = 0;
    lc.ddr_ratio = 1.0f;
    lc.fw_timeout = 10000;
    lc.name = "ops2";
    double t1 = now_ms();
    rc = A->stream_launch(exec, &lc, g_stream);
    if (env_int("PROBE_DBG", 0)) printf("  [%s] instantiate+launch %.3f ms rc=%d\n", label, now_ms() - t1, rc);
    if (rc != 0) {
        printf("[%s] launch -> rc=%d\n", label, rc);
        A->sub_exec_destroy(exec);
        return rc;
    }
    rc = A->stream_sync(g_stream);
    if (rc != 0) printf("[%s] stream_sync -> rc=%d\n", label, rc);
    A->sub_exec_destroy(exec);
    return rc;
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

static void *mkdesc(const int *dims, int rank, int layout, int dtype, const char *name,
                    bool quiet = false) {
    void *d = nullptr;
    int rc = A->create_desc(&d);
    if (rc != 0 || !d) {
        if (!quiet) printf("  create_desc(%s) -> %d\n", name, rc);
        return nullptr;
    }
    rc = A->set_desc(d, dims, (unsigned)rank, layout, dtype, MEM_DDR, std::string(name));
    if (rc != 0 && !quiet) printf("  set_desc(%s) -> %d\n", name, rc);
    return d;
}

static size_t dtsize(int dt) {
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

static std::vector<uint8_t> enc_dt(int dt, double v) {
    std::vector<uint8_t> b;
    if (dt == DT_FLOAT) {
        float f = (float)v;
        uint8_t t[4];
        memcpy(t, &f, 4);
        b.assign(t, t + 4);
    } else if (dt == DT_HALF) {
        uint16_t h = f2h((float)v);
        uint8_t t[2];
        memcpy(t, &h, 2);
        b.assign(t, t + 2);
    } else if (dt == DT_INT8) {
        b.push_back((uint8_t)(int8_t)(int)v);
    } else if (dt == DT_UINT8) {
        b.push_back((uint8_t)(unsigned)v);
    } else if (dt == DT_INT16) {
        int16_t x = (int16_t)(int)v;
        uint8_t t[2];
        memcpy(t, &x, 2);
        b.assign(t, t + 2);
    } else if (dt == DT_UINT16) {
        uint16_t x = (uint16_t)(unsigned)v;
        uint8_t t[2];
        memcpy(t, &x, 2);
        b.assign(t, t + 2);
    } else {
        b.push_back((uint8_t)(int)v);
    }
    return b;
}

static double round_dt(int dt, double v) {
    if (dt == DT_FLOAT) return (double)(float)v;
    if (dt == DT_HALF) return (double)h2f(f2h((float)v));
    return v;
}

// ===========================================================================
// ACTIVATION
// ===========================================================================
struct act_res {
    int rc = -999, lr = -999;
    std::vector<uint8_t> out;
};

static act_res act_call(const char *label, int in_dt, int in_rank, const int *in_dims,
                        int out_dt, int out_rank, const int *out_dims, int unary, int last,
                        int l2b, const std::vector<uint8_t> &in_bytes, size_t out_alloc,
                        bool with_quant = false) {
    act_res r;
    void *sub = new_sub(label);
    if (!sub) return r;
    void *id = mkdesc(in_dims, in_rank, LAYOUT_NHWC, in_dt, "act_in");
    void *od = mkdesc(out_dims, out_rank, LAYOUT_NHWC, out_dt, "act_out");
    if (!id || !od) {
        A->sub_destroy(sub);
        if (id) A->destroy_desc(id);
        if (od) A->destroy_desc(od);
        return r;
    }
    if (with_quant) {
        static float sc = 1.0f, zp = 0.0f;
        int q1 = A->set_quant(id, false, false, &sc, nullptr, DT_FLOAT, DT_FLOAT);
        int q2 = A->set_quant(od, false, false, &sc, nullptr, DT_FLOAT, DT_FLOAT);
        printf("  [%s] set_quant(in=%d,out=%d)\n", label, q1, q2);
    }
    buf_t bi, bo;
    if (buf_alloc(g_dev, &bi, in_bytes.size(), "act_in") != 0) return r;
    if (buf_alloc(g_dev, &bo, out_alloc, "act_out") != 0) return r;
    buf_zero(bo, 0xCD);
    buf_write(bi, in_bytes.data(), in_bytes.size());
    if (env_int("PROBE_DBG", 0))
        printf("  [%s] va in=0x%llx out=0x%llx out_bytes=%zu l2b=0x%x\n", label,
               (unsigned long long)bi.va, (unsigned long long)bo.va, out_alloc, (unsigned)l2b);
    double t0 = now_ms();
    if (!getenv("PROBE_ACT_OUTFIRST"))
        r.rc = A->activation(g_xh, sub, l2b, id, (void *)bi.va, od, (void *)bo.va, unary, last);
    else
        r.rc = A->activation(g_xh, sub, l2b, od, (void *)bo.va, id, (void *)bi.va, unary, last);
    printf("[%s] activation(unary=%d,last=%d,dt=%d->%d,rank=%d,order=%s) rc=%d (%.3f ms)\n", label, unary, last,
           in_dt, out_dt, in_rank, getenv("PROBE_ACT_OUTFIRST") ? "out-first" : "in-first", r.rc, now_ms() - t0);
    if (r.rc == 0) {
        r.lr = run_sub(sub, label);
        if (r.lr == 0) {
            r.out.resize(out_alloc);
            buf_read(bo, r.out.data(), out_alloc);
            if (env_int("PROBE_DBG", 0) >= 2) {
                std::vector<uint8_t> iback(in_bytes.size());
                buf_read(bi, iback.data(), in_bytes.size());
                size_t chg_in = 0, chg_out = 0;
                for (size_t k = 0; k < in_bytes.size(); k++) if (iback[k] != in_bytes[k]) chg_in++;
                for (size_t k = 0; k < out_alloc; k++) if (r.out[k] != 0xCD) chg_out++;
                printf("  [dbg] changed bytes: in=%zu/%zu out=%zu/%zu\n", chg_in, in_bytes.size(), chg_out, out_alloc);
            }
        }
    }
    A->sub_destroy(sub);
    A->destroy_desc(id);
    A->destroy_desc(od);
    buf_free(bi);
    buf_free(bo);
    return r;
}

static void test_actscan() {
    printf("\n===== ACT SCAN =====\n");
    struct shape { int r, d[4]; } sh[] = {
        {1, {8}}, {2, {2, 8}}, {3, {1, 2, 8}}, {4, {1, 1, 1, 4}}, {4, {1, 1, 1, 8}},
        {4, {1, 1, 1, 16}}, {4, {1, 1, 1, 32}}, {4, {1, 1, 1, 64}}, {4, {1, 1, 1, 128}},
        {4, {1, 1, 1, 256}}, {4, {1, 1, 1, 512}}, {4, {1, 2, 2, 16}}, {4, {1, 4, 4, 16}},
        {4, {1, 3, 5, 7}}, {4, {1, 8, 8, 8}}, {4, {1, 16, 16, 16}}, {4, {1, 64, 40, 16}},
        {4, {1, 1, 1, 1024}}, {4, {1, 1, 1, 4096}}, {4, {1, 1, 1, 4100}},
    };
    for (int dt : {DT_HALF, DT_FLOAT}) {
        for (auto &s : sh) {
            size_t n = 1;
            for (int i = 0; i < s.r; i++) n *= (size_t)s.d[i];
            std::vector<uint8_t> ib(n * dtsize(dt));
            for (size_t i = 0; i < n; i++) {
                uint8_t *p = &ib[i * dtsize(dt)];
                if (dt == DT_HALF) { uint16_t h = f2h((float)((int)(i % 11) - 3) * 0.5f); memcpy(p, &h, 2); }
                else { float f = (float)((int)(i % 11) - 3) * 0.5f; memcpy(p, &f, 4); }
            }
            char lab[80];
            snprintf(lab, sizeof lab, "scan_%s_r%d_%d_%d_%d_%d", dt == DT_HALF ? "f16" : "f32", s.r,
                     s.d[0], s.d[1], s.d[2], s.d[3]);
            act_res r = act_call(lab, dt, s.r, s.d, dt, s.r, s.d, 4, 0, 0x100000, ib, n * dtsize(dt) + 128);
            if (r.lr == 0) {
                size_t chg = 0;
                for (size_t k = 0; k < n * dtsize(dt); k++) if (r.out[k] != 0xCD) chg++;
                printf("  -> %s changed=%zu/%zu", lab, chg, n * dtsize(dt));
                for (int i = 0; i < 4 && i * dtsize(dt) < n * dtsize(dt); i++) {
                    uint32_t v = 0;
                    memcpy(&v, &r.out[i * dtsize(dt)], dtsize(dt));
                    printf(" o%d=0x%x", i, v);
                }
                printf("\n");
            }
        }
    }
}

static void test_act() {
    printf("\n===== ACTIVATION =====\n");
    const int N = 512;
    int d[4] = {1, 1, 1, N};

    // ---- A1: half -> half ReLU (unary=4), last=0 and last=1 ----
    std::vector<uint16_t> hin(N);
    for (int i = 0; i < N; i++) {
        float v = (i - 160) * 0.5f;
        if (i == 0) v = -0.0f;
        if (i == 1) v = 0.0f;
        if (i == 2) v = h2f(0x0001);   // min subnormal
        if (i == 3) v = h2f(0x8001);   // -min subnormal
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
    act_res hr[2];
    for (int last = 0; last < 2; last++) {
        char lab[64];
        snprintf(lab, sizeof lab, "A1_half_relu_last%d", last);
        hr[last] = act_call(lab, DT_HALF, 4, d, DT_HALF, 4, d, 4, last, 0x100000, hb, N * 2 + 128);
        if (hr[last].lr == 0) {
            int match = 0, negzero = 0;
            for (int i = 0; i < N; i++) {
                uint16_t got;
                memcpy(&got, &hr[last].out[i * 2], 2);
                uint16_t exp = (hin[i] & 0x8000) ? 0x0000 : hin[i];
                if (got == exp) match++;
                if (got == 0x8000) negzero++;
                if (i < 10 && got != exp)
                    printf("   A1 mismatch i=%d in=0x%04x exp=0x%04x got=0x%04x\n", i, hin[i],
                           exp, got);
            }
            uint16_t got0;
            memcpy(&got0, &hr[last].out[0], 2);
            printf("[A1_half_relu_last%d] match=%d/%d (expect max(x,+0)), in[0]=-0.0 out=0x%04x, negzero_out=%d, tail_canary_ok=%d\n",
                   last, match, N, got0, negzero, hr[last].out[N * 2] == 0xCD);
        }
    }
    if (hr[0].lr == 0 && hr[1].lr == 0)
        printf("[A1] last0 vs last1 bitwise equal: %d\n",
               memcmp(hr[0].out.data(), hr[1].out.data(), N * 2) == 0);

    // ---- A2: float -> float ReLU ----
    std::vector<float> fin(N);
    for (int i = 0; i < N; i++) {
        float v = (i - 160) * 0.5f;
        if (i == 0) v = -0.0f;
        if (i == 1) v = 0.0f;
        if (i == 2) v = -1e-40f;
        if (i == 3) v = 1e-40f;
        if (i == 4) v = -3.4e38f;
        if (i == 5) v = 3.4e38f;
        fin[i] = v;
    }
    std::vector<uint8_t> fb(N * 4);
    memcpy(fb.data(), fin.data(), N * 4);
    for (int last = 0; last < 2; last++) {
        char lab[64];
        snprintf(lab, sizeof lab, "A2_float_relu_last%d", last);
        act_res r = act_call(lab, DT_FLOAT, 4, d, DT_FLOAT, 4, d, 4, last, 0x100000, fb, N * 4 + 128);
        if (r.lr == 0) {
            int match = 0;
            for (int i = 0; i < N; i++) {
                float got;
                memcpy(&got, &r.out[i * 4], 4);
                uint32_t gb, ib, eb;
                memcpy(&gb, &got, 4);
                memcpy(&ib, &fin[i], 4);
                float expf = (fin[i] < 0.0f || (fin[i] == 0.0f && std::signbit(fin[i]))) ? 0.0f : fin[i];
                memcpy(&eb, &expf, 4);
                if (gb == eb) match++;
                if (i < 10 && gb != eb)
                    printf("   A2 mismatch i=%d in=0x%08x exp=0x%08x got=0x%08x\n", i, ib, eb, gb);
            }
            printf("[A2_float_relu_last%d] match=%d/%d\n", last, match, N);
        }
    }

    // ---- A3: half NEG (unary=15) and ABS (unary=9) ----
    {
        act_res r = act_call("A3_half_neg", DT_HALF, 4, d, DT_HALF, 4, d, 15, 0, 0x100000, hb, N * 2 + 128);
        if (r.lr == 0) {
            int match = 0;
            for (int i = 0; i < N; i++) {
                uint16_t got;
                memcpy(&got, &r.out[i * 2], 2);
                uint16_t exp = hin[i] ^ 0x8000;
                if (got == exp) match++;
                if (i < 6 && got != exp) printf("   A3 mismatch i=%d in=0x%04x exp=0x%04x got=0x%04x\n", i, hin[i], exp, got);
            }
            printf("[A3_half_neg(unary=15)] match=%d/%d (exp bits^0x8000)\n", match, N);
        }
    }
    {
        act_res r = act_call("A3_half_abs", DT_HALF, 4, d, DT_HALF, 4, d, 9, 0, 0x100000, hb, N * 2 + 128);
        if (r.lr == 0) {
            int match = 0;
            for (int i = 0; i < N; i++) {
                uint16_t got;
                memcpy(&got, &r.out[i * 2], 2);
                uint16_t exp = hin[i] & 0x7fff;
                if (got == exp) match++;
                if (i < 6 && got != exp) printf("   A3 abs mismatch i=%d in=0x%04x exp=0x%04x got=0x%04x\n", i, hin[i], exp, got);
            }
            printf("[A3_half_abs(unary=9)] match=%d/%d (exp bits&0x7fff)\n", match, N);
        }
    }

    // ---- A4: double NEG chain in one subgraph (copy primitive) ----
    {
        int dc[4] = {1, 1, 1, 64};
        std::vector<uint8_t> cb(64 * 2);
        for (int i = 0; i < 64; i++) {
            uint16_t h = f2h((float)(i - 32) * 0.25f + 0.125f);
            memcpy(&cb[i * 2], &h, 2);
        }
        void *sub = new_sub("A4_neg2");
        void *id = mkdesc(dc, 4, LAYOUT_NHWC, DT_HALF, "n2_in");
        void *od = mkdesc(dc, 4, LAYOUT_NHWC, DT_HALF, "n2_out");
        buf_t bi, bt, bo;
        buf_alloc(g_dev, &bi, 128, "n2_in");
        buf_alloc(g_dev, &bt, 128, "n2_tmp");
        buf_alloc(g_dev, &bo, 128, "n2_out");
        buf_zero(bo, 0xCD);
        buf_write(bi, cb.data(), 128);
        int r0 = A->activation(g_xh, sub, 0x100000, id, (void *)bi.va, od, (void *)bt.va, 15, 0);
        int r1 = A->activation(g_xh, sub, 0x100000, id, (void *)bt.va, od, (void *)bo.va, 15, 0);
        int lr = -1;
        std::vector<uint8_t> ob(128);
        if (r0 == 0 && r1 == 0) {
            lr = run_sub(sub, "A4_neg2");
            if (lr == 0) buf_read(bo, ob.data(), 128);
        }
        printf("[A4_half_neg2_chain] rc0=%d rc1=%d lr=%d bits_equal_to_input=%d\n", r0, r1, lr,
               lr == 0 ? memcmp(cb.data(), ob.data(), 128) == 0 : -1);
        A->sub_destroy(sub);
        A->destroy_desc(id);
        A->destroy_desc(od);
        buf_free(bi);
        buf_free(bt);
        buf_free(bo);
    }

    // ---- A5: int8 -> int8 RELU ----
    {
        int d8[4] = {1, 1, 1, 256};
        std::vector<uint8_t> i8(256);
        for (int i = 0; i < 256; i++) i8[i] = (uint8_t)(int8_t)(i - 128);
        act_res r = act_call("A5_int8_relu_noquant", DT_INT8, 4, d8, DT_INT8, 4, d8, 4, 0,
                             0x100000, i8, 256 + 128);
        act_res rq = act_call("A5_int8_relu_quant", DT_INT8, 4, d8, DT_INT8, 4, d8, 4, 0,
                              0x100000, i8, 256 + 128, true);
        printf("[A5] summary: noquant rc=%d lr=%d ; quant rc=%d lr=%d\n", r.rc, r.lr, rq.rc, rq.lr);
        if (rq.lr == 0) {
            int match = 0;
            for (int i = 0; i < 256; i++) {
                int8_t got = (int8_t)rq.out[i];
                int8_t exp = (int8_t)i8[i] > 0 ? (int8_t)i8[i] : 0;
                if (got == exp) match++;
            }
            printf("[A5_int8_relu_quant] match=%d/256 (exp max(x,0) int8)\n", match);
        }
    }

    // ---- A6: dtype mismatch half->float, float->half ----
    {
        int d64[4] = {1, 1, 1, 64};
        std::vector<uint8_t> hb64(64 * 2), fb64(64 * 4);
        for (int i = 0; i < 64; i++) {
            uint16_t h = f2h((float)(i - 32) * 0.5f);
            memcpy(&hb64[i * 2], &h, 2);
            float f = (float)i * 0.5f;
            memcpy(&fb64[i * 4], &f, 4);
        }
        act_res r1 = act_call("A6_half_in_float_out", DT_HALF, 4, d64, DT_FLOAT, 4, d64, 4, 0,
                              0x100000, hb64, 64 * 4 + 128);
        if (r1.lr == 0) {
            printf("   A6 half->float first 8 outputs:");
            for (int i = 0; i < 8; i++) {
                float f;
                memcpy(&f, &r1.out[i * 4], 4);
                printf(" %.4f", f);
            }
            printf("\n");
            // compare against expected float(half) values
            int match = 0;
            for (int i = 0; i < 64; i++) {
                uint16_t h;
                memcpy(&h, &hb64[i * 2], 2);
                float exp = h2f(h);
                uint32_t a, b;
                memcpy(&a, &exp, 4);
                memcpy(&b, &r1.out[i * 4], 4);
                if (a == b) match++;
            }
            printf("[A6_half_in_float_out] match=%d/64 vs float(half) bits\n", match);
        }
        act_res r2 = act_call("A6_float_in_half_out", DT_FLOAT, 4, d64, DT_HALF, 4, d64, 4, 0,
                              0x100000, fb64, 64 * 2 + 128);
        if (r2.lr == 0) {
            int match = 0;
            for (int i = 0; i < 64; i++) {
                uint16_t got;
                memcpy(&got, &r2.out[i * 2], 2);
                uint16_t exp = f2h((float)i * 0.5f);
                if (got == exp) match++;
            }
            printf("[A6_float_in_half_out] match=%d/64 vs half(float) bits\n", match);
        }
    }

    // ---- A7: validation / errors ----
    {
        int d64[4] = {1, 1, 1, 64}, d32[4] = {1, 1, 1, 32};
        int d3[3] = {1, 2, 32}, d2[2] = {2, 32};
        std::vector<uint8_t> hb64(64 * 2);
        for (int i = 0; i < 64; i++) {
            uint16_t h = f2h((float)i);
            memcpy(&hb64[i * 2], &h, 2);
        }
        act_res a = act_call("A7_dim_mismatch", DT_HALF, 4, d64, DT_HALF, 4, d32, 4, 0, 0x100000, hb64, 64 * 2 + 128);
        act_res b = act_call("A7_rank_mismatch", DT_HALF, 3, d3, DT_HALF, 2, d2, 4, 0, 0x100000, hb64, 64 * 2 + 128);
        act_res c = act_call("A7_unary20", DT_HALF, 4, d64, DT_HALF, 4, d64, 20, 0, 0x100000, hb64, 64 * 2 + 128);
        act_res e = act_call("A7_unary_neg1", DT_HALF, 4, d64, DT_HALF, 4, d64, -1, 0, 0x100000, hb64, 64 * 2 + 128);
        // rank 3 valid
        act_res f = act_call("A7_rank3_valid", DT_HALF, 3, d3, DT_HALF, 3, d3, 4, 0, 0x100000, hb64, 64 * 2 + 128);
        if (f.lr == 0) {
            int match = 0;
            for (int i = 0; i < 64; i++) {
                uint16_t got, in;
                memcpy(&got, &f.out[i * 2], 2);
                memcpy(&in, &hb64[i * 2], 2);
                uint16_t exp = (in & 0x8000) ? 0 : in;
                if (got == exp) match++;
            }
            printf("[A7_rank3_valid] match=%d/64\n", match);
        }
        printf("[A7] summary: dim_mismatch rc=%d ; rank_mismatch rc=%d ; unary20 rc=%d ; unary-1 rc=%d\n",
               a.rc, b.rc, c.rc, e.rc);
    }
}

// ===========================================================================
// QUANTIZE
// ===========================================================================
static double g_rne(double x) {
    double t = trunc(x);
    double f = x - t;
    if (f > 0.5) return t + 1;
    if (f < -0.5) return t - 1;
    if (f == 0.5) return (fmod(t, 2.0) == 0.0) ? t : t + 1;
    if (f == -0.5) return (fmod(t, 2.0) == 0.0) ? t : t - 1;
    return t;
}
static double g_rha(double x) {
    double t = trunc(x), f = x - t;
    if (f >= 0.5) return t + 1;
    if (f <= -0.5) return t - 1;
    return t;
}

// reference variants (before clamp)
// d0 rha(f32(x/s))+zp  d1 rne(f32(x/s))+zp  d2 rha(x/s)+zp(double) d3 rha(f32(x*(1/s)))+zp
// d4 trunc(f32(x/s))+zp d5 floor(f32(x/s))+zp d6 rha(f32(x/s+zp)) d7 rne(f32(x*(1/s)))+zp
// d8 rha(x*s)+zp (old multiply)  d9 rha(f16(x/s))+zp
static double qv(int v, double x, double s, double zp) {
    float xf = (float)x, sf = (float)s;
    double d = x / s;
    double r = 0;
    switch (v) {
    case 0: r = g_rha((double)(xf / sf)) + zp; break;
    case 1: r = g_rne((double)(xf / sf)) + zp; break;
    case 2: r = g_rha(d) + zp; break;
    case 3: r = g_rha((double)(xf * (1.0f / sf))) + zp; break;
    case 4: r = trunc((double)(xf / sf)) + zp; break;
    case 5: r = floor((double)(xf / sf)) + zp; break;
    case 6: r = g_rha((double)(xf / sf + (float)zp)); break;
    case 7: r = g_rne((double)(xf * (1.0f / sf))) + zp; break;
    case 8: r = g_rha(x * s) + zp; break;
    case 9: { _Float16 h = (_Float16)(xf / sf); r = g_rha((double)(float)h) + zp; } break;
    default: r = 0;
    }
    return r;
}

static long long qread(const std::vector<uint8_t> &o, int dt, size_t i) {
    switch (dt) {
    case DT_INT8: return (int8_t)o[i];
    case DT_UINT8: return o[i];
    case DT_INT16: { int16_t v; memcpy(&v, &o[i * 2], 2); return v; }
    case DT_UINT16: { uint16_t v; memcpy(&v, &o[i * 2], 2); return v; }
    default: return 0;
    }
}

static double qclamp(double r, double lo, double hi) {
    if (r < lo) return lo;
    if (r > hi) return hi;
    return r;
}

struct qres {
    int rc = -1, lr = -1;
    std::vector<uint8_t> out;
};

static qres quant_call(const char *label, int in_dt, int in_rank, const int *in_dims,
                       int scale_dt, int scale_rank, const int *scale_dims, int zp_dt,
                       int out_dt, int axis, int group, int w4,
                       const std::vector<uint8_t> &in_bytes,
                       const std::vector<uint8_t> &scale_bytes,
                       const std::vector<uint8_t> &zp_bytes, size_t out_alloc,
                       int out_rank_override = 0, const int *out_dims_override = nullptr) {
    qres r;
    void *sub = new_sub(label);
    if (!sub) return r;
    void *id = mkdesc(in_dims, in_rank, LAYOUT_NHWC, in_dt, "q_in");
    void *sd = mkdesc(scale_dims, scale_rank, LAYOUT_NHWC, scale_dt, "q_scale");
    void *zd = mkdesc(scale_dims, scale_rank, LAYOUT_NHWC, zp_dt, "q_zp");
    void *od = mkdesc(out_dims_override ? out_dims_override : in_dims,
                      out_rank_override ? out_rank_override : in_rank, LAYOUT_NHWC, out_dt,
                      "q_out");
    if (!id || !sd || !zd || !od) {
        A->sub_destroy(sub);
        if (id) A->destroy_desc(id);
        if (sd) A->destroy_desc(sd);
        if (zd) A->destroy_desc(zd);
        if (od) A->destroy_desc(od);
        return r;
    }
    buf_t bi, bs, bz, bo;
    if (buf_alloc(g_dev, &bi, in_bytes.size(), "q_in") != 0 || 
        buf_alloc(g_dev, &bs, scale_bytes.size(), "q_scale") != 0 ||
        buf_alloc(g_dev, &bz, zp_bytes.size(), "q_zp") != 0 ||
        buf_alloc(g_dev, &bo, out_alloc, "q_out") != 0) {
        A->sub_destroy(sub);
        A->destroy_desc(id); A->destroy_desc(sd); A->destroy_desc(zd); A->destroy_desc(od);
        return r;
    }
    buf_zero(bo, 0xCD);
    buf_write(bi, in_bytes.data(), in_bytes.size());
    buf_write(bs, scale_bytes.data(), scale_bytes.size());
    buf_write(bz, zp_bytes.data(), zp_bytes.size());
    r.rc = A->quantize(g_xh, sub, axis, group, w4, id, (void *)bi.va, sd, (void *)bs.va, zd,
                       (void *)bz.va, od, (void *)bo.va);
    printf("[%s] quantize(axis=%d,group=%d,w4=%d,in=%d,scale=%d,zp=%d,out=%d,srank=%d) rc=%d\n",
           label, axis, group, w4, in_dt, scale_dt, zp_dt, out_dt, scale_rank, r.rc);
    if (r.rc == 0) {
        r.lr = run_sub(sub, label);
        if (r.lr == 0) {
            r.out.resize(out_alloc);
            buf_read(bo, r.out.data(), out_alloc);
        }
    }
    A->sub_destroy(sub);
    A->destroy_desc(id);
    A->destroy_desc(sd);
    A->destroy_desc(zd);
    A->destroy_desc(od);
    buf_free(bi);
    buf_free(bs);
    buf_free(bz);
    buf_free(bo);
    return r;
}

static const char *QV_NAMES =
    "d0=rha(f32(x/s))+zp d1=rne(f32(x/s))+zp d2=rha(x/s)+zp d3=rha(f32(x*(1/s)))+zp "
    "d4=trunc(f32(x/s))+zp d5=floor(f32(x/s))+zp d6=rha(f32(x/s+zp)) d7=rne(f32(x*(1/s)))+zp "
    "d8=rha(x*s)+zp(old) d9=rha(f16(x/s))+zp";

static void q_compare(const char *label, const qres &r, int out_dt,
                      const std::vector<double> &xs, const std::vector<double> &ss,
                      const std::vector<double> &zs, double lo, double hi) {
    size_t n = xs.size();
    if (r.lr != 0 || r.out.empty()) {
        printf("[%s] no output to compare (rc=%d lr=%d)\n", label, r.rc, r.lr);
        return;
    }
    long long cnt[10] = {0};
    int best = 0;
    for (int v = 0; v < 10; v++) {
        for (size_t i = 0; i < n; i++) {
            long long got = qread(r.out, out_dt, i);
            double ref = (double)qclamp(qv(v, xs[i], ss[i], zs[i]), lo, hi);
            if (got == (long long)llround(ref)) cnt[v]++;
        }
        if (cnt[v] > cnt[best]) best = v;
    }
    printf("[%s] match/%zu: ", label, n);
    for (int v = 0; v < 10; v++) printf("d%d=%lld ", v, cnt[v]);
    printf("\n    %s\n", QV_NAMES);
    if (cnt[best] != (long long)n) {
        int shown = 0;
        for (size_t i = 0; i < n && shown < 6; i++) {
            long long got = qread(r.out, out_dt, i);
            double ref = (double)qclamp(qv(best, xs[i], ss[i], zs[i]), lo, hi);
            if (got != (long long)llround(ref)) {
                printf("    MISMATCH(best=d%d) i=%zu x=%.9g s=%.9g zp=%.9g got=%lld ref=%lld\n",
                       best, i, xs[i], ss[i], zs[i], got, (long long)llround(ref));
                shown++;
            }
        }
    }
}

// per-tensor helper: scale/zp tensors of shape {1} (rank 1)
static qres qt(const char *label, int in_dt, int scale_dt, int out_dt, int zp_dt,
               const std::vector<double> &xvals, double s, double zp, int axis, int group,
               int w4, const int *in_dims, int in_rank, double lo, double hi,
               bool verbose = true) {
    std::vector<uint8_t> inb, sb, zb;
    std::vector<double> xs, ss(xvals.size(), round_dt(scale_dt, s)),
        zs(xvals.size(), zp);
    for (double v : xvals) {
        auto e = enc_dt(in_dt, v);
        inb.insert(inb.end(), e.begin(), e.end());
        xs.push_back(round_dt(in_dt, v));
    }
    sb = enc_dt(scale_dt, s);
    zb = enc_dt(zp_dt, zp);
    int sdims[1] = {1};
    size_t out_alloc = xvals.size() * dtsize(out_dt) + 128;
    qres r = quant_call(label, in_dt, in_rank, in_dims, scale_dt, 1, sdims, zp_dt, out_dt,
                        axis, group, w4, inb, sb, zb, out_alloc);
    if (verbose) q_compare(label, r, out_dt, xs, ss, zs, lo, hi);
    return r;
}

static std::vector<double> gen_ties(int n) {
    const double base[] = {0.0, -0.0, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5,
                           -0.5, -1.5, -2.5, -3.5, -4.5, -5.5, -6.5, -7.5,
                           0.25, 0.75, 1.25, -0.25, -0.75, 0.49999997,
                           127.0, 127.5, 128.0, -128.0, -128.5, 126.5, 64.5, 100.5,
                           -0.49999997, 0.49999994, 1.5000001, 2.4999998};
    std::vector<double> v;
    for (double d : base) v.push_back(d);
    int i = 0;
    while ((int)v.size() < n) {
        v.push_back(((i * 13) % 191 - 95) * 0.5 + 0.0001 * (i % 7));
        i++;
    }
    v.resize(n);
    return v;
}

static void segv_handler(int sig, siginfo_t *si, void *uctx) {
    ucontext_t *uc = (ucontext_t *)uctx;
    char buf[256];
    int n = snprintf(buf, sizeof buf, "\n[SIG %d] addr=%p pc=%p lr=%p sp=%p\n", sig, si->si_addr,
                     (void *)uc->uc_mcontext.pc, (void *)uc->uc_mcontext.regs[30],
                     (void *)uc->uc_mcontext.sp);
    if (n > 0) { ssize_t w = write(2, buf, n); (void)w; }
    Dl_info di;
    if (dladdr((void *)uc->uc_mcontext.pc, &di)) {
        n = snprintf(buf, sizeof buf, "[SIG] pc-sym=%s base=%p off=0x%llx\n",
                     di.dli_sname ? di.dli_sname : "?",
                     di.dli_fbase, (unsigned long long)((char *)uc->uc_mcontext.pc - (char *)di.dli_fbase));
        if (n > 0) { ssize_t w = write(2, buf, n); (void)w; }
    }
    _exit(128 + sig);
}
static void install_segv() {
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = segv_handler;
    sa.sa_flags = SA_SIGINFO;
    sigaction(SIGSEGV, &sa, nullptr);
    sigaction(SIGBUS, &sa, nullptr);
    sigaction(SIGABRT, &sa, nullptr);
}

static int isolated(const char *label, std::function<void()> fn) {
    if (getenv("PROBE_NOFORK")) { fn(); return 0; }
    printf("[isolated %s] fork...\n", label);
    fflush(stdout);
    pid_t p = fork();
    if (p == 0) { fn(); fflush(stdout); _exit(0); }
    if (p < 0) { perror("fork"); return -1; }
    int st = 0;
    waitpid(p, &st, 0);
    if (WIFSIGNALED(st)) printf("[%s] CHILD CRASH signal=%d\n", label, WTERMSIG(st));
    else if (WIFEXITED(st) && WEXITSTATUS(st)) printf("[%s] child exit=%d\n", label, WEXITSTATUS(st));
    else printf("[%s] child ok\n", label);
    fflush(stdout);
    return st;
}

static void test_quant() {
    printf("\n===== QUANTIZE =====\n");
    int d64[4] = {1, 1, 1, 64};
    std::vector<double> ties = gen_ties(64);
    // shadow same v6? gen_ties returns vector<double> with ~64; keep exactly 64
    ties.resize(64);
    bool q13only = getenv("PROBE_Q13_ONLY") != nullptr;
    if (!q13only) {

    // Q1-Q2: float -> int8, float scale, int8 zp, scale=1/2/0.5, zp=0/odd
    {
        int sdt = DT_FLOAT, odt = DT_INT8, dtin = DT_FLOAT;
        qres r1 = qt("Q1_f2i_scale1_zp0", dtin, sdt, odt, odt, ties, 1.0, 0.0, 3, 1, 0, d64, 4, -128, 127);
        q_compare("Q1", r1, odt, [&] {
            std::vector<double> xs;
            for (double v : ties) xs.push_back(round_dt(dtin, v));
            return xs;
        }(), std::vector<double>(64, 1.0), std::vector<double>(64, 0.0), -128, 127);
        std::vector<double> xsf;
        for (double v : ties) xsf.push_back(round_dt(dtin, v));
        qres r2 = qt("Q2_f2i_scale2_zp7", dtin, sdt, odt, odt, ties, 2.0, 7.0, 3, 1, 0, d64, 4, -128, 127, false);
        q_compare("Q2", r2, odt, xsf, std::vector<double>(64, 2.0), std::vector<double>(64, 7.0), -128, 127);
        qres r3 = qt("Q2b_f2i_scale0.5_zp-5", dtin, sdt, odt, odt, ties, 0.5, -5.0, 3, 1, 0, d64, 4, -128, 127, false);
        q_compare("Q2b", r3, odt, xsf, std::vector<double>(64, 0.5), std::vector<double>(64, -5.0), -128, 127);
        qres r4 = qt("Q2c_f2i_scale1/3_zp3", dtin, sdt, odt, odt, ties, 1.0 / 3.0, 3.0, 3, 1, 0, d64, 4, -128, 127, false);
        std::vector<double> ss4(64, round_dt(sdt, 1.0 / 3.0));
        q_compare("Q2c", r4, odt, xsf, ss4, std::vector<double>(64, 3.0), -128, 127);
        // raw dump first 24 outputs of Q1
        if (r1.lr == 0) {
            printf("   Q1 raw out[0..23]:");
            for (int i = 0; i < 24; i++) printf(" %lld(x=%.9g)", qread(r1.out, odt, i), xsf[i]);
            printf("\n");
        }
    }

    // Q3: half input -> int8, scale float & half
    {
        std::vector<double> hv = ties;
        for (auto &v : hv) v = round_dt(DT_HALF, v);
        std::vector<double> xsh(64);
        std::vector<uint8_t> inb;
        for (size_t i = 0; i < 64; i++) {
            xsh[i] = round_dt(DT_HALF, ties[i]);
            auto e = enc_dt(DT_HALF, xsh[i]);
            inb.insert(inb.end(), e.begin(), e.end());
        }
        int sd[1] = {1};
        {
            auto sb = enc_dt(DT_FLOAT, 2.0);
            auto zb = enc_dt(DT_INT8, 7.0);
            qres r = quant_call("Q3_half2i_scaleF", DT_HALF, 4, d64, DT_FLOAT, 1, sd, DT_INT8,
                                DT_INT8, 3, 1, 0, inb, sb, zb, 64 + 128);
            q_compare("Q3_half2i_scaleF", r, DT_INT8, xsh, std::vector<double>(64, 2.0),
                      std::vector<double>(64, 7.0), -128, 127);
        }
        {
            auto sb = enc_dt(DT_HALF, 2.0);
            auto zb = enc_dt(DT_INT8, 7.0);
            qres r = quant_call("Q3b_half2i_scaleH", DT_HALF, 4, d64, DT_HALF, 1, sd, DT_INT8,
                                DT_INT8, 3, 1, 0, inb, sb, zb, 64 + 128);
            q_compare("Q3b_half2i_scaleH", r, DT_INT8, xsh, std::vector<double>(64, 2.0),
                      std::vector<double>(64, 7.0), -128, 127);
        }
    }

    // Q4: float input, half scale -> int8
    {
        std::vector<uint8_t> inb;
        std::vector<double> xs(64);
        for (size_t i = 0; i < 64; i++) {
            xs[i] = round_dt(DT_FLOAT, ties[i]);
            auto e = enc_dt(DT_FLOAT, xs[i]);
            inb.insert(inb.end(), e.begin(), e.end());
        }
        int sd[1] = {1};
        auto sb = enc_dt(DT_HALF, 0.5);
        auto zb = enc_dt(DT_INT8, -3.0);
        qres r = quant_call("Q4_f2i_scaleH", DT_FLOAT, 4, d64, DT_HALF, 1, sd, DT_INT8,
                            DT_INT8, 3, 1, 0, inb, sb, zb, 64 + 128);
        q_compare("Q4_f2i_scaleH", r, DT_INT8, xs, std::vector<double>(64, 0.5),
                  std::vector<double>(64, -3.0), -128, 127);
    }

    // Q5: out UINT8, zp=128
    {
        qt("Q5_f2u8_scale1_zp128", DT_FLOAT, DT_FLOAT, DT_UINT8, DT_UINT8, ties, 1.0, 128.0,
           3, 1, 0, d64, 4, 0, 255);
    }
    // Q6: out INT16 scale=1 zp=-100
    {
        qt("Q6_f2i16_scale1_zp-100", DT_FLOAT, DT_FLOAT, DT_INT16, DT_INT16, ties, 1.0, -100.0,
           3, 1, 0, d64, 4, -32768, 32767);
    }
    // Q7: out UINT16 scale=0.5 zp=1000
    {
        qt("Q7_f2u16_scale0.5_zp1000", DT_FLOAT, DT_FLOAT, DT_UINT16, DT_UINT16, ties, 0.5,
           1000.0, 3, 1, 0, d64, 4, 0, 65535);
    }
    // Q8: half/float combos with int16
    {
        qt("Q8_half2i16_scaleH", DT_HALF, DT_HALF, DT_INT16, DT_INT16, ties, 2.0, -3.0, 3, 1, 0,
           d64, 4, -32768, 32767);
    }

    // ---- Q10: per-channel axis=3, shape {1,2,4,8} ----
    {
        int d[4] = {1, 2, 4, 8};
        const double sc[8] = {1.0, 2.0, 4.0, 8.0, 0.5, 0.25, 0.75, 3.0};
        const double zc[8] = {0.0, 1.0, -1.0, 2.0, -2.0, 3.0, -3.0, 4.0};
        std::vector<uint8_t> inb;
        std::vector<double> xs(64), ss(64), zs(64);
        for (int i = 0; i < 64; i++) {
            double v = ((i % 17) - 8) * 0.5 + (((i / 8) % 4) - 1.5) * 0.25;
            xs[i] = round_dt(DT_FLOAT, v);
            auto e = enc_dt(DT_FLOAT, v);
            inb.insert(inb.end(), e.begin(), e.end());
            int c = i % 8;
            ss[i] = sc[c];
            zs[i] = zc[c];
        }
        std::vector<uint8_t> sb;
        for (int c = 0; c < 8; c++) { auto e = enc_dt(DT_FLOAT, sc[c]); sb.insert(sb.end(), e.begin(), e.end()); }
        std::vector<uint8_t> zb;
        for (int c = 0; c < 8; c++) { auto e = enc_dt(DT_INT8, zc[c]); zb.insert(zb.end(), e.begin(), e.end()); }
        int sd4[4] = {1, 1, 1, 8};
        qres r4 = quant_call("Q10_perChn_axis3_rank4", DT_FLOAT, 4, d, DT_FLOAT, 4, sd4, DT_INT8,
                             DT_INT8, 3, 1, 0, inb, sb, zb, 64 + 128);
        q_compare("Q10_perChn_axis3_rank4", r4, DT_INT8, xs, ss, zs, -128, 127);
        int sd1[1] = {8};
        qres r1 = quant_call("Q10b_perChn_axis3_rank1", DT_FLOAT, 4, d, DT_FLOAT, 1, sd1, DT_INT8,
                             DT_INT8, 3, 1, 0, inb, sb, zb, 64 + 128);
        q_compare("Q10b_perChn_axis3_rank1", r1, DT_INT8, xs, ss, zs, -128, 127);
        if (r4.lr == 0 && r1.lr == 0)
            printf("[Q10] rank4 vs rank1 outputs equal: %d\n",
                   memcmp(r4.out.data(), r1.out.data(), 64) == 0);
        // axis=-1 same as axis=3
        qres rm = quant_call("Q10c_perChn_axis-1", DT_FLOAT, 4, d, DT_FLOAT, 4, sd4, DT_INT8,
                             DT_INT8, -1, 1, 0, inb, sb, zb, 64 + 128);
        q_compare("Q10c_perChn_axis-1", rm, DT_INT8, xs, ss, zs, -128, 127);
        if (r4.lr == 0 && rm.lr == 0)
            printf("[Q10c] axis-1 vs axis3 outputs equal: %d\n",
                   memcmp(r4.out.data(), rm.out.data(), 64) == 0);
    }

    // ---- Q11: per-channel axis=1, shape {1,2,4,8} ----
    {
        int d[4] = {1, 2, 4, 8};
        const double sc[2] = {1.0, 4.0};
        const double zc[2] = {0.0, 10.0};
        std::vector<uint8_t> inb;
        std::vector<double> xs(64), ss(64), zs(64);
        for (int i = 0; i < 64; i++) {
            double v = ((i % 13) - 6) * 0.5 + 0.25;
            xs[i] = round_dt(DT_FLOAT, v);
            auto e = enc_dt(DT_FLOAT, v);
            inb.insert(inb.end(), e.begin(), e.end());
            int h = (i / 32) % 2;
            ss[i] = sc[h];
            zs[i] = zc[h];
        }
        std::vector<uint8_t> sb, zb;
        for (int c = 0; c < 2; c++) {
            auto e = enc_dt(DT_FLOAT, sc[c]); sb.insert(sb.end(), e.begin(), e.end());
            auto z = enc_dt(DT_INT8, zc[c]); zb.insert(zb.end(), z.begin(), z.end());
        }
        int sd[4] = {1, 2, 1, 1};
        qres r = quant_call("Q11_perChn_axis1", DT_FLOAT, 4, d, DT_FLOAT, 4, sd, DT_INT8, DT_INT8,
                            1, 1, 0, inb, sb, zb, 64 + 128);
        q_compare("Q11_perChn_axis1", r, DT_INT8, xs, ss, zs, -128, 127);
    }
    } // !q13only

    // ---- Q13: per-group axis=3, shape {1,2,4,8}, S=4, group=2 ----
    {
        int d[4] = {1, 2, 4, 8};
        const double sc[4] = {1.0, 2.0, 4.0, 8.0};
        const double zc[4] = {0.0, 1.0, 2.0, 3.0};
        std::vector<uint8_t> inb;
        std::vector<double> xs(64);
        for (int i = 0; i < 64; i++) {
            double v = ((i % 11) - 5) * 0.5 + 0.25;
            xs[i] = round_dt(DT_FLOAT, v);
            auto e = enc_dt(DT_FLOAT, v);
            inb.insert(inb.end(), e.begin(), e.end());
        }
        std::vector<uint8_t> sb, zb;
        for (int c = 0; c < 32; c++) {
            auto e = enc_dt(DT_FLOAT, sc[c % 4]); sb.insert(sb.end(), e.begin(), e.end());
            auto z = enc_dt(DT_INT8, zc[c % 4]); zb.insert(zb.end(), z.begin(), z.end());
        }
        int sd[4] = {1, 2, 4, 4};
        for (int group : {2, 5}) {
            char lab[64];
            snprintf(lab, sizeof lab, "Q13_perGroup_axis3_g%d", group);
            {
                qres r = quant_call(lab, DT_FLOAT, 4, d, DT_FLOAT, 4, sd, DT_INT8, DT_INT8, 3, group,
                                    0, inb, sb, zb, 64 + 128);
                if (r.lr == 0) {
                    const char *mnames[4] = {"g=c/2", "g=(c%2)*4+c/2", "g=3-c/2", "g=(c%2)*4+c/2 reversed"};
                    for (int map = 0; map < 4; map++) {
                        int cntv[10] = {0};
                        for (int v = 0; v < 10; v++) {
                            for (int i = 0; i < 64; i++) {
                                int c = i % 8;
                                int g;
                                if (map == 0) g = c / 2;
                                else if (map == 1) g = (c % 2) * 4 + c / 2;
                                else if (map == 2) g = 3 - c / 2;
                                else g = (c % 2) * 4 + (3 - c / 2);
                                double ref = qclamp(qv(v, xs[i], sc[g], zc[g]), -128, 127);
                                if (qread(r.out, DT_INT8, i) == (long long)llround(ref)) cntv[v]++;
                            }
                        }
                        int bi = 0;
                        for (int v = 1; v < 10; v++) if (cntv[v] > cntv[bi]) bi = v;
                        printf("[%s] map=%d(%s) best d%d=%d/64 (all: ", lab, map, mnames[map], bi, cntv[bi]);
                        for (int v = 0; v < 10; v++) printf("d%d=%d ", v, cntv[v]);
                        printf(")\n");
                    }
                }
            }
        }
        // valid boundary: shape {1,1,1,8}, S=2, group=5 (group in [ceil(8/2)=4, ...])
        {
            int d8[4] = {1, 1, 1, 8};
            std::vector<uint8_t> in8, sb2, zb2;
            std::vector<double> x8(8), ss8(8), zs8(8);
            for (int i = 0; i < 8; i++) {
                double v = (i - 4) * 0.75 + 0.125;
                x8[i] = round_dt(DT_FLOAT, v);
                auto e = enc_dt(DT_FLOAT, v);
                in8.insert(in8.end(), e.begin(), e.end());
                int g = i / 5;
                ss8[i] = sc[g];
                zs8[i] = zc[g];
            }
            for (int c = 0; c < 2; c++) {
                auto e = enc_dt(DT_FLOAT, sc[c]); sb2.insert(sb2.end(), e.begin(), e.end());
                auto z = enc_dt(DT_INT8, zc[c]); zb2.insert(zb2.end(), z.begin(), z.end());
            }
            int sd8[4] = {1, 1, 1, 2};
            qres r = quant_call("Q13b_perGroup_g5_S2", DT_FLOAT, 4, d8, DT_FLOAT, 4, sd8, DT_INT8,
                                DT_INT8, 3, 5, 0, in8, sb2, zb2, 8 + 128);
            q_compare("Q13b_perGroup_g5_S2", r, DT_INT8, x8, ss8, zs8, -128, 127);
        }
        // invalid group for S=4 (must be 2)
        for (int badg : {1, 3}) {
            char lab[64];
            snprintf(lab, sizeof lab, "Q13c_bad_group%d", badg);
            quant_call(lab, DT_FLOAT, 4, d, DT_FLOAT, 4, sd, DT_INT8, DT_INT8, 3, badg, 0, inb,
                       sb, zb, 64 + 128);
        }
    }

    // ---- Q14: w4 variations ----
    {
        std::vector<double> xsf;
        for (double v : ties) xsf.push_back(round_dt(DT_FLOAT, v));
        qres base = qt("Q14_w4_0", DT_FLOAT, DT_FLOAT, DT_INT8, DT_INT8, ties, 2.0, 7.0, 3, 1, 0,
                       d64, 4, -128, 127, false);
        for (int w4 : {1, 2, 7, 16}) {
            char lab[64];
            snprintf(lab, sizeof lab, "Q14_w4_%d", w4);
            qres r = qt(lab, DT_FLOAT, DT_FLOAT, DT_INT8, DT_INT8, ties, 2.0, 7.0, 3, 1, w4, d64,
                        4, -128, 127, false);
            printf("[%s] rc=%d lr=%d same_as_w4_0=%d\n", lab, r.rc, r.lr,
                   (base.lr == 0 && r.lr == 0) ? (memcmp(base.out.data(), r.out.data(), 64) == 0) : -1);
        }
    }

    // ---- Q15: error cases ----
    {
        int sd[1] = {1};
        std::vector<uint8_t> inb_f(64 * 4), inb_h(64 * 2);
        std::vector<double> xs(64);
        for (size_t i = 0; i < 64; i++) {
            float f = (float)ties[i];
            memcpy(&inb_f[i * 4], &f, 4);
            uint16_t h = f2h((float)ties[i]);
            memcpy(&inb_h[i * 2], &h, 2);
            xs[i] = f;
        }
        auto sf = enc_dt(DT_FLOAT, 1.0);
        auto sh = enc_dt(DT_HALF, 1.0);
        auto z8 = enc_dt(DT_INT8, 0.0);
        std::vector<uint8_t> in_i8(64, 5);
        // in INT8
        qres e1 = quant_call("Q15_inINT8", DT_INT8, 4, d64, DT_FLOAT, 1, sd, DT_INT8, DT_INT8, 3,
                             1, 0, in_i8, sf, z8, 64 + 128);
        // out FLOAT
        auto zf = enc_dt(DT_FLOAT, 0.0);
        qres e2 = quant_call("Q15_outFLOAT", DT_FLOAT, 4, d64, DT_FLOAT, 1, sd, DT_FLOAT, DT_FLOAT,
                             3, 1, 0, inb_f, sf, zf, 64 * 4 + 128);
        // out HALF
        auto zh = enc_dt(DT_HALF, 0.0);
        qres e3 = quant_call("Q15_outHALF", DT_FLOAT, 4, d64, DT_FLOAT, 1, sd, DT_HALF, DT_HALF,
                             3, 1, 0, inb_f, sf, zh, 64 * 2 + 128);
        // zp dtype mismatch
        qres e4 = quant_call("Q15_zp_dtype_mismatch", DT_FLOAT, 4, d64, DT_FLOAT, 1, sd,
                             DT_FLOAT, DT_INT8, 3, 1, 0, inb_f, sf, zf, 64 + 128);
        // scale dtype INT8
        auto s8 = enc_dt(DT_INT8, 1.0);
        qres e5 = quant_call("Q15_scale_dtype_INT8", DT_FLOAT, 4, d64, DT_INT8, 1, sd, DT_INT8,
                             DT_INT8, 3, 1, 0, inb_f, s8, z8, 64 + 128);
        // axis out of range
        qres e6 = quant_call("Q15_axis4", DT_FLOAT, 4, d64, DT_FLOAT, 1, sd, DT_INT8, DT_INT8, 4,
                             1, 0, inb_f, sf, z8, 64 + 128);
        qres e7 = quant_call("Q15_axis-5", DT_FLOAT, 4, d64, DT_FLOAT, 1, sd, DT_INT8, DT_INT8,
                             -5, 1, 0, inb_f, sf, z8, 64 + 128);
        // scale rank > in rank
        int sd5[5] = {1, 1, 1, 1, 8};
        qres e8 = quant_call("Q15_scale_rank5", DT_FLOAT, 4, d64, DT_FLOAT, 5, sd5, DT_INT8,
                             DT_INT8, 3, 1, 0, inb_f, sf, z8, 64 + 128);
        // shape mismatch per-group: in {1,2,4,8}, scale {1,1,4,4}, group 2 -> non-axis dims differ
        int dsh[4] = {1, 2, 4, 8};
        int sdsh[4] = {1, 1, 4, 4};
        std::vector<uint8_t> sb16, zb16;
        for (int c = 0; c < 16; c++) { sb16.insert(sb16.end(), sf.begin(), sf.end()); zb16.insert(zb16.end(), z8.begin(), z8.end()); }
        qres e9 = quant_call("Q15_scale_shape_mismatch", DT_FLOAT, 4, dsh, DT_FLOAT, 4, sdsh,
                             DT_INT8, DT_INT8, 3, 2, 0, inb_f, sb16, zb16, 64 + 128);
        // out shape mismatch (rank same, dims differ) e.g. out {1,2,4,4}
        int odsh[4] = {1, 2, 4, 7};
        qres e10 = quant_call("Q15_out_shape_mismatch", DT_FLOAT, 4, d64, DT_FLOAT, 1, sd, DT_INT8,
                              DT_INT8, 3, 1, 0, inb_f, sf, z8, 64 + 128, 4, odsh);
        printf("[Q15] summary: inINT8 rc=%d ; outFLOAT rc=%d ; outHALF rc=%d ; zpMismatch rc=%d ; scaleINT8 rc=%d ; axis4 rc=%d ; axis-5 rc=%d ; scaleRank5 rc=%d ; scaleShape rc=%d ; outShape rc=%d\n",
               e1.rc, e2.rc, e3.rc, e4.rc, e5.rc, e6.rc, e7.rc, e8.rc, e9.rc, e10.rc);
    }

    // ---- Q16: int8/uint8 input attempts (lead: int8->uint8 RELU idea) ----
    {
        int d[4] = {1, 4, 4, 8};
        std::vector<uint8_t> in8(128, 0), inu8(128, 0), sb1, zb1, zbu, zbi16, zbu16;
        for (int i = 0; i < 128; i++) { int v = (i % 13) - 6; in8[i] = (uint8_t)(int8_t)v; inu8[i] = (uint8_t)(v + 20); }
        auto ef = enc_dt(DT_FLOAT, 1.0f); sb1 = ef;
        auto z8 = enc_dt(DT_INT8, 0); zb1 = z8;
        auto zu = enc_dt(DT_UINT8, 0); zbu = zu;
        auto zi16 = enc_dt(DT_INT16, 0); zbi16 = zi16;
        auto zu16 = enc_dt(DT_UINT16, 0); zbu16 = zu16;
        int sd[1] = {1};
        qres a = quant_call("Q16_i8_to_u8", DT_INT8, 4, d, DT_FLOAT, 1, sd, DT_UINT8, DT_UINT8, 3, 1, 0, in8, sb1, zbu, 256);
        qres b = quant_call("Q16_i8_to_i8", DT_INT8, 4, d, DT_FLOAT, 1, sd, DT_INT8, DT_INT8, 3, 1, 0, in8, sb1, zb1, 256);
        qres c = quant_call("Q16_i8_to_i16", DT_INT8, 4, d, DT_FLOAT, 1, sd, DT_INT16, DT_INT16, 3, 1, 0, in8, sb1, zbi16, 512);
        qres e = quant_call("Q16_u8_to_u8", DT_UINT8, 4, d, DT_FLOAT, 1, sd, DT_UINT8, DT_UINT8, 3, 1, 0, inu8, sb1, zbu, 256);
        qres f = quant_call("Q16_u8_to_i8", DT_UINT8, 4, d, DT_FLOAT, 1, sd, DT_INT8, DT_INT8, 3, 1, 0, inu8, sb1, zb1, 256);
        printf("[Q16] summary: i8->u8 rc=%d ; i8->i8 rc=%d ; i8->i16 rc=%d ; u8->u8 rc=%d ; u8->i8 rc=%d\n",
               a.rc, b.rc, c.rc, e.rc, f.rc);
        // if any succeeded, show first bytes
        if (a.rc == 0 && a.lr == 0) {
            printf("Q16_i8_to_u8 first16 in/out:");
            for (int i = 0; i < 16; i++) printf(" %d/%d", (int8_t)in8[i], (int)a.out[i]);
            printf("\n");
        }
    }
}

// ===========================================================================
// TRANSPOSE
// ===========================================================================
struct tres {
    int rc = -1, lr = -1;
    size_t match = 0, total = 0;
};

static tres tr_case(const char *label, int dt, int rank, const int *in_dims, const int *perm,
                    int w2, int out_rank_override = 0, const int *out_dims_override = nullptr) {
    tres r;
    int rank_o = out_rank_override ? out_rank_override : rank;
    int odims[6];
    int eff_perm[6];
    bool perm_ok = true;
    for (int i = 0; i < rank; i++) eff_perm[i] = perm ? perm[i] : (rank - 1 - i);
    for (int i = 0; i < rank; i++)
        if (eff_perm[i] < 0 || eff_perm[i] >= rank) perm_ok = false;
    if (out_dims_override) {
        for (int i = 0; i < rank_o; i++) odims[i] = out_dims_override[i];
    } else if (perm_ok) {
        for (int i = 0; i < rank_o; i++) odims[i] = in_dims[eff_perm[i]];
    } else {
        for (int i = 0; i < rank_o; i++) odims[i] = in_dims[i < rank ? i : 0];
    }
    size_t nin = 1, nout = 1;
    for (int i = 0; i < rank; i++) nin *= (size_t)in_dims[i];
    for (int i = 0; i < rank_o; i++) nout *= (size_t)odims[i];
    size_t isz = dtsize(dt), osz = isz;
    std::vector<uint8_t> inb(nin * isz);
    for (size_t e = 0; e < nin; e++) {
        if (dt == DT_INT8) {
            int8_t v = (int8_t)((int)(e % 251) - 125);
            inb[e] = (uint8_t)v;
        } else if (dt == DT_HALF) {
            uint16_t h = (uint16_t)(0x3c00 + (e % 1023));
            memcpy(&inb[e * 2], &h, 2);
        } else if (dt == DT_FLOAT) {
            float f = (float)(e + 1) + 0.25f;
            memcpy(&inb[e * 4], &f, 4);
        } else {
            inb[e] = (uint8_t)(e * 7 + 3);
        }
    }
    void *sub = new_sub(label);
    if (!sub) return r;
    void *id = mkdesc(in_dims, rank, LAYOUT_NHWC, dt, "tr_in");
    void *od = mkdesc(odims, rank_o, LAYOUT_NHWC, dt, "tr_out");
    if (!id || !od) {
        A->sub_destroy(sub);
        if (id) A->destroy_desc(id);
        if (od) A->destroy_desc(od);
        return r;
    }
    buf_t bi, bo;
    size_t out_alloc = nout * osz + 128;
    if (buf_alloc(g_dev, &bi, nin * isz, "tr_in") != 0 ||
        buf_alloc(g_dev, &bo, out_alloc, "tr_out") != 0) {
        A->sub_destroy(sub);
        A->destroy_desc(id); A->destroy_desc(od);
        return r;
    }
    buf_zero(bo, 0xCD);
    buf_write(bi, inb.data(), inb.size());
    r.rc = A->transpose(g_xh, sub, w2, id, (void *)bi.va, od, (void *)bo.va, perm);
    printf("[%s] transpose(dt=%d rank=%d w2=0x%x perm=%s) rc=%d\n", label, dt, rank, w2,
           perm ? "given" : "NULL", r.rc);
    if (r.rc == 0) {
        r.lr = run_sub(sub, label);
        if (r.lr == 0) {
            std::vector<uint8_t> out(out_alloc);
            buf_read(bo, out.data(), out_alloc);
            bool canary_ok = true;
            for (size_t k = nout * osz; k < out_alloc; k++)
                if (out[k] != 0xCD) { canary_ok = false; break; }
            bool do_ref = (out_dims_override == nullptr) && perm_ok;
            if (do_ref) {
                size_t match = 0, first_bad = (size_t)-1;
                for (size_t j = 0; j < nout; j++) {
                    size_t tmp = j;
                    int oc[6];
                    for (int dd = rank_o - 1; dd >= 0; dd--) {
                        oc[dd] = (int)(tmp % (size_t)odims[dd]);
                        tmp /= (size_t)odims[dd];
                    }
                    int ic[6];
                    for (int i = 0; i < rank; i++) ic[eff_perm[i]] = oc[i];
                    size_t ii = 0;
                    for (int dd = 0; dd < rank; dd++) ii = ii * (size_t)in_dims[dd] + (size_t)ic[dd];
                    if (memcmp(&out[j * osz], &inb[ii * isz], osz) == 0) match++;
                    else if (first_bad == (size_t)-1) first_bad = j;
                }
                r.match = match;
                r.total = nout;
                printf("[%s] match=%zu/%zu canary_ok=%d\n", label, match, nout, canary_ok);
                if (first_bad != (size_t)-1) {
                    size_t tmp = first_bad;
                    int oc[6];
                    for (int dd = rank_o - 1; dd >= 0; dd--) {
                        oc[dd] = (int)(tmp % (size_t)odims[dd]);
                        tmp /= (size_t)odims[dd];
                    }
                    printf("[%s] first mismatch out_idx=%zu coords=[", label, first_bad);
                    for (int dd = 0; dd < rank_o; dd++) printf("%s%d", dd ? "," : "", oc[dd]);
                    printf("] got byte=0x%02x\n", out[first_bad * osz]);
                }
            } else {
                printf("[%s] lr=0 (no ref) canary_ok=%d\n", label, canary_ok);
            }
        }
    }
    A->sub_destroy(sub);
    A->destroy_desc(id);
    A->destroy_desc(od);
    buf_free(bi);
    buf_free(bo);
    return r;
}

static void test_transpose() {
    printf("\n===== TRANSPOSE =====\n");
    int d4[4] = {1, 3, 5, 7};
    int perms[8][4] = {
        {0, 1, 2, 3}, {0, 2, 1, 3}, {0, 1, 3, 2}, {0, 3, 2, 1},
        {0, 2, 3, 1}, {0, 3, 1, 2}, {3, 2, 1, 0}, {1, 0, 2, 3},
    };
    const char *pnames[8] = {"0123", "0213", "0132", "0321", "0231", "0312", "3210", "1023"};
    for (int dt : {DT_INT8, DT_HALF}) {
        for (int p = 0; p < 8; p++) {
            char lab[64];
            snprintf(lab, sizeof lab, "T_%s_%s_w2_0", dt == DT_INT8 ? "i8" : "f16", pnames[p]);
            tr_case(lab, dt, 4, d4, perms[p], 0);
        }
        {
            char lab[64];
            snprintf(lab, sizeof lab, "T_%s_NULLperm", dt == DT_INT8 ? "i8" : "f16");
            tr_case(lab, dt, 4, d4, nullptr, 0);
        }
    }
    // float
    for (int p : {0, 1, 2, 4, 5}) {
        char lab[64];
        snprintf(lab, sizeof lab, "T_f32_%s_w2_0", pnames[p]);
        tr_case(lab, DT_FLOAT, 4, d4, perms[p], 0);
    }
    // w2 variations
    tr_case("T_i8_0213_w2_1", DT_INT8, 4, d4, perms[1], 1);
    tr_case("T_i8_0213_w2_100000", DT_INT8, 4, d4, perms[1], 0x100000);
    tr_case("T_f16_0213_w2_1", DT_HALF, 4, d4, perms[1], 1);

    // larger shape 1,4,8,16 (512 elems)
    int dl[4] = {1, 4, 8, 16};
    for (int dt : {DT_INT8, DT_HALF, DT_FLOAT}) {
        for (int p : {1, 4, 5}) {
            char lab[64];
            snprintf(lab, sizeof lab, "TL_%s_%s", dt == DT_INT8 ? "i8" : dt == DT_HALF ? "f16" : "f32",
                     pnames[p]);
            tr_case(lab, dt, 4, dl, perms[p], 0);
        }
        char lab[64];
        snprintf(lab, sizeof lab, "TL_%s_0213_big", dt == DT_INT8 ? "i8" : dt == DT_HALF ? "f16" : "f32");
        int dbig[4] = {1, 64, 40, 16};
        tr_case(lab, dt, 4, dbig, perms[1], 0);
    }

    // rank 2, 3, 5, 1
    {
        int d2[2] = {4, 8}, p2[2] = {1, 0};
        tr_case("T_i8_rank2_10", DT_INT8, 2, d2, p2, 0);
        tr_case("T_f16_rank2_10", DT_HALF, 2, d2, p2, 0);
        tr_case("T_f32_rank2_10", DT_FLOAT, 2, d2, p2, 0);
        int d3[3] = {2, 3, 4}, p3[3] = {0, 2, 1};
        tr_case("T_i8_rank3_021", DT_INT8, 3, d3, p3, 0);
        tr_case("T_f16_rank3_021", DT_HALF, 3, d3, p3, 0);
        int d5[5] = {1, 2, 2, 2, 3}, p5[5] = {0, 1, 2, 4, 3};
        tr_case("T_i8_rank5", DT_INT8, 5, d5, p5, 0);
        int d1[1] = {7}, p1[1] = {0};
        tr_case("T_i8_rank1", DT_INT8, 1, d1, p1, 0);
        // uint8?
        tr_case("T_u8_0213", DT_UINT8, 4, d4, perms[1], 0);
    }

    // errors
    {
        int pbad[4] = {0, 2, 1, 4};
        tr_case("T_err_perm4", DT_INT8, 4, d4, pbad, 0);
        int pneg[4] = {-1, 1, 2, 3};
        tr_case("T_err_perm-1", DT_INT8, 4, d4, pneg, 0);
        tr_case("T_err_dtype_INT4", DT_INT4, 4, d4, perms[1], 0);
        int od3[3] = {3, 5, 7};
        tr_case("T_err_outrank3", DT_INT8, 4, d4, perms[1], 0, 3, od3);
        int odb[4] = {1, 3, 5, 8};
        tr_case("T_err_outshape", DT_INT8, 4, d4, perms[1], 0, 4, odb);
    }
}

// ===========================================================================
// CONCAT
// ===========================================================================
struct cres {
    int rc = -1, lr = -1;
    std::vector<uint8_t> out;
    size_t out_bytes = 0;
};

static cres concat_case(const char *label, int dt, int n, int axis, const int in_dims[4],
                        int out_axis_dim, int arg8, int bad_input_idx = -1) {
    cres r;
    int odims[4] = {in_dims[0], in_dims[1], in_dims[2], in_dims[3]};
    int ax = axis < 0 ? axis + 4 : axis;
    if (ax >= 0 && ax < 4) odims[ax] = out_axis_dim;
    size_t out_n = 1;
    for (int i = 0; i < 4; i++) out_n *= (size_t)odims[i];
    size_t esz = dtsize(dt);
    std::vector<std::vector<uint8_t>> inbufs(n);
    std::vector<std::vector<int>> idims(n, std::vector<int>(4));
    std::vector<uint8_t> expected(out_n * esz, 0);
    for (int k = 0; k < n; k++) {
        for (int i = 0; i < 4; i++) idims[k][i] = in_dims[i];
        if (k == bad_input_idx) idims[k][1] += 1;
        size_t nin = 1;
        for (int i = 0; i < 4; i++) nin *= (size_t)idims[k][i];
        inbufs[k].resize(nin * esz);
        for (size_t e = 0; e < nin; e++) {
            if (dt == DT_FLOAT) {
                float f = (float)(k * 1000 + (int)e) + 0.25f;
                memcpy(&inbufs[k][e * 4], &f, 4);
            } else if (dt == DT_HALF) {
                uint16_t h = (uint16_t)(0x3c00 + (k * 64 + (int)(e % 64)) % 1023);
                memcpy(&inbufs[k][e * 2], &h, 2);
            } else if (dt == DT_INT8) {
                inbufs[k][e] = (uint8_t)(int8_t)(k * 40 + (int)(e % 16) - 60);
            } else {
                inbufs[k][e] = (uint8_t)(k * 50 + (int)(e % 16) + 1);
            }
        }
    }
    // expected (only when valid: axis in range, out_axis_dim == n*in_dims[ax], no bad input)
    bool can_ref = (ax >= 0 && ax < 4) && (out_axis_dim == n * in_dims[ax]) && bad_input_idx < 0;
    if (can_ref) {
        for (size_t j = 0; j < out_n; j++) {
            size_t tmp = j;
            int oc[4];
            for (int d = 3; d >= 0; d--) { oc[d] = (int)(tmp % (size_t)odims[d]); tmp /= (size_t)odims[d]; }
            int sz = in_dims[ax];
            int k = oc[ax] / sz;
            size_t ii = 0;
            for (int d = 0; d < 4; d++) {
                int c = oc[d];
                if (d == ax) c -= k * sz;
                ii = ii * (size_t)in_dims[d] + (size_t)c;
            }
            memcpy(&expected[j * esz], &inbufs[k][ii * esz], esz);
        }
    }
    void *sub = new_sub(label);
    if (!sub) return r;
    void *od = mkdesc(odims, 4, LAYOUT_NHWC, dt, "cat_out");
    if (!od) { A->sub_destroy(sub); return r; }
    void *ids[8] = {nullptr};
    buf_t ib[8];
    bool ok = true;
    for (int k = 0; k < n; k++) {
        ids[k] = mkdesc(idims[k].data(), 4, LAYOUT_NHWC, dt, "cat_in");
        if (!ids[k]) { ok = false; break; }
        if (buf_alloc(g_dev, &ib[k], inbufs[k].size(), "cat_in") != 0) { ok = false; break; }
        buf_write(ib[k], inbufs[k].data(), inbufs[k].size());
    }
    buf_t bo;
    size_t alloc = out_n * esz + 128;
    if (ok && buf_alloc(g_dev, &bo, alloc, "cat_out") == 0) {
        buf_zero(bo, 0xCD);
        void *idescs[8], *iptrs[8];
        for (int k = 0; k < n; k++) {
            idescs[k] = ids[k];
            iptrs[k] = (void *)ib[k].va;
        }
        r.rc = A->concat(g_xh, sub, axis, od, (void *)bo.va, idescs, iptrs, n, arg8);
        printf("[%s] concat(dt=%d n=%d axis=%d arg8=0x%x) rc=%d\n", label, dt, n, axis,
               (unsigned)arg8, r.rc);
        if (r.rc == 0) {
            r.lr = run_sub(sub, label);
            if (r.lr == 0) {
                r.out_bytes = alloc;
                r.out.resize(alloc);
                buf_read(bo, r.out.data(), alloc);
                bool canary_ok = true;
                for (size_t k = out_n * esz; k < alloc; k++)
                    if (r.out[k] != 0xCD) { canary_ok = false; break; }
                if (can_ref) {
                    size_t match = 0, bad = (size_t)-1;
                    for (size_t j = 0; j < out_n; j++)
                        if (memcmp(&r.out[j * esz], &expected[j * esz], esz) == 0) match++;
                        else if (bad == (size_t)-1) bad = j;
                    printf("[%s] match=%zu/%zu canary_ok=%d\n", label, match, out_n, canary_ok);
                    if (bad != (size_t)-1) printf("[%s] first mismatch out_idx=%zu\n", label, bad);
                } else {
                    printf("[%s] lr=0 (no ref) canary_ok=%d\n", label, canary_ok);
                }
            }
        }
        buf_free(bo);
    }
    for (int k = 0; k < n; k++) {
        if (ids[k]) A->destroy_desc(ids[k]);
        if (ib[k].mem) buf_free(ib[k]);
    }
    A->destroy_desc(od);
    A->sub_destroy(sub);
    return r;
}

static void test_concat() {
    printf("\n===== CONCAT =====\n");
    int d[4] = {1, 2, 2, 4};
    cres c3 = concat_case("C1_f32_n2_axis3", DT_FLOAT, 2, 3, d, 8, 0);
    concat_case("C2_f32_n3_axis1", DT_FLOAT, 3, 1, d, 6, 0);
    concat_case("C3_f32_n2_axis2", DT_FLOAT, 2, 2, d, 4, 0);
    cres cm = concat_case("C4_f32_n2_axis-1", DT_FLOAT, 2, -1, d, 8, 0);
    if (c3.lr == 0 && cm.lr == 0)
        printf("[C4] axis-1 vs axis3 outputs equal: %d\n",
               memcmp(c3.out.data(), cm.out.data(), c3.out_bytes) == 0);
    // half / int8 (expected rejected or kernel mismatch)
    cres ch = concat_case("C6_f16_n2_axis3", DT_HALF, 2, 3, d, 8, 0);
    cres ci = concat_case("C7_i8_n2_axis3", DT_INT8, 2, 3, d, 8, 0);
    printf("[C6/C7] summary: half rc=%d lr=%d ; int8 rc=%d lr=%d\n", ch.rc, ch.lr, ci.rc, ci.lr);
    // arg8 variants
    concat_case("C8_f32_arg8_0x20000", DT_FLOAT, 2, 3, d, 8, 0x20000);
    concat_case("C9_f32_arg8_0x800000", DT_FLOAT, 2, 3, d, 8, 0x800000);
    concat_case("C10_f32_arg8_0x800001", DT_FLOAT, 2, 3, d, 8, 0x800001);
    // errors
    concat_case("C11_err_axis4", DT_FLOAT, 2, 4, d, 4, 0);
    concat_case("C12_err_axis-5", DT_FLOAT, 2, -5, d, 4, 0);
    concat_case("C13_err_outdim7", DT_FLOAT, 2, 3, d, 7, 0);
    concat_case("C14_err_input_shape", DT_FLOAT, 2, 3, d, 8, 0, 1);
    int d2[4] = {1, 2, 4, 4};
    concat_case("C15_f32_n2_axis2_w4", DT_FLOAT, 2, 2, d2, 8, 0);
    concat_case("C16_f32_n2_axis0", DT_FLOAT, 2, 0, d, 2, 0);
    // n=1 last (previously crashed SIGSEGV pc off 0x57c588)
    concat_case("C5_f32_n1_axis3", DT_FLOAT, 1, 3, d, 4, 0);
}

// ===========================================================================
// PAD
// ===========================================================================
struct pres {
    int rc = -1, lr = -1;
};

static pres pad_case(const char *label, int dt, int out_dt, int rank, const int *in_dims,
                     const int *pads, int npads, const int *axes, int naxes, int w6,
                     const void *const_ptr, int w7, bool print_matrix = false,
                     const int *out_dims_override = nullptr) {
    pres r;
    int odims[6];
    for (int i = 0; i < rank; i++) odims[i] = in_dims[i];
    if (!out_dims_override && axes) {
        for (int a = 0; a < naxes; a++) {
            int ax = axes[a] < 0 ? axes[a] + rank : axes[a];
            if (ax >= 0 && ax < rank && 2 * a + 1 < npads)
                odims[ax] += pads[2 * a] + pads[2 * a + 1];
        }
    }
    if (out_dims_override)
        for (int i = 0; i < rank; i++) odims[i] = out_dims_override[i];
    size_t nin = 1, nout = 1;
    for (int i = 0; i < rank; i++) nin *= (size_t)in_dims[i];
    for (int i = 0; i < rank; i++) nout *= (size_t)odims[i];
    size_t isz = dtsize(dt), osz = dtsize(out_dt);
    std::vector<uint8_t> inb(nin * isz);
    for (size_t e = 0; e < nin; e++) {
        if (dt == DT_FLOAT) { float f = (float)((e * 3) % 50) + 0.5f; memcpy(&inb[e * 4], &f, 4); }
        else if (dt == DT_HALF) { uint16_t h = (uint16_t)(0x3c00 + (e % 1023)); memcpy(&inb[e * 2], &h, 2); }
        else if (dt == DT_INT8) { inb[e] = (uint8_t)(int8_t)((int)(e % 100) - 50); }
        else { inb[e] = (uint8_t)(e + 1); }
    }
    void *sub = new_sub(label);
    if (!sub) return r;
    void *pd = nullptr;
    int rc0 = A->create_pad_desc(&pd);
    if (rc0 != 0 || !pd) {
        printf("[%s] create_pad_desc -> rc=%d\n", label, rc0);
        A->sub_destroy(sub);
        return r;
    }
    int64_t pads64[16] = {0}, axes64[8] = {0};
    for (int a = 0; a < naxes; a++) {
        axes64[a] = axes ? axes[a] : 0;
        if (2 * a + 1 < npads) {
            pads64[a] = pads[2 * a];
            pads64[naxes + a] = pads[2 * a + 1];
        }
    }
    if (naxes == 0)
        for (int i = 0; i < npads && i < 16; i++) pads64[i] = pads ? pads[i] : 0;
    int rc1 = A->set_pad_desc(pd, pads64, npads, axes64, naxes,
                              const_cast<void *>(const_ptr), w6, w7);
    printf("[%s] set_pad_desc(npads=%d,naxes=%d,useConst=%d,mode=%d) -> %d\n", label, npads,
           naxes, w6, w7, rc1);
    void *id = mkdesc(in_dims, rank, LAYOUT_NHWC, dt, "pad_in");
    void *od = mkdesc(odims, rank, LAYOUT_NHWC, out_dt, "pad_out");
    if (!id || !od) {
        A->sub_destroy(sub);
        if (pd && A->destroy_pad_desc) A->destroy_pad_desc(pd);
        if (id) A->destroy_desc(id);
        if (od) A->destroy_desc(od);
        return r;
    }
    buf_t bi, bo;
    size_t big_esz = isz > osz ? isz : osz;
    size_t alloc = nout * big_esz * 2 + 256;
    if (buf_alloc(g_dev, &bi, nin * isz, "pad_in") != 0 ||
        buf_alloc(g_dev, &bo, alloc, "pad_out") != 0) {
        A->sub_destroy(sub);
        if (A->destroy_pad_desc) A->destroy_pad_desc(pd);
        A->destroy_desc(id); A->destroy_desc(od);
        return r;
    }
    buf_zero(bo, 0xCD);
    buf_write(bi, inb.data(), inb.size());
    r.rc = A->pad_create(g_xh, sub, pd, id, (void *)bi.va, od, (void *)bo.va);
    printf("[%s] pad_create(dt=%d->%d rank=%d) rc=%d\n", label, dt, out_dt, rank, r.rc);
    if (r.rc == 0) {
        r.lr = run_sub(sub, label);
        if (r.lr == 0) {
            std::vector<uint8_t> out(alloc);
            buf_read(bo, out.data(), alloc);
            bool canary_ok = true;
            for (size_t k = alloc - 128; k < alloc; k++)
                if (out[k] != 0xCD) { canary_ok = false; break; }
            bool ref_ok = (dt == out_dt) && (dt == DT_FLOAT || dt == DT_HALF) && out_dims_override == nullptr;
            if (ref_ok) {
                std::vector<uint8_t> exp(nout * osz);
                uint8_t padbytes[4] = {0};
                if (w6 == 1 && const_ptr) memcpy(padbytes, const_ptr, osz);
                size_t match = 0, bad = (size_t)-1;
                for (size_t j = 0; j < nout; j++) {
                    size_t tmp = j;
                    int oc[6];
                    for (int d = rank - 1; d >= 0; d--) { oc[d] = (int)(tmp % (size_t)odims[d]); tmp /= (size_t)odims[d]; }
                    int ic[6];
                    for (int d = 0; d < rank; d++) ic[d] = oc[d];
                    for (int a = 0; a < naxes; a++) {
                        int ax = axes[a] < 0 ? axes[a] + rank : axes[a];
                        if (ax < 0 || ax >= rank) continue;
                        int m = in_dims[ax];
                        int v = (oc[ax] - pads[2 * a]) % m;
                        if (v < 0) v += m;
                        ic[ax] = v;
                    }
                    size_t ii = 0;
                    for (int d = 0; d < rank; d++) ii = ii * (size_t)in_dims[d] + (size_t)ic[d];
                    memcpy(&exp[j * osz], &inb[ii * isz], osz);
                    if (w6 == 1 && const_ptr) { (void)padbytes; }
                    if (memcmp(&out[j * osz], &exp[j * osz], osz) == 0) match++;
                    else if (bad == (size_t)-1) bad = j;
                }
                printf("[%s] match=%zu/%zu canary_ok=%d\n", label, match, nout, canary_ok);
                if (bad != (size_t)-1) {
                    size_t tmp = bad;
                    int oc[6];
                    for (int d = rank - 1; d >= 0; d--) { oc[d] = (int)(tmp % (size_t)odims[d]); tmp /= (size_t)odims[d]; }
                    printf("[%s] first mismatch out_idx=%zu coords=[", label, bad);
                    for (int d = 0; d < rank; d++) printf("%s%d", d ? "," : "", oc[d]);
                    uint32_t g4 = 0, e4 = 0;
                    memcpy(&g4, &out[bad * osz], osz < 4 ? osz : 4);
                    memcpy(&e4, &exp[bad * osz], osz < 4 ? osz : 4);
                    printf("] got=0x%08x exp=0x%08x\n", g4, e4);
                }
                if (print_matrix && rank == 4 && odims[3] >= 1) {
                    printf("[%s] out matrix H=%d W=%d:\n", label, odims[1], odims[2]);
                    for (int h = 0; h < odims[1]; h++) {
                        printf("   ");
                        for (int w = 0; w < odims[2]; w++) {
                            size_t j = ((size_t)h * odims[2] + w) * (size_t)odims[3];
                            if (dt == DT_FLOAT) { float f; memcpy(&f, &out[j * 4], 4); printf(" %7.2f", f); }
                            else { uint16_t hv; memcpy(&hv, &out[j * 2], 2); printf(" %7.3f", h2f(hv)); }
                        }
                        printf("\n");
                    }
                }
            } else {
                printf("[%s] lr=0 canary_ok=%d first_out=", label, canary_ok);
                for (int k = 0; k < 8; k++) printf("0x%02x ", out[k]);
                printf("\n");
            }
        }
    }
    A->sub_destroy(sub);
    if (A->destroy_pad_desc) A->destroy_pad_desc(pd);
    A->destroy_desc(id);
    A->destroy_desc(od);
    buf_free(bi);
    buf_free(bo);
    return r;
}

static void test_pad() {
    printf("\n===== PAD =====\n");
    int din[4] = {1, 2, 2, 4};
    int pads_both[4] = {1, 1, 1, 1};
    int axes_hw[2] = {1, 2};
    float c75 = 7.5f;
    uint16_t c15 = 0x3e00; // half 1.5
    pad_case("P1_f32_w6_0_w7_3", DT_FLOAT, DT_FLOAT, 4, din, pads_both, 4, axes_hw, 2, 0, nullptr, 3, false);
    pad_case("P2_f32_w6_1_const7.5", DT_FLOAT, DT_FLOAT, 4, din, pads_both, 4, axes_hw, 2, 1, &c75, 3, false);
    // asymmetric pads H=(1,2), W=(0,3)
    int pads_asym[4] = {1, 2, 0, 3};
    pad_case("P2b_f32_asym", DT_FLOAT, DT_FLOAT, 4, din, pads_asym, 4, axes_hw, 2, 1, &c75, 3, true);
    pad_case("P3_f16_w6_0_w7_3", DT_HALF, DT_HALF, 4, din, pads_both, 4, axes_hw, 2, 0, nullptr, 3, false);
    pad_case("P4_f16_w6_1_const1.5", DT_HALF, DT_HALF, 4, din, pads_both, 4, axes_hw, 2, 1, &c15, 3, false);
    // single channel matrix print
    int d1c[4] = {1, 2, 2, 1};
    pad_case("P5_f32_matrix", DT_FLOAT, DT_FLOAT, 4, d1c, pads_both, 4, axes_hw, 2, 0, nullptr, 3, true);
    // pad on channel axis
    int pads_c[2] = {1, 2};
    int axes_c[1] = {3};
    pad_case("P6_f32_padC", DT_FLOAT, DT_FLOAT, 4, din, pads_c, 2, axes_c, 1, 0, nullptr, 3, false);
    // mode wrong values (expect rejection)
    pad_case("P7_err_w7_0", DT_FLOAT, DT_FLOAT, 4, din, pads_both, 4, axes_hw, 2, 0, nullptr, 0, false);
    pad_case("P7b_err_w7_1", DT_FLOAT, DT_FLOAT, 4, din, pads_both, 4, axes_hw, 2, 0, nullptr, 1, false);
    pad_case("P7c_err_w7_2", DT_FLOAT, DT_FLOAT, 4, din, pads_both, 4, axes_hw, 2, 0, nullptr, 2, false);
    // no-op: naxes=0, pads 8 zeros
    int pads0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    pad_case("P8_f32_noop_axes0", DT_FLOAT, DT_FLOAT, 4, din, pads0, 8, nullptr, 0, 0, nullptr, 3, false);
    // int8 dtype
    pad_case("P9a_i8_in_i8_out", DT_INT8, DT_INT8, 4, din, pads_both, 4, axes_hw, 2, 0, nullptr, 3, false);
    pad_case("P9b_i8_in_f16_out", DT_INT8, DT_HALF, 4, din, pads_both, 4, axes_hw, 2, 0, nullptr, 3, false);
    pad_case("P9c_f16_in_i8_out", DT_HALF, DT_INT8, 4, din, pads_both, 4, axes_hw, 2, 0, nullptr, 3, false);
    // validation errors
    int d3[3] = {1, 2, 2};
    pad_case("P10_err_rank3", DT_FLOAT, DT_FLOAT, 3, d3, pads_both, 4, axes_hw, 2, 0, nullptr, 3, false);
    int bad_axes[2] = {1, 5};
    pad_case("P10b_err_axis5", DT_FLOAT, DT_FLOAT, 4, din, pads_both, 4, bad_axes, 2, 0, nullptr, 3, false);
    int bad_out[4] = {1, 4, 4, 5};
    pad_case("P10c_err_outdims", DT_FLOAT, DT_FLOAT, 4, din, pads_both, 4, axes_hw, 2, 0, nullptr, 3, false, bad_out);
    int npads_bad[6] = {1, 1, 1, 1, 0, 0};
    pad_case("P10d_err_npads6", DT_FLOAT, DT_FLOAT, 4, din, npads_bad, 6, axes_hw, 2, 0, nullptr, 3, false);
    // wrap-boundary characterization (pads given as (low,high) pairs per axis)
    int p2c[4] = {0, 0, 0, 2};   // W high == inW
    pad_case("P2c_W_high_eq_inW", DT_FLOAT, DT_FLOAT, 4, din, p2c, 4, axes_hw, 2, 0, nullptr, 3, false);
    int p2d[4] = {0, 0, 2, 1};   // W low == inW
    pad_case("P2d_W_low_eq_inW", DT_FLOAT, DT_FLOAT, 4, din, p2d, 4, axes_hw, 2, 0, nullptr, 3, false);
    int p2e[4] = {0, 0, 3, 0};   // W low > inW
    pad_case("P2e_W_low_gt_inW", DT_FLOAT, DT_FLOAT, 4, din, p2e, 4, axes_hw, 2, 0, nullptr, 3, false);
    int din4[4] = {1, 2, 4, 4};
    int p2f[4] = {0, 0, 1, 2};   // inW=4 low1 high2 => outW=7 (<2*inW)
    pad_case("P2f_W4_low1_high2", DT_FLOAT, DT_FLOAT, 4, din4, p2f, 4, axes_hw, 2, 0, nullptr, 3, false);
    int p2g[4] = {1, 2, 0, 3};   // H low1 high2 (outH=5 > 2*inH=4)
    pad_case("P2g_H_low1_high2", DT_FLOAT, DT_FLOAT, 4, din, p2g, 4, axes_hw, 2, 0, nullptr, 3, true);
}

// ===========================================================================
// GATHER / SCATTERND / SWIZZLE
// ===========================================================================
static void fill_bytes(std::vector<uint8_t> &b, int dt) {
    size_t sz = dtsize(dt), n = b.size() / sz;
    b.resize(n * sz);
    for (size_t e = 0; e < n; e++) {
        if (dt == DT_FLOAT) { float f = (float)(e * 3 % 50) + 0.5f; memcpy(&b[e * 4], &f, 4); }
        else if (dt == DT_HALF) { uint16_t h = (uint16_t)(0x3c00 + (e % 1023)); memcpy(&b[e * 2], &h, 2); }
        else if (dt == DT_INT8) { b[e] = (uint8_t)(int8_t)((int)(e % 101) - 50); }
        else if (dt == DT_UINT8) { b[e] = (uint8_t)(e % 251); }
        else if (dt == DT_INT32) { int32_t v = (int32_t)e; memcpy(&b[e * 4], &v, 4); }
        else b[e] = (uint8_t)(e * 7 + 3);
    }
}

static void gather_case(const char *label, int dt, int in_rank, const int *in_dims, int axis,
                        int ind_rank, const int *ind_dims, const int32_t *ind_vals,
                        const int *out_dims, int out_rank) {
    void *sub = new_sub(label);
    if (!sub) { printf("[%s] sub=null\n", label); return; }
    void *id = mkdesc(in_dims, in_rank, LAYOUT_NHWC, dt, "g_in");
    void *ind = mkdesc(ind_dims, ind_rank, LAYOUT_LINEAR, DT_INT32, "g_ind");
    void *od = mkdesc(out_dims, out_rank, LAYOUT_NHWC, dt, "g_out");
    size_t nin = 1, nind = 1, nout = 1;
    for (int i = 0; i < in_rank; i++) nin *= in_dims[i];
    for (int i = 0; i < ind_rank; i++) nind *= ind_dims[i];
    for (int i = 0; i < out_rank; i++) nout *= out_dims[i];
    size_t isz = dtsize(dt), osz = isz;
    std::vector<uint8_t> inb(nin * isz);
    fill_bytes(inb, dt);
    std::vector<int32_t> inds(nind);
    for (size_t i = 0; i < nind; i++) inds[i] = ind_vals[i];
    buf_t bi, bind, bo;
    size_t alloc = nout * osz + 256;
    if (buf_alloc(g_dev, &bi, nin * isz, "g_in") || buf_alloc(g_dev, &bind, nind * 4, "g_ind") ||
        buf_alloc(g_dev, &bo, alloc, "g_out")) {
        printf("[%s] alloc fail\n", label); A->sub_destroy(sub); return;
    }
    buf_zero(bo, 0xCD);
    buf_write(bi, inb.data(), inb.size());
    buf_write(bind, inds.data(), inds.size() * 4);
    int rc = A->gather(g_xh, sub, axis, id, (void *)bi.va, ind, (void *)bind.va, od, (void *)bo.va);
    printf("[%s] gather(dt=%d inrank=%d axis=%d indrank=%d outrank=%d) rc=%d\n", label, dt,
           in_rank, axis, ind_rank, out_rank, rc);
    if (rc == 0) {
        int lr = run_sub(sub, label);
        printf("[%s] launch rc=%d\n", label, lr);
        if (lr == 0) {
            std::vector<uint8_t> out(alloc);
            buf_read(bo, out.data(), alloc);
            bool canary = true;
            for (size_t k = nout * osz; k < alloc; k++) if (out[k] != 0xCD) canary = false;
            // byte-wise reference for Gather (ONNX semantics)
            int ax = axis < 0 ? axis + in_rank : axis;
            std::vector<uint8_t> ref(nout * osz, 0xEE);
            bool ok_ref = true;
            if (ax >= 0 && ax < in_rank) {
                // iterate output coords
                for (size_t oi = 0; oi < nout; oi++) {
                    int coords[6] = {0};
                    size_t t = oi;
                    for (int d = out_rank - 1; d >= 0; d--) { coords[d] = (int)(t % out_dims[d]); t /= out_dims[d]; }
                    size_t src[6];
                    for (int d = 0; d < in_rank; d++) {
                        if (d < ax) src[d] = (size_t)coords[d];
                        else if (d == ax) {
                            size_t ii = 0, mul = 1;
                            for (int k = ind_rank - 1; k >= 0; k--) {
                                ii += (size_t)coords[ax + k] * mul; mul *= ind_dims[k];
                            }
                            int32_t iv = inds[ii];
                            if (iv < 0) iv += in_dims[d];
                            src[d] = (size_t)iv;
                        } else src[d] = (size_t)coords[d + ind_rank - 1];
                    }
                    size_t lin = 0;
                    for (int d = 0; d < in_rank; d++) lin = lin * in_dims[d] + src[d];
                    if (lin < nin) memcpy(&ref[oi * osz], &inb[lin * isz], isz);
                    else ok_ref = false;
                }
            } else ok_ref = false;
            size_t match = 0;
            for (size_t i = 0; i < nout; i++)
                if (memcmp(&out[i * osz], &ref[i * osz], osz) == 0) match++;
            printf("[%s] match=%zu/%zu canary_ok=%d\n", label, match, nout, canary);
        }
    }
    if (A->destroy_desc) { A->destroy_desc(id); A->destroy_desc(ind); A->destroy_desc(od); }
    A->sub_destroy(sub);
}

static void test_gather() {
    printf("\n===== GATHER =====\n");
    int din[4] = {1, 2, 2, 4};
    int32_t iv2[2] = {1, 0};
    int ind1[1] = {2};
    int out1[4] = {1, 2, 2, 4};
    gather_case("G1_f32_axis1", DT_FLOAT, 4, din, 1, 1, ind1, iv2, out1, 4);
    int32_t iv3[3] = {3, 1, 0};
    int ind3[1] = {3};
    int out3[4] = {1, 2, 2, 3};
    gather_case("G2_f32_axis3", DT_FLOAT, 4, din, 3, 1, ind3, iv3, out3, 4);
    gather_case("G3_f32_axis-1", DT_FLOAT, 4, din, -1, 1, ind3, iv3, out3, 4);
    gather_case("G4_f16_axis1", DT_HALF, 4, din, 1, 1, ind1, iv2, out1, 4);
    gather_case("G5_i8_axis1", DT_INT8, 4, din, 1, 1, ind1, iv2, out1, 4);
    gather_case("G6_f32_axis3", DT_FLOAT, 4, din, 3, 1, ind3, iv3, out3, 4);
    int32_t ivneg[3] = {-1, 1, 0};
    gather_case("G6b_f32_axis3_negs", DT_FLOAT, 4, din, 3, 1, ind3, ivneg, out3, 4);
    // indices rank 2: shape {2,1}
    int ind2d[2] = {2, 1};
    int out2[5] = {1, 2, 2, 1, 4};
    gather_case("G7_f32_indrank2_axis2", DT_FLOAT, 4, din, 2, 2, ind2d, iv2, out2, 5);
    // errors
    gather_case("G8_err_axis4", DT_FLOAT, 4, din, 4, 1, ind1, iv2, out1, 4);
    int outbad[4] = {1, 2, 2, 2};
    gather_case("G9_err_outshape", DT_FLOAT, 4, din, 1, 1, ind1, iv2, outbad, 4);
    int ind_bad[1] = {1};
    int out1b[4] = {1, 1, 2, 4};
    gather_case("G10_err_indshape", DT_FLOAT, 4, din, 1, 1, ind_bad, iv2, out1b, 4);
}

static void scatter_case(const char *label, int dt, int reduction) {
    void *sub = new_sub(label);
    if (!sub) { printf("[%s] sub=null\n", label); return; }
    int din[4] = {2, 2, 2, 4};
    int ind_dims[2] = {2, 1};
    int upd_dims[4] = {2, 2, 2, 4};
    void *id = mkdesc(din, 4, LAYOUT_NHWC, dt, "s_in");
    void *indd = mkdesc(ind_dims, 2, LAYOUT_LINEAR, DT_INT32, "s_ind");
    void *ud = mkdesc(upd_dims, 4, LAYOUT_NHWC, dt, "s_upd");
    void *od = mkdesc(din, 4, LAYOUT_NHWC, dt, "s_out");
    size_t nin = 32, nupd = 32, nind = 2;
    size_t isz = dtsize(dt);
    std::vector<uint8_t> inb(nin * isz), updb(nupd * isz);
    fill_bytes(inb, dt);
    // distinct update values: +1000 offset pattern
    for (size_t e = 0; e < nupd; e++) {
        if (dt == DT_FLOAT) { float f = 900.0f + (float)e; memcpy(&updb[e * 4], &f, 4); }
        else if (dt == DT_HALF) { uint16_t h = (uint16_t)(0x3c00 + e); memcpy(&updb[e * 2], &h, 2); }
        else updb[e] = (uint8_t)(200 - (int)e);
    }
    int32_t inds[2] = {1, 0};
    buf_t bi, bind, bu, bo;
    size_t alloc = nin * isz + 256;
    if (buf_alloc(g_dev, &bi, nin * isz, "s_in") || buf_alloc(g_dev, &bind, nind * 4, "s_ind") ||
        buf_alloc(g_dev, &bu, nupd * isz, "s_upd") || buf_alloc(g_dev, &bo, alloc, "s_out")) {
        printf("[%s] alloc fail\n", label); A->sub_destroy(sub); return;
    }
    buf_zero(bo, 0xCD);
    buf_write(bi, inb.data(), inb.size());
    buf_write(bind, inds, sizeof inds);
    buf_write(bu, updb.data(), updb.size());
    int rc = A->scatternd(g_xh, sub, id, (void *)bi.va, indd, (void *)bind.va, ud, (void *)bu.va, od, (void *)bo.va, reduction);
    printf("[%s] scatternd(dt=%d reduction=%d) rc=%d\n", label, dt, reduction, rc);
    if (rc == 0) {
        int lr = run_sub(sub, label);
        printf("[%s] launch rc=%d\n", label, lr);
        if (lr == 0) {
            std::vector<uint8_t> out(alloc);
            buf_read(bo, out.data(), alloc);
            bool canary = true;
            for (size_t k = nin * isz; k < alloc; k++) if (out[k] != 0xCD) canary = false;
            // expected: out = in; out[ind[i] (k=1 -> dim0)] = upd[i] (overwrite or add)
            std::vector<uint8_t> ref = inb, refadd = inb;
            size_t slice = 16 * isz;
            for (int i = 0; i < 2; i++) {
                size_t dst = (size_t)inds[i] * slice, src = (size_t)i * slice;
                memcpy(&ref[dst], &updb[src], slice);
                for (size_t e = 0; e < 16; e++) {
                    if (dt == DT_FLOAT) {
                        float a, b; memcpy(&a, &inb[dst + e * 4], 4); memcpy(&b, &updb[src + e * 4], 4);
                        a += b; memcpy(&refadd[dst + e * 4], &a, 4);
                    } else if (dt == DT_HALF) {
                        uint16_t ua, ub; memcpy(&ua, &inb[dst + e * 2], 2); memcpy(&ub, &updb[src + e * 2], 2);
                        float a = h2f(ua) + h2f(ub); uint16_t h = f2h(a); memcpy(&refadd[dst + e * 2], &h, 2);
                    } else {
                        int a = (int8_t)inb[dst + e] + (int8_t)updb[src + e];
                        if (a > 127) a = 127; if (a < -128) a = -128;
                        refadd[dst + e] = (uint8_t)(int8_t)a;
                    }
                }
            }
            size_t m_ow = 0, m_add = 0;
            for (size_t i = 0; i < nin; i++) {
                if (memcmp(&out[i * isz], &ref[i * isz], isz) == 0) m_ow++;
                if (memcmp(&out[i * isz], &refadd[i * isz], isz) == 0) m_add++;
            }
            printf("[%s] match_overwrite=%zu/%zu match_add=%zu/%zu canary_ok=%d\n", label, m_ow, nin, m_add, nin, canary);
            if (m_ow != nin && m_add != nin) {
                printf("[%s] out[0..7]:", label);
                for (int k = 0; k < 8 && (size_t)k < nin * isz; k++) printf(" %02x", out[k]);
                printf(" in:");
                for (int k = 0; k < 8 && (size_t)k < nin * isz; k++) printf(" %02x", inb[k]);
                printf(" upd:");
                for (int k = 0; k < 8 && (size_t)k < nupd * isz; k++) printf(" %02x", updb[k]);
                printf("\n");
            }
        }
    }
    A->destroy_desc(id); A->destroy_desc(indd); A->destroy_desc(ud); A->destroy_desc(od);
    A->sub_destroy(sub);
}

static void test_scatter() {
    printf("\n===== SCATTERND =====\n");
    scatter_case("S0_f32_red0", DT_FLOAT, 0);
    scatter_case("S1_f32_red1", DT_FLOAT, 1);
    scatter_case("S1b_f32_red2", DT_FLOAT, 2);
    scatter_case("S2_f16_red0", DT_HALF, 0);
    scatter_case("S3_i8_red0", DT_INT8, 0);
    scatter_case("S4_u8_red0", DT_UINT8, 0);
}

static void swizzle_case(const char *label, int in_dt, int lut_dt, const int *in_dims,
                         const int *lut_dims, int out_dt) {
    void *sub = new_sub(label);
    if (!sub) { printf("[%s] sub=null\n", label); return; }
    void *id = mkdesc(in_dims, 4, LAYOUT_NHWC, in_dt, "sw_in");
    void *ld = mkdesc(lut_dims, 1, LAYOUT_NHWC, lut_dt, "sw_lut");
    void *od = mkdesc(in_dims, 4, LAYOUT_NHWC, out_dt, "sw_out");
    size_t nin = 1, nlut = (size_t)lut_dims[0];
    for (int i = 0; i < 4; i++) nin *= in_dims[i];
    size_t isz = dtsize(in_dt), osz = dtsize(out_dt), lsz = dtsize(lut_dt);
    std::vector<uint8_t> inb(nin * isz), lutb(nlut * lsz);
    fill_bytes(inb, in_dt);
    for (size_t i = 0; i < nlut; i++) {
        if (lut_dt == DT_INT16) { int16_t v = (int16_t)i; memcpy(&lutb[i * 2], &v, 2); }
        else if (lut_dt == DT_FLOAT) { float f = (float)i; memcpy(&lutb[i * 4], &f, 4); }
        else lutb[i] = (uint8_t)i;
    }
    buf_t bi, bl, bo;
    size_t alloc = nin * (osz > isz ? osz : isz) + 256;
    if (buf_alloc(g_dev, &bi, nin * isz, "sw_in") || buf_alloc(g_dev, &bl, nlut * lsz, "sw_lut") ||
        buf_alloc(g_dev, &bo, alloc, "sw_out")) {
        printf("[%s] alloc fail\n", label); A->sub_destroy(sub); return;
    }
    buf_zero(bo, 0xCD);
    buf_write(bi, inb.data(), inb.size());
    buf_write(bl, lutb.data(), lutb.size());
    int rc = A->swizzle(g_xh, sub, id, (void *)bi.va, ld, (void *)bl.va, od, (void *)bo.va);
    printf("[%s] swizzle(in=%d lut=%d out=%d dims=[%d,%d,%d,%d]) rc=%d\n", label, in_dt, lut_dt,
           out_dt, in_dims[0], in_dims[1], in_dims[2], in_dims[3], rc);
    if (rc == 0) {
        int lr = run_sub(sub, label);
        printf("[%s] launch rc=%d\n", label, lr);
        if (lr == 0) {
            std::vector<uint8_t> out(alloc);
            buf_read(bo, out.data(), alloc);
            bool canary = true;
            for (size_t k = nin * osz; k < alloc; k++) if (out[k] != 0xCD) canary = false;
            size_t match_in = 0;
            for (size_t i = 0; i < nin; i++) if (out[i * osz] == inb[i * isz]) match_in++;
            printf("[%s] match_in=%zu/%zu canary_ok=%d out[0..15]:", label, match_in, nin, canary);
            for (int k = 0; k < 16 && (size_t)k < nin; k++) printf(" %02x", out[k]);
            printf("\n");
        }
    }
    A->destroy_desc(id); A->destroy_desc(ld); A->destroy_desc(od);
    A->sub_destroy(sub);
}

static int swizzle_run_raw(const int *dims, int dt, const uint8_t *inb, size_t nin,
                          const uint8_t *lutb, size_t nlut, std::vector<uint8_t> &out) {
    void *sub = new_sub("swmap");
    if (!sub) return -100;
    void *id = mkdesc(dims, 4, LAYOUT_NHWC, dt, "sw_in");
    int lutd[1] = {(int)nlut};
    void *ld = mkdesc(lutd, 1, LAYOUT_NHWC, DT_INT16, "sw_lut");
    void *od = mkdesc(dims, 4, LAYOUT_NHWC, dt, "sw_out");
    buf_t bi, bl, bo;
    size_t esz = dtsize(dt);
    size_t alloc = nin * esz + 256;
    if (buf_alloc(g_dev, &bi, nin * esz, "sw_in") || buf_alloc(g_dev, &bl, nlut * 2, "sw_lut") ||
        buf_alloc(g_dev, &bo, alloc, "sw_out")) { A->sub_destroy(sub); return -101; }
    buf_zero(bo, 0xCD);
    buf_write(bi, inb, nin * esz);
    buf_write(bl, lutb, nlut * 2);
    int rc = A->swizzle(g_xh, sub, id, (void *)bi.va, ld, (void *)bl.va, od, (void *)bo.va);
    if (rc == 0) rc = run_sub(sub, "swmap");
    if (rc == 0) { out.resize(nin * esz); buf_read(bo, out.data(), out.size()); }
    A->destroy_desc(id); A->destroy_desc(ld); A->destroy_desc(od);
    A->sub_destroy(sub);
    return rc;
}

static void test_swizzle2() {
    printf("\n===== SWIZZLE MAP =====\n");
    int dims[4] = {1, 4, 16, 32};
    size_t nin = 1; for (int i = 0; i < 4; i++) nin *= dims[i];
    std::vector<uint8_t> lut_id(4096 * 2), lut_zero(4096 * 2, 0), lut_big(4096 * 2);
    for (int i = 0; i < 4096; i++) {
        int16_t v = (int16_t)i; memcpy(&lut_id[i * 2], &v, 2);
        int16_t v2 = (int16_t)((i * 3 + 7) & 0xfff); memcpy(&lut_big[i * 2], &v2, 2);
    }
    std::vector<uint8_t> in1(nin), in2(nin), in3(nin), o1, o2, o3, oz, ob;
    for (size_t i = 0; i < nin; i++) { in1[i] = (uint8_t)(i & 0xff); in2[i] = (uint8_t)(i >> 8);
        in3[i] = (uint8_t)((i * 37 + 11) & 0xff); }
    int rc1 = swizzle_run_raw(dims, DT_UINT8, in1.data(), nin, lut_id.data(), 4096, o1);
    int rc2 = swizzle_run_raw(dims, DT_UINT8, in2.data(), nin, lut_id.data(), 4096, o2);
    int rc3 = swizzle_run_raw(dims, DT_UINT8, in3.data(), nin, lut_id.data(), 4096, o3);
    int rcz = swizzle_run_raw(dims, DT_UINT8, in1.data(), nin, lut_zero.data(), 4096, oz);
    int rcb = swizzle_run_raw(dims, DT_UINT8, in1.data(), nin, lut_big.data(), 4096, ob);
    printf("[swmap] rc=%d,%d,%d,%d,%d\n", rc1, rc2, rc3, rcz, rcb);
    if (rc1 || rc2 || rc3) return;
    int diff_lut0 = 0, diff_lutbig = 0, perm_ok = 0;
    for (size_t i = 0; i < nin; i++) {
        if (rcz == 0 && o1[i] != oz[i]) diff_lut0++;
        if (rcb == 0 && o1[i] != ob[i]) diff_lutbig++;
        int f = o1[i] | (o2[i] << 8);
        if (f < (int)nin && o3[i] == in3[f]) perm_ok++;
    }
    printf("[swmap] diff_lutzero=%d diff_lutbig=%d perm_ok=%d/%zu\n", diff_lut0, diff_lutbig, perm_ok, nin);
    // sum & dump mapping f(i)=src index (low byte from in1, high for i>=... in2 gives bit9.. only for f>=256: o2[i] is uint8 so f = o1 + 256*o2)
    int idm = 0;
    for (size_t i = 0; i < nin; i++) {
        int f = o1[i] | (o2[i] << 8);
        if (f == (int)i) idm++;
        if (i < 64) printf("[swmap] f(%zu)=%d\n", i, f);
    }
    printf("[swmap] identity_count=%d/%zu\n", idm, nin);
    fflush(stdout);
    printf("[swmap] MAP");
    for (size_t i = 0; i < nin; i++) printf(" %d", o1[i] | (o2[i] << 8));
    printf("\n");
    if (rcz == 0) { printf("[swmap] ZMAP");
        for (size_t i = 0; i < nin; i++) printf(" %d", oz[i]); printf("\n"); }
    if (rcb == 0) { printf("[swmap] BMAP");
        for (size_t i = 0; i < nin; i++) printf(" %d", ob[i]); printf("\n"); }
}

static void test_swizzle3(int H, int W, int C) {
    printf("\n===== SWIZZLE3 H=%d W=%d C=%d =====\n", H, W, C);
    int dims[4] = {1, H, W, C};
    size_t nin = (size_t)H * W * C;
    std::vector<uint8_t> lut_id(4096 * 2);
    for (int i = 0; i < 4096; i++) { int16_t v = (int16_t)i; memcpy(&lut_id[i * 2], &v, 2); }
    std::vector<uint8_t> in1(nin), in2(nin), o1, o2;
    for (size_t i = 0; i < nin; i++) { in1[i] = (uint8_t)(i & 0xff); in2[i] = (uint8_t)(i >> 8); }
    int rc1 = swizzle_run_raw(dims, DT_UINT8, in1.data(), nin, lut_id.data(), 4096, o1);
    int rc2 = swizzle_run_raw(dims, DT_UINT8, in2.data(), nin, lut_id.data(), 4096, o2);
    printf("[sw3] rc=%d,%d n=%zu\n", rc1, rc2, nin);
    if (rc1 || rc2) return;
    int idm = 0, hi_ok = 0;
    for (size_t i = 0; i < nin; i++) {
        int f = o1[i] | (o2[i] << 8);
        if (f == (int)i) idm++;
        if (o2[i] == (uint8_t)(i >> 8)) hi_ok++;
        if (i < 40) printf("[sw3] f(%zu)=%d (o1=%d o2=%d)\n", i, f, o1[i], o2[i]);
    }
    printf("[sw3] identity=%d/%zu hi_ok=%d\n", idm, nin, hi_ok);
    // print map compactly: f(i) for i in [0,min(nin,4096)) in one line
    printf("[sw3] MAP");
    for (size_t i = 0; i < nin && i < 4096; i++) printf(" %d", o1[i] | (o2[i] << 8));
    printf("\n");
}

static int swizzle_run_layout(const int *dims, int dt, int in_layout, int out_layout,
                              const uint8_t *inb, size_t nin, const uint8_t *lutb,
                              size_t nlut, std::vector<uint8_t> &out) {
    void *sub = new_sub("swlay");
    if (!sub) return -100;
    void *id = mkdesc(dims, 4, in_layout, dt, "sw_in");
    int lutd[1] = {(int)nlut};
    void *ld = mkdesc(lutd, 1, LAYOUT_LINEAR, DT_INT16, "sw_lut");
    void *od = mkdesc(dims, 4, out_layout, dt, "sw_out");
    buf_t bi, bl, bo;
    size_t esz = dtsize(dt);
    size_t alloc = nin * esz + 256;
    if (buf_alloc(g_dev, &bi, nin * esz, "sw_in") || buf_alloc(g_dev, &bl, nlut * 2, "sw_lut") ||
        buf_alloc(g_dev, &bo, alloc, "sw_out")) { A->sub_destroy(sub); return -101; }
    buf_zero(bo, 0xCD);
    buf_write(bi, inb, nin * esz);
    buf_write(bl, lutb, nlut * 2);
    int rc = A->swizzle(g_xh, sub, id, (void *)bi.va, ld, (void *)bl.va, od, (void *)bo.va);
    if (rc == 0) rc = run_sub(sub, "swlay");
    if (rc == 0) { out.resize(nin * esz); buf_read(bo, out.data(), out.size()); }
    A->destroy_desc(id); A->destroy_desc(ld); A->destroy_desc(od);
    A->sub_destroy(sub);
    return rc;
}

static void test_swizzle4() {
    int dims[4] = {1, 4, 16, 32};
    size_t nin = 2048;
    std::vector<uint8_t> lut_id(4096 * 2);
    for (int i = 0; i < 4096; i++) { int16_t v = (int16_t)i; memcpy(&lut_id[i * 2], &v, 2); }
    std::vector<uint8_t> in1(nin), in2(nin), o1, o2;
    for (size_t i = 0; i < nin; i++) { in1[i] = (uint8_t)(i & 0xff); in2[i] = (uint8_t)(i >> 8); }
    for (int swz = 0; swz <= 1; swz++) {
        int rl = swz ? 4 : 0;
        int rc1 = swizzle_run_layout(dims, DT_UINT8, rl, 0, in1.data(), nin, lut_id.data(), 4096, o1);
        int rc2 = swizzle_run_layout(dims, DT_UINT8, rl, 0, in2.data(), nin, lut_id.data(), 4096, o2);
        printf("[sw4] in_layout=%d rc=%d,%d\n", rl, rc1, rc2);
        if (rc1 || rc2) continue;
        int idm = 0, ok = 0;
        std::vector<int> f(nin);
        for (size_t i = 0; i < nin; i++) {
            f[i] = o1[i] | (o2[i] << 8);
            if (f[i] == (int)i) idm++;
            if (f[i] < (int)nin) ok++;
        }
        printf("[sw4] in_layout=%d identity=%d inrange=%d sample:", rl, idm, ok);
        for (int i = 0; i < 16; i++) printf(" %d", f[i]);
        printf(" ... @512:");
        for (int i = 512; i < 528; i++) printf(" %d", f[i]);
        printf("\n");
        printf("[sw4] MAP in_layout=%d", rl);
        for (size_t i = 0; i < nin; i++) printf(" %d", f[i]);
        printf("\n");
    }
}

static void test_swizzle() {
    printf("\n===== SWIZZLE =====\n");
    int dims[4] = {1, 4, 16, 32};
    int lutd[1] = {4096};
    swizzle_case("W1_i8_lut16", DT_INT8, DT_INT16, dims, lutd, DT_INT8);
    swizzle_case("W2_u8_lut16", DT_UINT8, DT_INT16, dims, lutd, DT_UINT8);
    swizzle_case("W3_f32_lut16_err", DT_FLOAT, DT_INT16, dims, lutd, DT_FLOAT);
    int dims_small[4] = {1, 4, 16, 16};
    swizzle_case("W4_i8_C16_err", DT_INT8, DT_INT16, dims_small, lutd, DT_INT8);
    int lut_bad[1] = {2048};
    swizzle_case("W5_i8_lut2048_err", DT_INT8, DT_INT16, dims, lut_bad, DT_INT8);
    swizzle_case("W6_i8_lut_f32_err", DT_INT8, DT_FLOAT, dims, lutd, DT_INT8);
    int dims2[4] = {1, 16, 16, 32};
    swizzle_case("W7_i8_H16W16", DT_INT8, DT_INT16, dims2, lutd, DT_INT8);
}

// ===========================================================================
// main
// ===========================================================================
int main(int argc, char **argv) {
    install_segv();
    setvbuf(stdout, nullptr, _IONBF, 0);
    setvbuf(stdout, nullptr, _IONBF, 0);
    setvbuf(stderr, nullptr, _IONBF, 0);
    const char *which = argc > 1 ? argv[1] : "all";
    printf("xnnl_ops_probe2: test=%s t0=%.1fms\n", which, now_ms());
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

    bool all = !strcmp(which, "all");
    if (all || !strcmp(which, "act")) test_act();
    if (!strcmp(which, "actscan")) test_actscan();
    if (all || !strcmp(which, "quant")) test_quant();
    if (all || !strcmp(which, "transpose")) test_transpose();
    if (all || !strcmp(which, "concat")) test_concat();
    if (all || !strcmp(which, "pad")) test_pad();
    if (all || !strcmp(which, "gather")) test_gather();
    if (all || !strcmp(which, "scatter")) test_scatter();
    if (all || !strcmp(which, "swizzle")) test_swizzle();
    if (!strcmp(which, "swizzle2")) test_swizzle2();
    if (!strcmp(which, "swizzle3")) { test_swizzle3(16, 16, 32); test_swizzle3(16, 16, 64); test_swizzle3(4, 64, 32); }
    if (!strcmp(which, "swizzle4")) test_swizzle4();
    printf("xnnl_ops_probe2: done t=%.1fms\n", now_ms());
    return 0;
}
