// xnnl_matmul_add_probe.cpp - O3 NPU INT8 matmul (+ ew epilogue) probe/replacement bench.
//
// Follow-up to xnnl_matmul_probe.cpp (task matmul-add, 2026-12-16).
// Goals (lead m01993):
//   A) INT8 identity matmul (M=522240,K=N=32; M=261120,K=N=64), out INT8, no ew op:
//      accuracy + timing; check M dimension limit (M<=32768 in ParamCheck) -> chunked subgraph.
//   B) ewOp=4 (MAX) / 3 (MIN) with HALF ew: verify out_i8 = clamp_i8(RNE(max/min(acc, ew)));
//      test relu via ew=0; test ewScale/ewBias/xScale/cScale modes of eplDesc.
//   C) ewDesc dtype=INT8 acceptance + semantics (ewOp=5 ADD / 4 MAX); two-node chain
//      r=matmul(f1,W=2I,ew=x0 i8), out=matmul(r,I,ew=d2s i8).
//   D) If A/B work: chunked replacement workloads timing (relu 3x, add 2x, both).
//
// Static ABI (libxnnl 0x5d386c, see notes/xnnl-matmul-add.md):
//   int xnnlMatmulCreateGraph(handle, subgraph, inDesc, inPtr, wDesc, wPtr,
//                             ewDataDesc, ewDataPtr, gwDesc, gwPtr,
//                             outDesc, outPtr, eplDesc, bool transposedW, uint32_t flag);
//   - passing ewDataDesc=ewDataPtr=NULL causes midaStreamSynchronize FWTimeout (rc=10)!
//     Always pass a dummy HALF ew tensor even when eplDesc=NULL.
//   - eplDesc fields: +0x00 act1Op, +0x04 act2Op, +0x08 ewOp, +0x0c xScaleMode,
//     +0x10 xBiasMode, +0x14 ewScaleMode, +0x18 ewBiasMode, +0x1c actScaleMode,
//     +0x20 cScaleMode, +0x24 cBiasMode.
//     xnnlSetEpilogueDescriptor(ep, xScaleMode, xBiasMode, act1Op, ewOp,
//                               ewScaleMode, ewBiasMode, actScaleMode, act2Op,
//                               cScaleMode, cBiasMode);
//   - ParamCheck: M,K,N <= 32768; in/out/ew rank4 NHWC; ew rank==out rank and shape[2]==out shape[2].
//   - Multi-node subgraphs allow chunking M across nodes to cover M=522240.
//
// Frequency: /sys/class/devfreq/npu_freq/{cur_freq,governor,max_freq}
//   ./xnnl_matmul_add_probe --setfreq perf1530 | ps440 | restore | show
//   (restore returns governor=npu_freq_qos, max=1530000000, cur=440MHz)
//
// Build:
//   tools/android-ndk-r27c/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android35-clang++ \
//     -std=c++17 -O2 -fPIE -pie -Wl,--dynamic-linker=/system/bin/linker64 \
//     -Wl,--allow-shlib-undefined -Wl,-rpath,/vendor/lib64:/system/lib64 -ldl \
//     tools/npu/src/xnnl_matmul_add_probe.cpp -o tools/npu/out/xnnl_matmul_add_probe
// Run on tablet (outer timeout 30):
//   LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu/lib:/vendor/lib64:/system/lib64 \
//     timeout 30 /data/local/tmp/fsr4_npu/matmul/xnnl_matmul_add_probe a1
// Modes:
//   a1 a2 a0 | b bmin bmodes | c_add c_max c_chain | d1 d2 d3 | basic | setfreq
// Env knobs:
//   MM_ITERS(5) MM_CU(1) MM_PERF(0) MM_FW_TIMEOUT(10000) MM_CHUNK(32640) MM_L2B(0)
//   MM_M MM_K MM_N MM_EWOP MM_VERBOSE MM_PREFILL

#include <dlfcn.h>
#include <errno.h>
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
};

static api_t *A;
static void *g_dev, *g_xh, *g_stream;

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

static long long read_ll(const char *path, long long def = -1) {
    FILE *f = fopen(path, "r");
    if (!f) return def;
    long long v = def;
    if (fscanf(f, "%lld", &v) != 1) v = def;
    fclose(f);
    return v;
}

static std::string read_str(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) return "";
    char buf[256] = {0};
    if (!fgets(buf, sizeof buf, f)) buf[0] = 0;
    fclose(f);
    std::string s(buf);
    while (!s.empty() && (s.back() == '\n' || s.back() == ' ' || s.back() == '\r')) s.pop_back();
    return s;
}

static int write_str(const char *path, const char *val) {
    FILE *f = fopen(path, "w");
    if (!f) { printf("  write %s failed: %s\n", path, strerror(errno)); return -1; }
    fputs(val, f);
    fputc('\n', f);
    fclose(f);
    return 0;
}

static long long npu_cur_hz() { return read_ll("/sys/class/devfreq/npu_freq/cur_freq", -1); }

static void print_freq(const char *tag, const char *name) {
    long long cur = npu_cur_hz();
    long long mx = read_ll("/sys/class/devfreq/npu_freq/max_freq", -1);
    long long mn = read_ll("/sys/class/devfreq/npu_freq/min_freq", -1);
    std::string gov = read_str("/sys/class/devfreq/npu_freq/governor");
    printf("  [freq %s %s] cur=%lld (%.0fMHz) gov=%s max=%lld min=%lld\n",
           tag, name, cur, cur >= 0 ? cur / 1000.0 : -1.0, gov.c_str(), mx, mn);
}

static void cmd_setfreq(const char *what) {
    printf("--setfreq %s: before:\n", what);
    print_freq("before", what);
    std::string avail = read_str("/sys/class/devfreq/npu_freq/available_frequencies");
    if (!avail.empty()) printf("  available_frequencies=%s\n", avail.c_str());
    printf("  governors=%s\n", read_str("/sys/class/devfreq/npu_freq/available_governors").c_str());
    if (!strcmp(what, "perf1530") || !strcmp(what, "performance")) {
        write_str("/sys/class/devfreq/npu_freq/max_freq", "1530000000");
        write_str("/sys/class/devfreq/npu_freq/governor", "performance");
    } else if (!strcmp(what, "ps440") || !strcmp(what, "powersave") || !strcmp(what, "440")) {
        // lead口径: performance=1530, powersave=440. Try governor=powersave first,
        // fall back to performance + max_freq=440MHz if cur didn't drop.
        write_str("/sys/class/devfreq/npu_freq/governor", "powersave");
        usleep(150000);
        long long cur = npu_cur_hz();
        if (cur > 600000000) {
            write_str("/sys/class/devfreq/npu_freq/max_freq", "440000000");
            write_str("/sys/class/devfreq/npu_freq/governor", "performance");
        }
    } else if (!strcmp(what, "restore") || !strcmp(what, "qos")) {
        write_str("/sys/class/devfreq/npu_freq/max_freq", "1530000000");
        write_str("/sys/class/devfreq/npu_freq/governor", "npu_freq_qos");
        usleep(100000);
        long long cur = npu_cur_hz();
        if (cur > 600000000) {
            // documented trick (notes/o3-npu-perf-profile.md): drop cur back to 440
            write_str("/sys/class/devfreq/npu_freq/max_freq", "440000000");
            usleep(80000);
            write_str("/sys/class/devfreq/npu_freq/max_freq", "1530000000");
        }
    } else if (!strcmp(what, "show")) {
        // nothing
    } else {
        printf("  unknown setfreq arg '%s'\n", what);
    }
    usleep(150000);
    printf("--setfreq %s: after:\n", what);
    print_freq("after", what);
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
    b->bytes = want;
    if (!b->cpu || b->va == 0) {
        fprintf(stderr, "alloc %s: bad cpu/va\n", name);
        return -1;
    }
    // Clean alloc rule: cache_start+cache_end right after alloc (prevents dirty zero rows).
    if (A->mem_cache_start) A->mem_cache_start(b->mem);
    if (A->mem_cache_end) A->mem_cache_end(b->mem);
    return 0;
}

static void buf_free(buf_t &b) {
    if (b.mem && A->mem_free) A->mem_free(b.mem);
    b.mem = nullptr; b.cpu = nullptr; b.va = 0; b.bytes = 0;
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
    if (rc != 0 || !d) { printf("  create_desc(%s) -> %d\n", name, rc); return nullptr; }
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
    uint16_t u; memcpy(&u, &h, 2); return u;
}
static float h2f(uint16_t u) {
    _Float16 h; memcpy(&h, &u, 2); return (float)h;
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

static int8_t clamp_i8(double v) {
    double rr = std::rint(v);
    if (rr > 127.0) rr = 127.0;
    if (rr < -128.0) rr = -128.0;
    return (int8_t)rr;
}

static uint64_t fnv1a(const uint8_t *p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

static const char *DT_NAME(int dt) {
    switch (dt) {
    case DT_HALF: return "HALF";
    case DT_INT8: return "INT8";
    case DT_UINT8: return "UINT8";
    default: return "?";
    }
}

struct epl_modes {
    int xs = 0, xb = 0, act1 = 0, ewop = 0, ews = 0, ewb = 0, acts = 0, act2 = 0, cs = 0, cb = 0;
};

struct big_op {
    std::string name;
    int M = 64, K = 64, N = 64;
    int dt_in = DT_INT8, dt_w = DT_INT8, dt_out = DT_INT8, dt_ew = DT_HALF;
    bool tw = false;
    bool use_epl = false;
    epl_modes modes;
    int ew_pattern = 0; // 0 zeros, 1 -100, 2 127, 3 mixed half table, 4 small ints, 5 int8 cycle
    int w_mode = 0;     // 0 identity(I), 1 identity*2 (2I)
    int fill_in = 0;    // 0 full int8 range, 1 small [-8..8]
    // host data prepared by probe
    std::vector<uint8_t> in_b, w_b, ew_b;
    std::vector<uint8_t> ref; // int8 expected output (M*N)
};

static const double g_mixed_half[20] = {
    -200.0, -128.0, -100.0, -3.5, -1.5, -0.5, 0.0, 0.5, 1.5, 2.5,
    3.5, 42.0, 126.5, 127.0, 127.5, 200.0, -0.25, 0.25, 1.0, -1.0
};

static void prepare_big_op(big_op &o) {
    size_t in_sz = (size_t)o.M * o.K * dtsize(o.dt_in);
    size_t w_sz = (size_t)o.K * o.N * dtsize(o.dt_w);
    size_t ew_sz = (size_t)o.M * o.N * dtsize(o.dt_ew);
    o.in_b.assign(in_sz, 0);
    o.w_b.assign(w_sz, 0);
    o.ew_b.assign(ew_sz, 0);
    o.ref.assign((size_t)o.M * o.N, 0);
    for (int r = 0; r < o.M; r++) {
        for (int k = 0; k < o.K; k++) {
            int v;
            if (o.fill_in == 1) v = ((r * 7 + k * 13) % 17) - 8;
            else v = (int)(((r * 37 + k * 53 + 11) & 0xFF) - 128);
            put_real(&o.in_b[((size_t)r * o.K + k) * dtsize(o.dt_in)], o.dt_in, (double)v);
        }
    }
    // weight: identity (or 2I) int8, tw=false: desc [1,1,K,N], flat [k][n]
    for (int k = 0; k < o.K; k++) {
        for (int n = 0; n < o.N; n++) {
            double v = 0.0;
            if (k == n) v = (o.w_mode == 1) ? 2.0 : 1.0;
            size_t idx = o.tw ? ((size_t)n * o.K + k) : ((size_t)k * o.N + n);
            put_real(&o.w_b[idx * dtsize(o.dt_w)], o.dt_w, v);
        }
    }
    for (int r = 0; r < o.M; r++) {
        for (int n = 0; n < o.N; n++) {
            size_t idx = (size_t)r * o.N + n;
            double e = 0.0;
            if (o.dt_ew == DT_INT8) {
                int v = (int)(((idx * 37 + 11) & 0xFF) - 128);
                put_real(&o.ew_b[idx * dtsize(o.dt_ew)], o.dt_ew, (double)v);
            } else {
                switch (o.ew_pattern) {
                case 0: e = 0.0; break;
                case 1: e = -100.0; break;
                case 2: e = 127.0; break;
                case 3: e = g_mixed_half[idx % 20]; break;
                case 4: e = (double)(((idx * 7 + 3) % 17) - 8); break;
                default: e = 0.0; break;
                }
                put_real(&o.ew_b[idx * dtsize(o.dt_ew)], o.dt_ew, e);
            }
        }
    }
    // reference for identity-weight (K==N, W=I or 2I)
    for (int r = 0; r < o.M; r++) {
        for (int n = 0; n < o.N; n++) {
            size_t idx = (size_t)r * o.N + n;
            double acc = get_real(&o.in_b[((size_t)r * o.K + n) * dtsize(o.dt_in)], o.dt_in);
            if (o.K == o.N && o.w_mode == 1) acc *= 2.0;
            if (o.use_epl) {
                double e = get_real(&o.ew_b[idx * dtsize(o.dt_ew)], o.dt_ew);
                switch (o.modes.ewop) {
                case 1: break; // CAST: no-op here
                case 2: acc = acc * e; break;
                case 3: acc = std::min(acc, e); break;
                case 4: acc = std::max(acc, e); break;
                case 5: acc = acc + e; break;
                case 6: acc = acc - e; break;
                default: break;
                }
            }
            if (o.dt_out == DT_INT8) o.ref[idx] = (uint8_t)clamp_i8(acc);
            else o.ref[idx] = (uint8_t)llround(acc);
        }
    }
}

struct built_op {
    big_op *spec = nullptr;
    buf_t in{}, w{}, out{}, ew{};
    void *epl = nullptr;
};

// Build + run + verify a group of independent ops (chunked over M).
// All ops must have dt_out=INT8 and K==N (identity/2I weight reference).
static int run_big_group(const char *label, std::vector<big_op> &ops, int chunk_rows, int iters,
                         uint32_t cu, uint32_t perf) {
    print_freq("before", label);
    printf("== [%s] ops=%zu chunk_rows=%d iters=%d cu=%u perf=%u\n",
           label, ops.size(), chunk_rows, iters, cu, perf);
    void *sub = new_sub(label);
    if (!sub) return -1;
    std::vector<void *> all_descs;
    std::vector<built_op> built;
    built.reserve(ops.size());
    void *exec = nullptr;
    int ret = -1;
    auto cleanup = [&]() {
        if (exec && A->sub_exec_destroy) A->sub_exec_destroy(exec);
        for (auto &b : built) {
            if (b.epl && A->destroy_epl_desc) A->destroy_epl_desc(b.epl);
            buf_free(b.in); buf_free(b.w); buf_free(b.out); buf_free(b.ew);
        }
        for (void *d : all_descs) if (d && A->destroy_desc) A->destroy_desc(d);
        if (A->sub_destroy) A->sub_destroy(sub);
    };

    double tc_total = 0.0;
    for (size_t oi = 0; oi < ops.size(); oi++) {
        big_op &o = ops[oi];
        if (o.K != o.N) { printf("  op[%zu] K!=N (%d!=%d) unsupported by identity ref\n", oi, o.K, o.N); cleanup(); return -1; }
        if (o.dt_out != DT_INT8) { printf("  op[%zu] dt_out!=INT8 unsupported\n", oi); cleanup(); return -1; }
        if (!o.tw && o.dt_in != DT_INT8) { /* accept HALF too in ref via get_real */ }
        prepare_big_op(o);
        built.emplace_back();
        built_op &bo = built.back();
        bo.spec = &o;
        if (buf_alloc(g_dev, &bo.in, (uint64_t)o.in_b.size(), "in") != 0) { cleanup(); return -1; }
        if (buf_alloc(g_dev, &bo.w, (uint64_t)o.w_b.size(), "w") != 0) { cleanup(); return -1; }
        if (buf_alloc(g_dev, &bo.out, (uint64_t)o.M * o.N, "out") != 0) { cleanup(); return -1; }
        if (buf_alloc(g_dev, &bo.ew, (uint64_t)o.ew_b.size(), "ew") != 0) { cleanup(); return -1; }
        buf_write(bo.in, o.in_b.data(), o.in_b.size());
        buf_write(bo.w, o.w_b.data(), o.w_b.size());
        buf_write(bo.ew, o.ew_b.data(), o.ew_b.size());
        buf_fill(bo.out, 0xCD);

        int wdims[4] = {1, 1, o.tw ? o.N : o.K, o.tw ? o.K : o.N};
        void *wd = mkdesc(wdims, 4, LAYOUT_NHWC, o.dt_w, "mm_w");
        all_descs.push_back(wd);
        if (!wd) { cleanup(); return -1; }
        if (o.use_epl) {
            void *epl = nullptr;
            int rc = A->create_epl_desc(&epl);
            if (rc != 0 || !epl) { printf("  op[%zu] create_epl_desc rc=%d\n", oi, rc); cleanup(); return -1; }
            const epl_modes &m = o.modes;
            rc = A->set_epl_desc(epl, m.xs, m.xb, m.act1, m.ewop, m.ews, m.ewb, m.acts, m.act2, m.cs, m.cb);
            if (rc != 0) printf("  op[%zu] set_epl_desc rc=%d\n", oi, rc);
            bo.epl = epl;
        }
        int nchunks = 0;
        double tc0 = now_ms();
        double tc_op = 0.0;
        for (int r0 = 0; r0 < o.M; r0 += chunk_rows) {
            int mc = std::min(chunk_rows, o.M - r0);
            int indims[4] = {1, 1, mc, o.K};
            int outdims[4] = {1, 1, mc, o.N};
            int ewdims[4] = {1, 1, mc, o.N};
            void *id = mkdesc(indims, 4, LAYOUT_NHWC, o.dt_in, "mm_in");
            void *od = mkdesc(outdims, 4, LAYOUT_NHWC, o.dt_out, "mm_out");
            void *ed = mkdesc(ewdims, 4, LAYOUT_NHWC, o.dt_ew, "mm_ew");
            all_descs.push_back(id); all_descs.push_back(od); all_descs.push_back(ed);
            if (!id || !od || !ed) { cleanup(); return -1; }
            uint64_t inptr = bo.in.va + (uint64_t)r0 * o.K * dtsize(o.dt_in);
            uint64_t outptr = bo.out.va + (uint64_t)r0 * o.N * dtsize(o.dt_out);
            uint64_t ewptr = bo.ew.va + (uint64_t)r0 * o.N * dtsize(o.dt_ew);
            int rc = A->mm_create(g_xh, sub, id, (const void *)inptr, wd, (const void *)bo.w.va,
                                  ed, (const void *)ewptr, nullptr, nullptr, od, (void *)outptr,
                                  bo.epl, o.tw, (uint32_t)env_int("MM_FLAG", 0));
            if (rc != 0) {
                printf("  [%s] op[%zu] chunk r0=%d mc=%d xnnlMatmulCreateGraph -> rc=%d (%.3f ms)\n",
                       label, oi, r0, mc, rc, now_ms() - tc0);
                cleanup();
                return -1;
            }
            nchunks++;
        }
        tc_op = now_ms() - tc0;
        tc_total += tc_op;
        printf("  built op[%zu] '%s' M=%d K=%d N=%d dt(in=%s w=%s out=%s ew=%s) nodes=%d epl=%s ewop=%d modes=(xs%d xb%d ews%d ewb%d cs%d cb%d) create=%.3fms\n",
               oi, o.name.c_str(), o.M, o.K, o.N, DT_NAME(o.dt_in), DT_NAME(o.dt_w),
               DT_NAME(o.dt_out), DT_NAME(o.dt_ew), nchunks, o.use_epl ? "y" : "n", o.modes.ewop,
               o.modes.xs, o.modes.xb, o.modes.ews, o.modes.ewb, o.modes.cs, o.modes.cb,
               tc_op);
    }
    printf("  total xnnlMatmulCreateGraph time: %.3f ms\n", tc_total);

    midaSubgraphExecParams ep;
    memset(&ep, 0, sizeof ep);
    ep.l2bSize = (uint32_t)env_int("MM_L2B", 0);
    ep.vaSize = (uint32_t)env_int("MM_VA", 0);
    ep.regFenceFlag = (uint32_t)env_int("MM_FENCE", 0);
    double ti0 = now_ms();
    int inst_rc = A->sub_instantiate(&exec, sub, &ep);
    double ti = now_ms() - ti0;
    printf("  midaSubgraphInstantiate -> rc=%d exec=%p (%.3f ms)\n", inst_rc, exec, ti);
    if (inst_rc != 0 || !exec) { cleanup(); return -1; }

    midaLaunchConfig lc;
    memset(&lc, 0, sizeof lc);
    lc.cu_num = cu;
    lc.performance_level = perf;
    lc.ddr_ratio = 1.0f;
    lc.fw_timeout = (uint32_t)env_int("MM_FW_TIMEOUT", 10000);
    lc.name = "mmaddprobe";

    // warm-up (also measures freq point)
    print_freq("warm", label);
    double w0 = now_ms();
    int lr = A->stream_launch(exec, &lc, g_stream);
    double w1 = now_ms();
    int sr = (lr == 0) ? A->stream_sync(g_stream) : -999;
    double w2 = now_ms();
    printf("  warmup: launch_rc=%d sync_rc=%d launch=%.3fms sync=%.3fms total=%.3fms\n",
           lr, sr, w1 - w0, w2 - w1, w2 - w0);
    if (lr != 0 || sr != 0) { cleanup(); return -1; }

    double sum_t = 0.0, min_t = 1e18, max_t = 0.0;
    double sum_l = 0.0, sum_s = 0.0;
    int bad = 0;
    for (int it = 0; it < iters; it++) {
        long long fkhz = npu_cur_hz();
        double t0 = now_ms();
        int lrc = A->stream_launch(exec, &lc, g_stream);
        double t1 = now_ms();
        int src = (lrc == 0) ? A->stream_sync(g_stream) : -999;
        double t2 = now_ms();
        double tl = t1 - t0, ts = t2 - t1, tt = t2 - t0;
        printf("  iter %d: lr=%d sr=%d launch=%.3fms sync=%.3fms total=%.3fms freq=%.0fMHz\n",
               it, lrc, src, tl, ts, tt, fkhz >= 0 ? fkhz / 1000.0 : -1.0);
        if (lrc || src) bad++;
        sum_t += tt; sum_l += tl; sum_s += ts;
        if (tt < min_t) min_t = tt;
        if (tt > max_t) max_t = tt;
    }
    if (iters > 0) {
        printf("  TIMING [%s] iters=%d launch_avg=%.3fms sync_avg=%.3fms total_avg=%.3fms total_min=%.3fms total_max=%.3fms bad=%d\n",
               label, iters, sum_l / iters, sum_s / iters, sum_t / iters, min_t, max_t, bad);
    }

    // ---- verify outputs ----
    int verify_bad = 0;
    for (size_t oi = 0; oi < built.size(); oi++) {
        built_op &bo = built[oi];
        big_op &o = *bo.spec;
        std::vector<uint8_t> ob((size_t)o.M * o.N);
        buf_read(bo.out, ob.data(), ob.size());
        size_t mismatch = 0, first_idx = (size_t)-1;
        int first_exp = 0, first_got = 0;
        int mn = 127, mx = -128;
        size_t zeros = 0, neg = 0, pos = 0;
        for (size_t i = 0; i < ob.size(); i++) {
            int got = (int)(int8_t)ob[i];
            int exp = (int)(int8_t)o.ref[i];
            if (got != exp) {
                if (mismatch == 0) { first_idx = i; first_exp = exp; first_got = got; }
                mismatch++;
            }
            if (got < mn) mn = got;
            if (got > mx) mx = got;
            if (got == 0) zeros++;
            if (got < 0) neg++;
            if (got > 0) pos++;
        }
        uint64_t h = fnv1a(ob.data(), ob.size());
        printf("  VERIFY op[%zu] '%s': match=%zu/%zu mismatch=%zu out[min=%d max=%d zeros=%zu neg=%zu pos=%zu] hash=0x%016llx\n",
               oi, o.name.c_str(), ob.size() - mismatch, ob.size(), mismatch, mn, mx, zeros, neg, pos,
               (unsigned long long)h);
        if (mismatch) {
            verify_bad++;
            printf("    first mismatch idx=%zu (r=%zu c=%zu): exp=%d got=%d\n",
                   first_idx, first_idx / o.N, first_idx % o.N, first_exp, first_got);
            printf("    samples row0[0..7]: ");
            for (int n = 0; n < 8 && n < o.N; n++) {
                size_t ii = (size_t)n;
                printf("[exp %d got %d] ", (int)(int8_t)o.ref[ii], (int)(int8_t)ob[ii]);
            }
            printf("\n");
            // print a few more mismatches around first
            int shown = 0;
            for (size_t i = first_idx; i < ob.size() && shown < 8; i++) {
                if ((uint8_t)ob[i] != o.ref[i]) {
                    printf("      mismatch idx=%zu (r=%zu c=%zu) exp=%d got=%d\n",
                           i, i / o.N, i % o.N, (int)(int8_t)o.ref[i], (int)(int8_t)ob[i]);
                    shown++;
                }
            }
        }
    }
    ret = (verify_bad == 0 && bad == 0) ? 0 : 1;
    cleanup();
    print_freq("after", label);
    return ret;
}

// Single-node giant-M ParamCheck limit check (A: M=522240/261120 single node expected rc=2).
static int run_giant_single_attempt(const char *label, int M, int K, int N) {
    printf("== [%s] single-node giant attempt M=%d K=%d N=%d dt=INT8 out=INT8 epl=null (dummy HALF ew)\n",
           label, M, K, N);
    void *sub = new_sub(label);
    if (!sub) return -1;
    buf_t bi{}, bw{}, bo{}, be{};
    void *id = nullptr, *wd = nullptr, *od = nullptr, *ed = nullptr;
    int ret = -1;
    auto cleanup = [&]() {
        buf_free(bi); buf_free(bw); buf_free(bo); buf_free(be);
        if (id) A->destroy_desc(id);
        if (wd) A->destroy_desc(wd);
        if (od) A->destroy_desc(od);
        if (ed) A->destroy_desc(ed);
        A->sub_destroy(sub);
    };
    size_t in_sz = (size_t)M * K, w_sz = (size_t)K * N, out_sz = (size_t)M * N, ew_sz = (size_t)M * N * 2;
    if (buf_alloc(g_dev, &bi, in_sz, "gi_in") != 0) { cleanup(); return -1; }
    if (buf_alloc(g_dev, &bw, w_sz, "gi_w") != 0) { cleanup(); return -1; }
    if (buf_alloc(g_dev, &bo, out_sz, "gi_out") != 0) { cleanup(); return -1; }
    if (buf_alloc(g_dev, &be, ew_sz, "gi_ew") != 0) { cleanup(); return -1; }
    // no need to fill in/out for the ParamCheck test; zero the tiny weight, ew
    buf_fill(bw, 0); buf_fill(be, 0);
    int indims[4] = {1, 1, M, K}, wdims[4] = {1, 1, K, N}, outdims[4] = {1, 1, M, N};
    id = mkdesc(indims, 4, LAYOUT_NHWC, DT_INT8, "gi_in");
    wd = mkdesc(wdims, 4, LAYOUT_NHWC, DT_INT8, "gi_w");
    od = mkdesc(outdims, 4, LAYOUT_NHWC, DT_INT8, "gi_out");
    ed = mkdesc(outdims, 4, LAYOUT_NHWC, DT_HALF, "gi_ew");
    if (!id || !wd || !od || !ed) { cleanup(); return -1; }
    double t0 = now_ms();
    int rc = A->mm_create(g_xh, sub, id, (const void *)bi.va, wd, (const void *)bw.va,
                          ed, (const void *)be.va, nullptr, nullptr, od, (void *)bo.va,
                          nullptr, false, 0);
    printf("  single-node xnnlMatmulCreateGraph(M=%d,K=%d,N=%d) -> rc=%d (%.3f ms)\n",
           M, K, N, rc, now_ms() - t0);
    if (rc == 0) {
        // Unexpected; try to run it to see what happens (fw_timeout guards).
        midaSubgraphExecParams ep;
        memset(&ep, 0, sizeof ep);
        ep.l2bSize = (uint32_t)env_int("MM_L2B", 0);
        void *exec = nullptr;
        int irc = A->sub_instantiate(&exec, sub, &ep);
        printf("  UNEXPECTED create rc=0; instantiate rc=%d exec=%p\n", irc, exec);
        if (irc == 0 && exec) {
            midaLaunchConfig lc;
            memset(&lc, 0, sizeof lc);
            lc.cu_num = (uint32_t)env_int("MM_CU", 1);
            lc.performance_level = (uint32_t)env_int("MM_PERF", 0);
            lc.ddr_ratio = 1.0f;
            lc.fw_timeout = (uint32_t)env_int("MM_FW_TIMEOUT", 10000);
            lc.name = "mmaddgiant";
            double a0 = now_ms();
            int lrc = A->stream_launch(exec, &lc, g_stream);
            double a1 = now_ms();
            int src = (lrc == 0) ? A->stream_sync(g_stream) : -999;
            double a2 = now_ms();
            printf("  UNEXPECTED run: launch_rc=%d sync_rc=%d launch=%.3fms sync=%.3fms\n",
                   lrc, src, a1 - a0, a2 - a1);
            A->sub_exec_destroy(exec);
        }
    }
    ret = (rc != 0) ? 0 : 1;
    cleanup();
    return ret;
}

// C chain: r = matmul(f1, W=2I, ew=x0 int8, ADD); out = matmul(r, I, ew=d2s int8, ADD).
static int run_c_chain(int M, int K, int N) {
    printf("== [c_chain] M=%d K=%d N=%d ew=INT8 ewOp=5 ADD; r=matmul(f1,2I,ew=x0); out=matmul(r,I,ew=d2s)\n",
           M, K, N);
    if (K != N) { printf("  K!=N unsupported\n"); return -1; }
    size_t in_sz = (size_t)M * K, w_sz = (size_t)K * N, out_sz = (size_t)M * N;
    // host data
    std::vector<uint8_t> f1(in_sz), x0(in_sz), d2s(in_sz), w2i(w_sz, 0), wi(w_sz, 0);
    std::vector<uint8_t> r_ref(out_sz), out_ref(out_sz);
    for (int r = 0; r < M; r++) {
        for (int c = 0; c < N; c++) {
            size_t idx = (size_t)r * K + c;
            int v1 = (int)(((r * 31 + c * 17 + 5) & 0xFF) - 128) / 2; // [-64..63]
            int vx = (int)(((r * 37 + c * 53 + 11) & 0xFF) - 128);
            int vd = (int)(((r * 43 + c * 29 + 7) & 0xFF) - 128);
            f1[idx] = (uint8_t)(int8_t)v1;
            x0[idx] = (uint8_t)(int8_t)vx;
            d2s[idx] = (uint8_t)(int8_t)vd;
            r_ref[idx] = (uint8_t)clamp_i8(2.0 * v1 + vx);
            out_ref[idx] = (uint8_t)clamp_i8((double)(int8_t)r_ref[idx] + vd);
        }
    }
    for (int k = 0; k < K; k++) {
        w2i[(size_t)k * N + k] = 2;
        wi[(size_t)k * N + k] = 1;
    }
    void *sub = new_sub("c_chain");
    if (!sub) return -1;
    buf_t bf1{}, bx0{}, bd2s{}, br{}, bout{}, bw2{}, bw1{};
    std::vector<void *> descs;
    void *epl1 = nullptr, *epl2 = nullptr, *exec = nullptr;
    int ret = -1;
    auto cleanup = [&]() {
        if (exec && A->sub_exec_destroy) A->sub_exec_destroy(exec);
        if (epl1) A->destroy_epl_desc(epl1);
        if (epl2) A->destroy_epl_desc(epl2);
        for (void *d : descs) if (d) A->destroy_desc(d);
        buf_free(bf1); buf_free(bx0); buf_free(bd2s); buf_free(br); buf_free(bout);
        buf_free(bw2); buf_free(bw1);
        if (A->sub_destroy) A->sub_destroy(sub);
    };
    if (buf_alloc(g_dev, &bf1, in_sz, "f1") || buf_alloc(g_dev, &bx0, in_sz, "x0") ||
        buf_alloc(g_dev, &bd2s, in_sz, "d2s") || buf_alloc(g_dev, &br, out_sz, "r") ||
        buf_alloc(g_dev, &bout, out_sz, "out") || buf_alloc(g_dev, &bw2, w_sz, "w2i") ||
        buf_alloc(g_dev, &bw1, w_sz, "wi")) { cleanup(); return -1; }
    buf_write(bf1, f1.data(), f1.size());
    buf_write(bx0, x0.data(), x0.size());
    buf_write(bd2s, d2s.data(), d2s.size());
    buf_write(bw2, w2i.data(), w2i.size());
    buf_write(bw1, wi.data(), wi.size());
    buf_fill(br, 0xCD); buf_fill(bout, 0xCD);
    int dims[4] = {1, 1, M, K};
    int wdims[4] = {1, 1, K, N};
    void *df1 = mkdesc(dims, 4, LAYOUT_NHWC, DT_INT8, "f1");
    void *dx0 = mkdesc(dims, 4, LAYOUT_NHWC, DT_INT8, "x0");
    void *dd2s = mkdesc(dims, 4, LAYOUT_NHWC, DT_INT8, "d2s");
    void *dr = mkdesc(dims, 4, LAYOUT_NHWC, DT_INT8, "r");
    void *dout = mkdesc(dims, 4, LAYOUT_NHWC, DT_INT8, "out");
    void *dw2 = mkdesc(wdims, 4, LAYOUT_NHWC, DT_INT8, "w2i");
    void *dw1 = mkdesc(wdims, 4, LAYOUT_NHWC, DT_INT8, "wi");
    descs = {df1, dx0, dd2s, dr, dout, dw2, dw1};
    for (void *d : descs) if (!d) { cleanup(); return -1; }
    if (A->create_epl_desc(&epl1) || A->create_epl_desc(&epl2) || !epl1 || !epl2) { cleanup(); return -1; }
    A->set_epl_desc(epl1, 0, 0, 0, 5, 0, 0, 0, 0, 0, 0);
    A->set_epl_desc(epl2, 0, 0, 0, 5, 0, 0, 0, 0, 0, 0);
    int rc1 = A->mm_create(g_xh, sub, df1, (const void *)bf1.va, dw2, (const void *)bw2.va,
                           dx0, (const void *)bx0.va, nullptr, nullptr, dr, (void *)br.va,
                           epl1, false, 0);
    int rc2 = A->mm_create(g_xh, sub, dr, (const void *)br.va, dw1, (const void *)bw1.va,
                           dd2s, (const void *)bd2s.va, nullptr, nullptr, dout, (void *)bout.va,
                           epl2, false, 0);
    printf("  node1 mm_create rc=%d, node2 mm_create rc=%d\n", rc1, rc2);
    if (rc1 || rc2) { cleanup(); return -1; }
    midaSubgraphExecParams ep;
    memset(&ep, 0, sizeof ep);
    int irc = A->sub_instantiate(&exec, sub, &ep);
    printf("  instantiate rc=%d exec=%p\n", irc, exec);
    if (irc || !exec) { cleanup(); return -1; }
    midaLaunchConfig lc;
    memset(&lc, 0, sizeof lc);
    lc.cu_num = (uint32_t)env_int("MM_CU", 1);
    lc.performance_level = (uint32_t)env_int("MM_PERF", 0);
    lc.ddr_ratio = 1.0f;
    lc.fw_timeout = (uint32_t)env_int("MM_FW_TIMEOUT", 10000);
    lc.name = "mmaddchain";
    int lrc = A->stream_launch(exec, &lc, g_stream);
    int src = (lrc == 0) ? A->stream_sync(g_stream) : -999;
    printf("  launch rc=%d sync rc=%d\n", lrc, src);
    if (lrc || src) { cleanup(); return -1; }
    std::vector<uint8_t> r_got(out_sz), out_got(out_sz);
    buf_read(br, r_got.data(), out_sz);
    buf_read(bout, out_got.data(), out_sz);
    size_t r_bad = 0, o_bad_math = 0;
    size_t r_first = (size_t)-1, o_first = (size_t)-1;
    for (size_t i = 0; i < out_sz; i++) {
        if (r_got[i] != r_ref[i]) { if (r_bad == 0) r_first = i; r_bad++; }
        if (out_got[i] != out_ref[i]) { if (o_bad_math == 0) o_first = i; o_bad_math++; }
    }
    printf("  VERIFY r: match=%zu/%zu mismatch=%zu hash=0x%016llx\n",
           out_sz - r_bad, out_sz, r_bad, (unsigned long long)fnv1a(r_got.data(), r_got.size()));
    printf("  VERIFY out: match=%zu/%zu mismatch=%zu hash=0x%016llx (ref vs math r)\n",
           out_sz - o_bad_math, out_sz, o_bad_math, (unsigned long long)fnv1a(out_got.data(), out_got.size()));
    if (r_first != (size_t)-1)
        printf("    r first mismatch idx=%zu exp=%d got=%d\n", r_first, (int)(int8_t)r_ref[r_first], (int)(int8_t)r_got[r_first]);
    if (o_first != (size_t)-1)
        printf("    out first mismatch idx=%zu exp=%d got=%d (r_got=%d)\n", o_first,
               (int)(int8_t)out_ref[o_first], (int)(int8_t)out_got[o_first], (int)(int8_t)r_got[o_first]);
    printf("    row0 samples r/out: ");
    for (int c = 0; c < 8 && c < N; c++) {
        printf("c%d[exp r=%d got=%d | exp out=%d got=%d] ", c, (int)(int8_t)r_ref[c], (int)(int8_t)r_got[c],
               (int)(int8_t)out_ref[c], (int)(int8_t)out_got[c]);
    }
    printf("\n");
    ret = (r_bad == 0 && o_bad_math == 0) ? 0 : 1;
    cleanup();
    return ret;
}

static big_op make_b_op(const char *name, int M, int K, int N, int ewop, int ew_pattern,
                        int dt_ew, epl_modes modes, int fill_in, int w_mode) {
    big_op o;
    o.name = name;
    o.M = M; o.K = K; o.N = N;
    o.dt_in = DT_INT8; o.dt_w = DT_INT8; o.dt_out = DT_INT8; o.dt_ew = dt_ew;
    o.tw = false;
    o.use_epl = true;
    o.modes = modes;
    o.modes.ewop = ewop;
    o.ew_pattern = ew_pattern;
    o.fill_in = fill_in;
    o.w_mode = w_mode;
    return o;
}

int main(int argc, char **argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    setvbuf(stderr, nullptr, _IONBF, 0);
    const char *mode = argc > 1 ? argv[1] : "help";
    if (!strcmp(mode, "--setfreq") || !strcmp(mode, "setfreq")) {
        cmd_setfreq(argc > 2 ? argv[2] : "show");
        return 0;
    }
    if (!strcmp(mode, "help") || !strcmp(mode, "-h")) {
        printf("usage: %s <a1|a2|a0|b|bmin|bmodes|c_add|c_max|c_chain|d1|d2|d3|setfreq> [args]\n", argv[0]);
        return 0;
    }
    printf("xnnl_matmul_add_probe mode=%s t0=%.1fms\n", mode, now_ms());
    int cu = (uint32_t)env_int("MM_CU", 1);
    int perf = (uint32_t)env_int("MM_PERF", 0);
    int iters = env_int("MM_ITERS", 5);
    int chunk = env_int("MM_CHUNK", 32640);
    if (argc > 2) cu = atoi(argv[2]);
    if (argc > 3) perf = atoi(argv[3]);
    if (argc > 4) iters = atoi(argv[4]);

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
    print_freq("start", mode);

    int r = 0;
    if (!strcmp(mode, "a1") || !strcmp(mode, "a2")) {
        int M = (mode[1] == '1') ? 522240 : 261120;
        int K = (mode[1] == '1') ? 32 : 64;
        int N = K;
        r = run_giant_single_attempt(mode, M, K, N);
        printf("  giant single-node attempt %s (expect rc!=0 / ParamCheck limit M>32768)\n", r == 0 ? "REJECTED as expected" : "UNEXPECTED rc=0!");
        std::vector<big_op> ops;
        epl_modes z;
        big_op o = make_b_op(mode, M, K, N, 0, 0, DT_HALF, z, 0, 0);
        o.use_epl = false; // A: out INT8 no ew op (dummy HALF ew still passed)
        ops.push_back(o);
        int rr = run_big_group(mode, ops, chunk, iters, (uint32_t)cu, (uint32_t)perf);
        if (rr != 0 || r != 0) r = 1;
    } else if (!strcmp(mode, "a0")) {
        int M = env_int("MM_M", chunk);
        int K = env_int("MM_K", 32);
        std::vector<big_op> ops;
        epl_modes z;
        big_op o = make_b_op("a0", M, K, K, 0, 0, DT_HALF, z, 0, 0);
        o.use_epl = false;
        ops.push_back(o);
        r = run_big_group("a0", ops, M, iters, (uint32_t)cu, (uint32_t)perf);
    } else if (!strcmp(mode, "b") || !strcmp(mode, "bmin")) {
        int ewop = !strcmp(mode, "bmin") ? env_int("MM_EWOP", 3) : env_int("MM_EWOP", 4);
        int M = env_int("MM_M", 128), K = env_int("MM_K", 32), N = env_int("MM_N", 32);
        std::vector<big_op> ops;
        epl_modes z;
        const char *pnames[4] = {"ew_zeros", "ew_neg100", "ew_pos127", "ew_mixed"};
        for (int p = 0; p < 4; p++) {
            ops.push_back(make_b_op(pnames[p], M, K, N, ewop, p, DT_HALF, z, 0, 0));
        }
        r = run_big_group(mode, ops, chunk, iters, (uint32_t)cu, (uint32_t)perf);
    } else if (!strcmp(mode, "bmodes")) {
        int ewop = env_int("MM_EWOP", 4);
        int M = env_int("MM_M", 128), K = env_int("MM_K", 32), N = env_int("MM_N", 32);
        struct mc { const char *name; epl_modes m; };
        std::vector<mc> combos;
        auto add = [&](const char *n, int xs, int xb, int ews, int ewb, int cs, int cb) {
            mc c; c.name = n; c.m = epl_modes(); c.m.xs = xs; c.m.xb = xb; c.m.ews = ews; c.m.ewb = ewb; c.m.cs = cs; c.m.cb = cb;
            combos.push_back(c);
        };
        add("base_0", 0, 0, 0, 0, 0, 0);
        add("x_s1_b1", 1, 1, 0, 0, 0, 0);
        add("x_s2_b2", 2, 2, 0, 0, 0, 0);
        add("ew_s1_b1", 0, 0, 1, 1, 0, 0);
        add("ew_s2_b2", 0, 0, 2, 2, 0, 0);
        add("c_s1_b1", 0, 0, 0, 0, 1, 1);
        add("c_s2_b2", 0, 0, 0, 0, 2, 2);
        add("all1", 1, 1, 1, 1, 1, 1);
        add("all2", 2, 2, 2, 2, 2, 2);
        add("x_s1_only", 1, 0, 0, 0, 0, 0);
        add("x_b1_only", 0, 1, 0, 0, 0, 0);
        add("ew_s1_only", 0, 0, 1, 0, 0, 0);
        add("ew_b1_only", 0, 0, 0, 1, 0, 0);
        add("c_s1_only", 0, 0, 0, 0, 1, 0);
        add("c_b1_only", 0, 0, 0, 0, 0, 1);
        for (auto &c : combos) {
            printf("---- bmodes combo=%s (ewop=%d) ----\n", c.name, ewop);
            std::vector<big_op> ops;
            ops.push_back(make_b_op(c.name, M, K, N, ewop, 3, DT_HALF, c.m, 0, 0));
            int rr = run_big_group(c.name, ops, chunk, std::min(iters, 2), (uint32_t)cu, (uint32_t)perf);
            printf("  combo %s -> rc=%d\n", c.name, rr);
        }
        r = 0;
    } else if (!strcmp(mode, "c_add") || !strcmp(mode, "c_max")) {
        int ewop = !strcmp(mode, "c_max") ? 4 : 5;
        int M = env_int("MM_M", 128), K = env_int("MM_K", 16), N = env_int("MM_N", 16);
        std::vector<big_op> ops;
        epl_modes z;
        ops.push_back(make_b_op(mode, M, K, N, ewop, 5, DT_INT8, z, 0, 0));
        r = run_big_group(mode, ops, chunk, iters, (uint32_t)cu, (uint32_t)perf);
    } else if (!strcmp(mode, "c_chain")) {
        int M = env_int("MM_M", 128), K = env_int("MM_K", 16), N = env_int("MM_N", 16);
        r = run_c_chain(M, K, N);
    } else if (!strcmp(mode, "d1") || !strcmp(mode, "drelu") ||
               !strcmp(mode, "d2") || !strcmp(mode, "dadd") ||
               !strcmp(mode, "d3") || !strcmp(mode, "dall")) {
        bool do_relu = (mode[1] == '1' || mode[1] == '3' || !strcmp(mode, "drelu") || !strcmp(mode, "dall"));
        bool do_add = (mode[1] == '2' || mode[1] == '3' || !strcmp(mode, "dadd") || !strcmp(mode, "dall"));
        std::vector<big_op> ops;
        epl_modes z;
        if (do_relu) {
            // 3 relus: cast_m1+quant (M=522240,K=N=32), cast_m2/m3+quant (M=130560,K=N=64)x2
            ops.push_back(make_b_op("relu_m1", 522240, 32, 32, 4, 0, DT_HALF, z, 0, 0));
            ops.push_back(make_b_op("relu_m2", 130560, 64, 64, 4, 0, DT_HALF, z, 0, 0));
            ops.push_back(make_b_op("relu_m3", 130560, 64, 64, 4, 0, DT_HALF, z, 0, 0));
        }
        if (do_add) {
            // 2 level0 16ch adds (pair0+add_r, out_pair+add_out): M=522240 K=N=16
            ops.push_back(make_b_op("add_r", 522240, 16, 16, 5, 4, DT_HALF, z, 0, 0));
            ops.push_back(make_b_op("add_out", 522240, 16, 16, 5, 4, DT_HALF, z, 0, 0));
        }
        const char *lbl = mode;
        r = run_big_group(lbl, ops, chunk, iters, (uint32_t)cu, (uint32_t)perf);
    } else if (!strcmp(mode, "basic")) {
        // tiny smoke test: M=64 K=N=32 INT8 identity no ew
        std::vector<big_op> ops;
        epl_modes z;
        big_op o = make_b_op("basic", 64, 32, 32, 0, 0, DT_HALF, z, 0, 0);
        o.use_epl = false;
        ops.push_back(o);
        r = run_big_group("basic", ops, chunk, iters, (uint32_t)cu, (uint32_t)perf);
    } else {
        printf("unknown mode %s\n", mode);
        r = 2;
    }
    printf("xnnl_matmul_add_probe: done rc=%d t=%.1fms\n", r, now_ms());
    return r == 0 ? 0 : 1;
}
