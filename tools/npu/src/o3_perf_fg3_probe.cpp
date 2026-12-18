// o3_perf_fg3_probe.cpp - FG3 add-ons: n-ary rank2 concat + ScatterNd single-node D2S probe
// (derived from o3_perf_concat_gather.cpp).
// Supports rank-2 (normal kernel path) concat, unequal-channel axis3, unequal-H
// axis1 zero padding, and Gather crow=32 with K>65536 chunking.
// Build (NDK r27c):
//   $NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android35-clang++ \
//     -std=c++17 -O2 -fPIE -pie -Wl,--dynamic-linker=/system/bin/linker64 \
//     -Wl,--allow-shlib-undefined -Wl,-rpath,/vendor/lib64:/system/lib64 -ldl \
//     tools/npu/src/o3_perf_concat_gather.cpp -o tools/npu/out/perf/o3_perf_concat_gather
// Commands: m2 | g32 <K> [chunk] [cu] [perf] [iters] [timeout]

#include <dlfcn.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>
#include <algorithm>
#include <unistd.h>

static void *g_hnumd, *g_hxnnl;

struct midaDeviceConfig { uint32_t type, reserved04, mode, flag, count, dsmem_large, power_policy; };
struct midaStreamConfig { uint32_t priority, type; uint8_t drm_protect, pad[3]; };
struct midaSubgraphStackInfo { uint64_t stack_size; void *stack_mem; };
struct midaSubgraphExecParams { uint32_t l2bSize, vaSize, regFenceFlag, regNum; midaSubgraphStackInfo stackInfo; };
struct midaLaunchConfig {
    uint32_t cu_num, performance_level;
    float ddr_ratio;
    uint32_t fw_timeout;
    const char *name;
    char stripe_names[32][5];
};
enum { DT_FLOAT = 0, DT_HALF = 1, DT_INT8 = 4, DT_UINT8 = 5, DT_INT32 = 8 };
enum { LAYOUT_LINEAR = 0, LAYOUT_NHWC = 2 };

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
    int (*concat)(void *, void *, int, void *, void *, void **, void **, int, int);
    int (*gather)(void *, void *, int, void *, void *, void *, void *, void *, void *);
    int (*scatternd)(void *, void *, void *, void *, void *, void *, void *, void *, void *, void *, int);
};
static api_t *A;

template <typename T> static void need(void *lib, T &fn, const char *name) {
    fn = reinterpret_cast<T>(dlsym(lib, name));
    if (!fn) { fprintf(stderr, "missing symbol %s: %s\n", name, dlerror()); exit(2); }
}
static void load_libs() {
    const char *pnumd = getenv("XNUMD_LIB"); if (!pnumd) pnumd = "/vendor/lib64/libxnumd.so";
    const char *pxnnl = getenv("XNNL_LIB"); if (!pxnnl) pxnnl = "/vendor/lib64/libxnnl.so";
    g_hnumd = dlopen(pnumd, RTLD_NOW | RTLD_GLOBAL);
    if (!g_hnumd) { fprintf(stderr, "dlopen %s: %s\n", pnumd, dlerror()); exit(2); }
    g_hxnnl = dlopen(pxnnl, RTLD_NOW | RTLD_GLOBAL);
    if (!g_hxnnl) { fprintf(stderr, "dlopen %s: %s\n", pxnnl, dlerror()); exit(2); }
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
    need(g_hxnnl, A->concat, "xnnlConcatCreateGraph");
    need(g_hxnnl, A->gather, "xnnlGatherCreateGraph");
    need(g_hxnnl, A->scatternd, "xnnlScatterNdCreateGraph");
}
static double now_ms() {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}
static long long read_ll(const char *p) {
    FILE *f = fopen(p, "r"); if (!f) return -1;
    long long v = -1; if (fscanf(f, "%lld", &v) != 1) v = -1; fclose(f); return v;
}

// ---------------------------------------------------------------------------
// MD5 (RFC 1321 style)
// ---------------------------------------------------------------------------
struct MD5 {
    uint32_t s[4] = {0x67452301u, 0xefcdab89u, 0x98badcfeu, 0x10325476u};
    uint64_t len = 0;
    uint8_t buf[64]; size_t bl = 0;
    static uint32_t rol(uint32_t x, int c) { return (x << c) | (x >> (32 - c)); }
    void block(const uint8_t *p) {
        static const uint32_t K[64] = {
            0xd76aa478u,0xe8c7b756u,0x242070dbu,0xc1bdceeeu,0xf57c0fafu,0x4787c62au,0xa8304613u,0xfd469501u,
            0x698098d8u,0x8b44f7afu,0xffff5bb1u,0x895cd7beu,0x6b901122u,0xfd987193u,0xa679438eu,0x49b40821u,
            0xf61e2562u,0xc040b340u,0x265e5a51u,0xe9b6c7aau,0xd62f105du,0x02441453u,0xd8a1e681u,0xe7d3fbc8u,
            0x21e1cde6u,0xc33707d6u,0xf4d50d87u,0x455a14edu,0xa9e3e905u,0xfcefa3f8u,0x676f02d9u,0x8d2a4c8au,
            0xfffa3942u,0x8771f681u,0x6d9d6122u,0xfde5380cu,0xa4beea44u,0x4bdecfa9u,0xf6bb4b60u,0xbebfbc70u,
            0x289b7ec6u,0xeaa127fau,0xd4ef3085u,0x04881d05u,0xd9d4d039u,0xe6db99e5u,0x1fa27cf8u,0xc4ac5665u,
            0xf4292244u,0x432aff97u,0xab9423a7u,0xfc93a039u,0x655b59c3u,0x8f0ccc92u,0xffeff47du,0x85845dd1u,
            0x6fa87e4fu,0xfe2ce6e0u,0xa3014314u,0x4e0811a1u,0xf7537e82u,0xbd3af235u,0x2ad7d2bbu,0xeb86d391u};
        static const int S[64] = {
            7,12,17,22,7,12,17,22,7,12,17,22,7,12,17,22,
            5,9,14,20,5,9,14,20,5,9,14,20,5,9,14,20,
            4,11,16,23,4,11,16,23,4,11,16,23,4,11,16,23,
            6,10,15,21,6,10,15,21,6,10,15,21,6,10,15,21};
        uint32_t M[16];
        memcpy(M, p, 64); // little-endian host: words already LE
        uint32_t a = s[0], b = s[1], c = s[2], d = s[3];
        for (int i = 0; i < 64; i++) {
            uint32_t F; int g;
            if (i < 16) { F = (b & c) | (~b & d); g = i; }
            else if (i < 32) { F = (d & b) | (~d & c); g = (5 * i + 1) % 16; }
            else if (i < 48) { F = b ^ c ^ d; g = (3 * i + 5) % 16; }
            else { F = c ^ (b | ~d); g = (7 * i) % 16; }
            uint32_t t = d; d = c; c = b;
            b = b + rol(a + F + K[i] + M[g], S[i]);
            a = t;
        }
        s[0] += a; s[1] += b; s[2] += c; s[3] += d;
    }
    void update(const uint8_t *p, size_t n) {
        len += n;
        while (n) {
            size_t take = std::min(n, (size_t)64 - bl);
            memcpy(buf + bl, p, take); bl += take; p += take; n -= take;
            if (bl == 64) { block(buf); bl = 0; }
        }
    }
    std::string hex() {
        uint64_t bits = len * 8;
        uint8_t pad = 0x80; update(&pad, 1);
        uint8_t z = 0;
        while (bl != 56) update(&z, 1);
        uint8_t lb[8]; memcpy(lb, &bits, 8);
        update(lb, 8);
        char out[33];
        for (int i = 0; i < 4; i++) {
            uint32_t v = s[i];
            for (int j = 0; j < 4; j++)
                snprintf(out + (i * 4 + j) * 2, 3, "%02x", (v >> (j * 8)) & 0xffu);
        }
        return std::string(out);
    }
};
static std::string md5_of(const std::vector<uint8_t> &v) {
    MD5 m; m.update(v.data(), v.size()); return m.hex();
}
static std::string md5_of(const uint8_t *p, size_t n) {
    MD5 m; m.update(p, n); return m.hex();
}

// ---------------------------------------------------------------------------
// buffer helpers
// ---------------------------------------------------------------------------
struct Buf { void *mem = nullptr; void *cpu = nullptr; uint64_t va = 0, bytes = 0; };
static int balloc(void *dev, Buf &b, uint64_t n, const char *tag) {
    uint64_t want = (n + 0xfff) & ~0xfffull;
    int rc = A->mem_alloc(&b.mem, dev, want, 5, 0, tag);
    if (rc || !b.mem) { printf("alloc %s(%llu) rc=%d\n", tag, (unsigned long long)want, rc); return -1; }
    b.cpu = A->mem_ptr(b.mem);
    b.va = A->mem_va(b.mem);
    b.bytes = n;
    if (!b.cpu || !b.va) { printf("alloc %s bad cpu/va\n", tag); return -1; }
    if (A->mem_cache_start) A->mem_cache_start(b.mem);
    if (A->mem_cache_end) A->mem_cache_end(b.mem);
    return 0;
}
static void bfree(Buf &b) { if (b.mem) { A->mem_free(b.mem); b.mem = nullptr; } }
static void bwrite(Buf &b, const uint8_t *src, size_t n) {
    if (A->mem_cache_start) A->mem_cache_start(b.mem);
    memcpy(b.cpu, src, n);
    if (A->mem_cache_end) A->mem_cache_end(b.mem);
}
static void bmemset(Buf &b, uint8_t v, size_t n) {
    if (A->mem_cache_start) A->mem_cache_start(b.mem);
    memset(b.cpu, v, n);
    if (A->mem_cache_end) A->mem_cache_end(b.mem);
}
static void bread(Buf &b, uint8_t *dst, size_t n) {
    if (A->mem_cache_start) A->mem_cache_start(b.mem);
    memcpy(dst, b.cpu, n);
    if (A->mem_cache_end) A->mem_cache_end(b.mem);
}

// ---------------------------------------------------------------------------
// pattern
// ---------------------------------------------------------------------------
static void fill_pattern(std::vector<uint8_t> &v, uint32_t seed) {
    for (size_t i = 0; i < v.size(); i++)
        v[i] = (uint8_t)((i * 73 + (i / 1024) * 151 + seed) & 0xff);
    static const uint32_t sp[8] = {0x7fc00001u, 0x7f800000u, 0xff800000u, 0x00000001u,
                                   0x80000000u, 0x7f7fffffu, 0x7f800001u, 0x00000000u};
    size_t nw = v.size() / 4;
    for (size_t w = 0; w < nw; w += 37) {
        uint32_t x = sp[((w / 37) + seed) % 8];
        memcpy(&v[w * 4], &x, 4);
    }
}
static void fill_zeros(std::vector<uint8_t> &v) { memset(v.data(), 0, v.size()); }

static uint64_t numel4(const int d[4]) { return (uint64_t)d[0] * d[1] * d[2] * d[3]; }
static uint64_t numel_nd(const int *d, int rank) {
    uint64_t n = 1; for (int i = 0; i < rank; i++) n *= (uint64_t)d[i]; return n;
}
static int dtsize(int dt) { return dt == DT_FLOAT ? 4 : dt == DT_HALF ? 2 : 1; }

struct DevCtx { void *dev = nullptr, *xh = nullptr, *stream = nullptr; };
static int dev_init(DevCtx &D) {
    load_libs();
    midaDeviceConfig dc; memset(&dc, 0, sizeof dc);
    if (A->device_get(&D.dev, 0, &dc) || !D.dev) { fprintf(stderr, "device_get fail\n"); return -1; }
    if (A->xcreate(&D.xh, D.dev) || !D.xh) { fprintf(stderr, "xcreate fail\n"); return -1; }
    midaStreamConfig sc; memset(&sc, 0, sizeof sc); sc.type = 1;
    if (A->stream_create(&D.stream, D.dev, &sc) || !D.stream) { fprintf(stderr, "stream fail\n"); return -1; }
    return 0;
}

struct LT { int lr = -1, sr = -1; double t_launch = 0, t_sync = 0, t_tot = 0; };
static LT launch_it(DevCtx &D, void *exec, int cu, int perf, uint32_t timeout) {
    midaLaunchConfig lc; memset(&lc, 0, sizeof lc);
    lc.cu_num = (uint32_t)cu; lc.performance_level = (uint32_t)perf;
    lc.ddr_ratio = 1.0f; lc.fw_timeout = timeout; lc.name = "concat_bytes_probe";
    LT r; double t0 = now_ms();
    r.lr = A->stream_launch(exec, &lc, D.stream);
    double t1 = now_ms();
    if (r.lr == 0) r.sr = A->stream_sync(D.stream); else r.sr = r.lr;
    double t2 = now_ms();
    r.t_launch = t1 - t0; r.t_sync = t2 - t1; r.t_tot = t2 - t0;
    return r;
}

static std::string dims_str(const int d[4]) {
    char b[64]; snprintf(b, sizeof b, "[%d,%d,%d,%d]", d[0], d[1], d[2], d[3]); return b;
}

// generic expected output for concat along axis (normalized)
static bool expected_concat(const std::vector<std::vector<uint8_t>> &in, int n,
                            const int in_dims[][4], const int odims[4], int axis, int rank,
                            std::vector<uint8_t> &exp) {
    if (axis < 0) axis += rank;
    if (axis < 0 || axis >= rank) return false;
    // check all dims except axis match odims, sum along axis == odims[axis]
    int sum = 0;
    for (int k = 0; k < n; k++) {
        for (int d = 0; d < rank; d++)
            if (d != axis && in_dims[k][d] != odims[d]) return false;
        sum += in_dims[k][axis];
    }
    if (sum != odims[axis]) return false;
    uint64_t out_n = numel_nd(odims, rank);
    exp.assign(out_n * 4, 0);
    for (uint64_t j = 0; j < out_n; j++) {
        uint64_t tmp = j; int oc[4] = {0, 0, 0, 0};
        for (int d = rank - 1; d >= 0; d--) { oc[d] = (int)(tmp % (uint64_t)odims[d]); tmp /= (uint64_t)odims[d]; }
        int t = oc[axis], k = 0;
        while (k < n && t >= in_dims[k][axis]) { t -= in_dims[k][axis]; k++; }
        if (k >= n) return false;
        uint64_t lin = 0;
        for (int d = 0; d < rank; d++) {
            int c = (d == axis) ? t : oc[d];
            lin = lin * (uint64_t)in_dims[k][d] + (uint64_t)c;
        }
        memcpy(&exp[j * 4], &in[k][lin * 4], 4);
    }
    return true;
}

static int g_checks = 0, g_fails = 0;

// returns 0 ok/rc==0, -1 error
static void run_concat(const char *label, int axis, int n, const int in_dims_in[][4],
                       const int odims_in[4], int arg8, int dtype,
                       bool zero_last, bool shared_in, int reps,
                       bool timing, int iters, int cu, int perf, uint32_t timeout,
                       int rank = 4, int layout = LAYOUT_NHWC) {
    DevCtx D;
    if (dev_init(D)) { g_fails++; return; }
    int in_dims[8][4];
    memset(in_dims, 0, sizeof in_dims);
    for (int k = 0; k < n; k++) for (int d = 0; d < rank; d++) in_dims[k][d] = in_dims_in[k][d];
    int odims[4] = {1, 1, 1, 1}; for (int d = 0; d < rank; d++) odims[d] = odims_in[d];
    int esz = dtsize(dtype);
    std::vector<std::vector<uint8_t>> in(n);
    std::vector<uint64_t> in_bytes(n), in_off(n);
    uint64_t total_in = 0;
    for (int k = 0; k < n; k++) {
        in_bytes[k] = numel_nd(in_dims[k], rank) * (uint64_t)esz;
        in[k].resize(in_bytes[k]);
        if (zero_last && k == n - 1) fill_zeros(in[k]);
        else fill_pattern(in[k], (uint32_t)(101 + k * 7 + 17));
        if (shared_in) {
            in_off[k] = (total_in + 63) & ~63ull;
            total_in = in_off[k] + in_bytes[k];
        }
    }
    uint64_t out_bytes = numel_nd(odims, rank) * (uint64_t)esz;
    uint64_t out_n = numel_nd(odims, rank);
    // guard: cap huge
    if (out_bytes > (256ull << 20)) { printf("[%s] OUT TOO LARGE %llu\n", label, (unsigned long long)out_bytes); g_fails++; return; }
    uint64_t canary_len = 4096;
    // expected
    std::vector<uint8_t> exp;
    bool can_ref = (dtype == DT_FLOAT) && expected_concat(in, n, in_dims, odims, axis, rank, exp);
    std::string md5_in[8];
    for (int k = 0; k < n; k++) md5_in[k] = md5_of(in[k]);

    // allocate inputs
    Buf buf_in[8];
    std::vector<uint8_t> shared_host;
    if (shared_in) {
        if (balloc(D.dev, buf_in[0], total_in + 64, "cin_shared")) { g_fails++; return; }
        shared_host.assign(total_in + 64, 0);
        for (int k = 0; k < n; k++) memcpy(&shared_host[in_off[k]], in[k].data(), (size_t)in_bytes[k]);
        bwrite(buf_in[0], shared_host.data(), shared_host.size());
    } else {
        for (int k = 0; k < n; k++)
            if (balloc(D.dev, buf_in[k], in_bytes[k], "cin")) { g_fails++; return; }
        for (int k = 0; k < n; k++) bwrite(buf_in[k], in[k].data(), (size_t)in_bytes[k]);
    }
    Buf bout;
    if (balloc(D.dev, bout, out_bytes + canary_len, "cout")) { g_fails++; return; }
    bmemset(bout, 0xCD, (size_t)(out_bytes + canary_len));

    // descriptors
    void *od = nullptr;
    if (A->create_desc(&od) || A->set_desc(od, odims, (unsigned)rank, layout, dtype, 0, std::string("cat_out"))) {
        printf("[%s] out desc fail\n", label); g_fails++; return;
    }
    void *ide[8], *ipt[8];
    for (int k = 0; k < n; k++) {
        void *d = nullptr;
        if (A->create_desc(&d) || A->set_desc(d, in_dims[k], (unsigned)rank, layout, dtype, 0, std::string("cat_in"))) {
            printf("[%s] in desc fail\n", label); g_fails++; return;
        }
        ide[k] = d;
        ipt[k] = (void *)(shared_in ? (buf_in[0].va + in_off[k]) : buf_in[k].va);
    }
    // subgraph
    void *sub = nullptr, *exec = nullptr;
    if (A->sub_create(&sub, D.dev, nullptr) || !sub) { printf("[%s] sub_create fail\n", label); g_fails++; return; }
    int rc = A->concat(D.xh, sub, axis, od, (void *)bout.va, ide, ipt, n, arg8);
    printf("[%s] concat(dtype=%d n=%d axis=%d arg8=0x%x shared=%d) in=%s", label, dtype, n, axis,
           (unsigned)arg8, (int)shared_in, dims_str(in_dims[0]).c_str());
    for (int k = 1; k < n; k++) printf("+%s", dims_str(in_dims[k]).c_str());
    printf(" out=%s rc=%d", dims_str(odims).c_str(), rc);
    if (rc == 0) {
        midaSubgraphExecParams ep; memset(&ep, 0, sizeof ep);
        if (A->sub_instantiate(&exec, sub, &ep) || !exec) { printf(" INST_FAIL\n"); g_fails++; return; }
        std::vector<uint8_t> outbuf(out_bytes + canary_len);
        int lr0 = -1;
        // correctness / repeat launches
        int nrep = timing ? 1 : reps;
        for (int k = 0; k < nrep; k++) {
            LT l = launch_it(D, exec, cu, perf, timeout);
            if (k == 0) lr0 = l.lr ? l.lr : l.sr;
            if (l.lr || l.sr) { printf(" lr=%d sr=%d", l.lr, l.sr); break; }
        }
        printf(" lr=%d", lr0);
        bread(bout, outbuf.data(), out_bytes + canary_len);
        bool canary_ok = true;
        for (uint64_t k = out_bytes; k < out_bytes + canary_len; k++)
            if (outbuf[k] != 0xCD) { canary_ok = false; break; }
        std::string md5_out = md5_of(outbuf.data(), (size_t)out_bytes);
        printf(" canary_ok=%d md5_out=%s", (int)canary_ok, md5_out.c_str());
        if (can_ref) {
            size_t match = 0, bad = (size_t)-1;
            for (uint64_t j = 0; j < out_n; j++)
                if (!memcmp(&outbuf[j * esz], &exp[j * esz], (size_t)esz)) match++;
                else if (bad == (size_t)-1) bad = j;
            printf(" match_elems=%zu/%llu md5_exp=%s", match, (unsigned long long)out_n,
                   md5_of(exp).c_str());
            if (bad != (size_t)-1) printf(" first_bad_elem=%zu", bad);
            g_checks++;
            if (match != out_n || md5_out != md5_of(exp)) g_fails++;
        } else {
            printf(" (no-ref dtype=%d exp_md5=n/a)", dtype);
            g_checks++;
        }
        for (int k = 0; k < n; k++) printf(" md5_in%d=%s", k, md5_in[k].c_str());
        printf("\n");
        // timing
        if (timing && lr0 == 0) {
            LT w = launch_it(D, exec, cu, perf, timeout);
            double s = 0, mn = 1e18, mx = 0; int ok = 0;
            int rep_bad = 0;
            for (int k = 0; k < iters; k++) {
                long long n0 = read_ll("/sys/class/devfreq/npu_freq/cur_freq");
                LT l = launch_it(D, exec, cu, perf, timeout);
                long long n1 = read_ll("/sys/class/devfreq/npu_freq/cur_freq");
                if (l.lr || l.sr) { printf("[%s] PERF_TIMEOUT k=%d lr=%d sr=%d\n", label, k, l.lr, l.sr); break; }
                s += l.t_tot; if (l.t_tot < mn) mn = l.t_tot; if (l.t_tot > mx) mx = l.t_tot; ok++;
                if (can_ref) {
                    bread(bout, outbuf.data(), out_bytes);
                    if (memcmp(outbuf.data(), exp.data(), (size_t)out_bytes)) rep_bad++;
                }
                if (k == iters - 1) printf("[%s] PERF cu=%d perf=%d iters=%d first_ms=%.3f avg_ms=%.3f min_ms=%.3f max_ms=%.3f rep_bad=%d/%d npu0=%lld npu1=%lld\n",
                                           label, cu, perf, iters, w.t_tot, ok ? s / ok : 0,
                                           ok ? mn : 0, ok ? mx : 0, rep_bad, ok, n0, n1);
            }
            fflush(stdout);
        }
    } else {
        printf(" (create rejected)\n");
        g_checks++;
    }
    fflush(stdout);
    if (exec) A->sub_exec_destroy(exec);
    if (sub) A->sub_destroy(sub);
    if (od) A->destroy_desc(od);
    for (int k = 0; k < n; k++) if (ide[k]) A->destroy_desc(ide[k]);
    if (shared_in) bfree(buf_in[0]);
    else for (int k = 0; k < n; k++) bfree(buf_in[k]);
    bfree(bout);
    if (D.stream) A->stream_destroy(D.stream);
    if (D.xh) A->xdestroy(D.xh);
}

static std::string tz_temp_str() {
    // quick npu/thermal snapshot
    const char *zs[4] = {"/sys/class/thermal/thermal_zone34/temp", "/sys/class/thermal/thermal_zone29/temp",
                         "/sys/class/thermal/thermal_zone32/temp", "/sys/class/thermal/thermal_zone9/temp"};
    char b[160]; int off = 0;
    for (int i = 0; i < 4; i++) {
        long long v = read_ll(zs[i]);
        off += snprintf(b + off, sizeof b - off, "%s%.2f ", i ? " " : "", v / 1000.0);
    }
    return b;
}

static void cmd_small() {
    printf("===== SMALL (byte fidelity / repeat / views) =====\n");
    int d46[4] = {1, 4, 6, 4}, o468[4] = {1, 4, 6, 8};
    int d1610[4] = {1, 16, 10, 4}, o16108[4] = {1, 16, 10, 8};
    {
        int in2[2][4] = {{1, 4, 6, 4}, {1, 4, 6, 4}};
        run_concat("S1_axis3_arg0", 3, 2, in2, o468, 0, DT_FLOAT, false, false, 3, false, 0, 2, 2, 3000);
        run_concat("S2_axis3_arg800000", 3, 2, in2, o468, 0x800000, DT_FLOAT, false, false, 3, false, 0, 2, 2, 3000);
        run_concat("S7_axis3_shared_views", 3, 2, in2, o468, 0, DT_FLOAT, false, true, 2, false, 0, 2, 2, 3000);
        run_concat("S8_err_outC7", 3, 2, in2, (const int[4]){1, 4, 6, 7}, 0, DT_FLOAT, false, false, 1, false, 0, 2, 2, 3000);
        run_concat("S8b_err_outC9", 3, 2, in2, (const int[4]){1, 4, 6, 9}, 0, DT_FLOAT, false, false, 1, false, 0, 2, 2, 3000);
    }
    {
        int in2[2][4] = {{1, 16, 10, 4}, {1, 16, 10, 4}};
        run_concat("S3_axis3_16x10", 3, 2, in2, o16108, 0, DT_FLOAT, false, false, 2, false, 0, 2, 2, 3000);
    }
    {
        int in2[2][4] = {{1, 4, 6, 4}, {1, 2, 6, 4}};
        run_concat("S4_axis1_pad", 1, 2, in2, (const int[4]){1, 6, 6, 4}, 0, DT_FLOAT, false, false, 2, false, 0, 2, 2, 3000);
        run_concat("S6_axis-3_pad", -3, 2, in2, (const int[4]){1, 6, 6, 4}, 0, DT_FLOAT, false, false, 1, false, 0, 2, 2, 3000);
    }
    {
        int in2[2][4] = {{1, 5, 10, 4}, {1, 3, 10, 4}};
        run_concat("S5_axis1_5plus3", 1, 2, in2, (const int[4]){1, 8, 10, 4}, 0, DT_FLOAT, false, false, 2, false, 0, 2, 2, 3000);
    }
    {
        // wrong input shape (input 0 has W=5 while input 1/out W=6)
        int in2[2][4] = {{1, 4, 5, 4}, {1, 4, 6, 4}};
        run_concat("S9_err_input_shape", 3, 2, in2, o468, 0, DT_FLOAT, false, false, 1, false, 0, 2, 2, 3000);
    }
    {
        int in2[2][4] = {{1, 2, 2, 4}, {1, 2, 2, 4}};
        run_concat("S10a_half_axis3", 3, 2, in2, (const int[4]){1, 2, 2, 8}, 0, DT_HALF, false, false, 1, false, 0, 2, 2, 3000);
        run_concat("S10b_int8_axis3", 3, 2, in2, (const int[4]){1, 2, 2, 8}, 0, DT_INT8, false, false, 1, false, 0, 2, 2, 3000);
    }
    printf("SMALL_DONE checks=%d fails=%d\n", g_checks, g_fails);
}

static void cmd_big() {
    printf("===== BIG (target shapes, correctness) =====\n");
    {
        int in2[2][4] = {{1, 544, 960, 4}, {1, 544, 960, 4}};
        int o[4] = {1, 544, 960, 8};
        run_concat("B1_L0_axis3_shared", 3, 2, in2, o, 0, DT_FLOAT, false, true, 2, false, 0, 2, 2, 10000);
    }
    {
        int in2[2][4] = {{1, 272, 480, 4}, {1, 272, 480, 4}};
        int o[4] = {1, 272, 480, 8};
        run_concat("B2_L1_axis3", 3, 2, in2, o, 0, DT_FLOAT, false, false, 2, false, 0, 2, 2, 10000);
        run_concat("B3_L1_axis3_arg800000", 3, 2, in2, o, 0x800000, DT_FLOAT, false, false, 1, false, 0, 2, 2, 10000);
    }
    {
        int in2[2][4] = {{1, 270, 480, 4}, {1, 2, 480, 4}};
        int o[4] = {1, 272, 480, 4};
        run_concat("B4_L0_axis1_pad_zero", 1, 2, in2, o, 0, DT_FLOAT, true, false, 2, false, 0, 2, 2, 10000);
        run_concat("B6_L0_axis1_pad_nonzero", 1, 2, in2, o, 0, DT_FLOAT, false, false, 2, false, 0, 2, 2, 10000);
    }
    {
        int in2[2][4] = {{1, 135, 240, 4}, {1, 1, 240, 4}};
        int o[4] = {1, 136, 240, 4};
        run_concat("B5_L1_axis1_pad_zero", 1, 2, in2, o, 0, DT_FLOAT, true, false, 2, false, 0, 2, 2, 10000);
    }
    printf("BIG_DONE checks=%d fails=%d\n", g_checks, g_fails);
}

static void cmd_sweep() {
    printf("===== SWEEP axis=3 (timeout=1000ms) =====\n");
    int hw[][2] = {{136,480},{272,240},{240,256},{256,256},{320,256},{384,256},
                   {416,320},{480,320},{512,512}};
    char lab[64];
    for (int i = 0; i < 9; i++) {
        int H = hw[i][0], W = hw[i][1];
        int in2[2][4] = {{1,H,W,4},{1,H,W,4}};
        int o[4] = {1,H,W,8};
        snprintf(lab, sizeof lab, "SW_%dx%d_%.2fMB", H, W, (double)H*W*32/1e6);
        run_concat(lab, 3, 2, in2, o, 0, DT_FLOAT, false, false, 1, true, 1, 2, 2, 1000);
    }
    printf("SWEEP_DONE checks=%d fails=%d\n", g_checks, g_fails);
}

static void cmd_perf() {
    printf("===== PERF (single concat node, CU2/P2 vs CU1/P0) =====\n");
    printf("START t=%.1f npu=%lld ddr=%lld temp=%s\n", now_ms(),
           read_ll("/sys/class/devfreq/npu_freq/cur_freq"),
           read_ll("/sys/class/devfreq/ddr_devfreq/cur_freq"), tz_temp_str().c_str());
    {
        int in2[2][4] = {{1, 544, 960, 4}, {1, 544, 960, 4}};
        int o[4] = {1, 544, 960, 8};
        run_concat("P1_L0_axis3_CU2P2", 3, 2, in2, o, 0, DT_FLOAT, false, true, 1, true, 5, 2, 2, 10000);
        run_concat("P1_L0_axis3_CU1P0", 3, 2, in2, o, 0, DT_FLOAT, false, true, 1, true, 5, 1, 0, 10000);
    }
    {
        int in2[2][4] = {{1, 272, 480, 4}, {1, 272, 480, 4}};
        int o[4] = {1, 272, 480, 8};
        run_concat("P2_L1_axis3_CU2P2", 3, 2, in2, o, 0, DT_FLOAT, false, false, 1, true, 5, 2, 2, 10000);
        run_concat("P2_L1_axis3_CU1P0", 3, 2, in2, o, 0, DT_FLOAT, false, false, 1, true, 5, 1, 0, 10000);
    }
    {
        int in2[2][4] = {{1, 270, 480, 4}, {1, 2, 480, 4}};
        int o[4] = {1, 272, 480, 4};
        run_concat("P3_L0_axis1_pad_CU2P2", 1, 2, in2, o, 0, DT_FLOAT, true, false, 1, true, 5, 2, 2, 10000);
        run_concat("P3_L0_axis1_pad_CU1P0", 1, 2, in2, o, 0, DT_FLOAT, true, false, 1, true, 5, 1, 0, 10000);
    }
    {
        int in2[2][4] = {{1, 135, 240, 4}, {1, 1, 240, 4}};
        int o[4] = {1, 136, 240, 4};
        run_concat("P4_L1_axis1_pad_CU2P2", 1, 2, in2, o, 0, DT_FLOAT, true, false, 1, true, 5, 2, 2, 10000);
    }
    printf("PERF_DONE checks=%d fails=%d t=%.1f npu=%lld temp=%s\n", g_checks, g_fails, now_ms(),
           read_ll("/sys/class/devfreq/npu_freq/cur_freq"), tz_temp_str().c_str());
}

static void cmd_cases() {
    printf("===== CASES axis=3 size/shared sweep (timeout=1500ms) =====\n");
    int hw[][2] = {{32,32},{64,64},{128,128},{136,240},{272,480},{544,960}};
    char lab[64];
    for (int i = 0; i < 6; i++) {
        int H = hw[i][0], W = hw[i][1];
        int in2[2][4] = {{1,H,W,4},{1,H,W,4}};
        int o[4] = {1,H,W,8};
        snprintf(lab, sizeof lab, "A3_sep_%dx%d", H, W);
        run_concat(lab, 3, 2, in2, o, 0, DT_FLOAT, false, false, 1, true, 1, 2, 2, 1500);
    }
    for (int i = 3; i < 6; i++) {
        int H = hw[i][0], W = hw[i][1];
        int in2[2][4] = {{1,H,W,4},{1,H,W,4}};
        int o[4] = {1,H,W,8};
        snprintf(lab, sizeof lab, "A3_shared_%dx%d", H, W);
        run_concat(lab, 3, 2, in2, o, 0, DT_FLOAT, false, true, 1, true, 1, 2, 2, 1500);
    }
    printf("CASES_DONE checks=%d fails=%d\n", g_checks, g_fails);
}

// ---------------------------------------------------------------------------
// Gather crow=32 with K>65536 chunking
// ---------------------------------------------------------------------------
static void run_gather32(const char *label, uint32_t K, uint32_t chunk,
                         int cu, int perf, int iters, uint32_t timeout,
                         bool timing, int layout) {
    DevCtx D;
    if (dev_init(D)) { g_fails++; return; }
    if (chunk == 0) chunk = 65536;
    uint32_t D_rows = (K & 1) ? (K + 1) : K;
    uint32_t half = D_rows / 2;
    if (half == 0) half = 1;
    size_t data_bytes = (size_t)D_rows * 32, idx_bytes = (size_t)K * 4, out_bytes = (size_t)K * 32;
    const uint64_t canary = 4096;
    std::vector<uint8_t> data(data_bytes), idx(idx_bytes), exp(out_bytes);
    fill_pattern(data, 211);
    int32_t *ip = (int32_t *)idx.data();
    for (uint32_t i = 0; i < K; i++) ip[i] = (i & 1) ? (int32_t)(half + i / 2) : (int32_t)(i / 2);
    for (uint32_t r = 0; r < K; r++) memcpy(&exp[(size_t)r * 32], &data[(size_t)ip[r] * 32], 32);
    Buf bdata, bidx, bout;
    if (balloc(D.dev, bdata, data_bytes + 64, "g_data")) { g_fails++; return; }
    if (balloc(D.dev, bidx, idx_bytes + 64, "g_idx")) { g_fails++; return; }
    if (balloc(D.dev, bout, out_bytes + canary, "g_out")) { g_fails++; return; }
    bwrite(bdata, data.data(), data_bytes);
    bwrite(bidx, idx.data(), idx_bytes);
    bmemset(bout, 0xCD, out_bytes + canary);
    void *d_data = nullptr;
    if (A->create_desc(&d_data)) { printf("[%s] desc fail\n", label); g_fails++; return; }
    int ddims[4] = {(int)D_rows, 32, 1, 1};
    int rdesc = A->set_desc(d_data, ddims, 2, layout, DT_INT8, 0, std::string("g_data"));
    int nchunks = (int)((K + chunk - 1) / chunk);
    void *d_idx[256], *d_out[256];
    memset(d_idx, 0, sizeof d_idx); memset(d_out, 0, sizeof d_out);
    void *sub = nullptr, *exec = nullptr;
    if (A->sub_create(&sub, D.dev, nullptr) || !sub) { printf("[%s] sub_create fail\n", label); g_fails++; return; }
    int rc = 0;
    for (int j = 0; j < nchunks && j < 256; j++) {
        uint32_t k0 = (uint32_t)j * chunk;
        uint32_t ck = (K - k0 < chunk) ? (K - k0) : chunk;
        int idims[4] = {(int)ck, 1, 1, 1}, odims[4] = {(int)ck, 32, 1, 1};
        void *di = nullptr, *do_ = nullptr;
        if (A->create_desc(&di) || A->set_desc(di, idims, 1, 0, DT_INT32, 0, std::string("g_idx"))) { rc = -1; break; }
        if (A->create_desc(&do_) || A->set_desc(do_, odims, 2, layout, DT_INT8, 0, std::string("g_out"))) { rc = -1; break; }
        d_idx[j] = di; d_out[j] = do_;
        rc = A->gather(D.xh, sub, 0, d_data, (void *)bdata.va, di,
                       (void *)(bidx.va + (uint64_t)k0 * 4), do_,
                       (void *)(bout.va + (uint64_t)k0 * 32));
        if (rc) break;
    }
    printf("[%s] K=%u chunk=%u nodes=%d layout=%d rdesc=%d create_rc=%d", label, K, chunk, nchunks,
           layout, rdesc, rc);
    int lr0 = -1, sr0 = -1;
    if (rc == 0) {
        midaSubgraphExecParams ep; memset(&ep, 0, sizeof ep);
        if (A->sub_instantiate(&exec, sub, &ep) || !exec) { printf(" INST_FAIL\n"); g_fails++; return; }
        LT w = launch_it(D, exec, cu, perf, timeout);
        lr0 = w.lr; sr0 = w.sr;
        printf(" lr=%d sr=%d ms=%.3f", lr0, sr0, w.t_tot);
        std::vector<uint8_t> outbuf(out_bytes + canary);
        bread(bout, outbuf.data(), out_bytes + canary);
        bool canary_ok = true;
        for (uint64_t k = out_bytes; k < out_bytes + canary; k++)
            if (outbuf[k] != 0xCD) { canary_ok = false; break; }
        size_t bad = (size_t)-1, match = 0;
        for (uint32_t r = 0; r < K; r++) {
            if (!memcmp(&outbuf[(size_t)r * 32], &exp[(size_t)r * 32], 32)) match++;
            else if (bad == (size_t)-1) bad = r;
        }
        printf(" canary=%d rows=%zu/%u md5_out=%s md5_exp=%s", (int)canary_ok, match, K,
               md5_of(outbuf.data(), out_bytes).c_str(), md5_of(exp).c_str());
        if (bad != (size_t)-1) printf(" first_bad_row=%zu", bad);
        g_checks++;
        if (lr0 || sr0 || !canary_ok || match != K) g_fails++;
        if (timing && lr0 == 0 && sr0 == 0) {
            double s = 0, mn = 1e18, mx = 0; int ok = 0;
            for (int k = 0; k < iters; k++) {
                LT l = launch_it(D, exec, cu, perf, timeout);
                if (l.lr || l.sr) { printf(" TIMEOUT k=%d lr=%d sr=%d", k, l.lr, l.sr); break; }
                s += l.t_tot; if (l.t_tot < mn) mn = l.t_tot; if (l.t_tot > mx) mx = l.t_tot; ok++;
            }
            printf(" PERF cu=%d perf=%d iters=%d avg_ms=%.3f min_ms=%.3f max_ms=%.3f", cu, perf, iters,
                   ok ? s / ok : 0, ok ? mn : 0, ok ? mx : 0);
        }
    }
    printf("\n");
    fflush(stdout);
    if (exec) A->sub_exec_destroy(exec);
    if (sub) A->sub_destroy(sub);
    for (int j = 0; j < nchunks && j < 256; j++) {
        if (d_idx[j]) A->destroy_desc(d_idx[j]);
        if (d_out[j]) A->destroy_desc(d_out[j]);
    }
    if (d_data) A->destroy_desc(d_data);
    bfree(bout); bfree(bidx); bfree(bdata);
    if (D.stream) A->stream_destroy(D.stream);
    if (D.xh) A->xdestroy(D.xh);
}

static void cmd_m2() {
    printf("===== M2 concat (rank2 normal / unequal C / unequal H / timing) =====\n");
    int r2a[2][4] = {{4, 4, 1, 1}, {4, 4, 1, 1}}; int o2[4] = {4, 8, 1, 1};
    run_concat("R2_small_axis1_NHWC", 1, 2, r2a, o2, 0, DT_FLOAT, false, false, 2, false, 0, 2, 2, 1500, 2, LAYOUT_NHWC);
    run_concat("R2_small_axis1_LIN", 1, 2, r2a, o2, 0, DT_FLOAT, false, false, 1, false, 0, 2, 2, 1500, 2, 0);
    int r2b[2][4] = {{2, 4, 1, 1}, {2, 4, 1, 1}}; int o2b[4] = {4, 4, 1, 1};
    run_concat("R2_axis0_small", 0, 2, r2b, o2b, 0, DT_FLOAT, false, false, 1, false, 0, 2, 2, 1500, 2, LAYOUT_NHWC);
    int r2c[2][4] = {{130560, 4, 1, 1}, {130560, 4, 1, 1}}; int o2c[4] = {130560, 8, 1, 1};
    run_concat("R2_L1_130560_CU2P2", 1, 2, r2c, o2c, 0, DT_FLOAT, false, false, 1, true, 5, 2, 2, 3000, 2, LAYOUT_NHWC);
    run_concat("R2_L1_130560_CU1P0", 1, 2, r2c, o2c, 0, DT_FLOAT, false, false, 1, true, 5, 1, 0, 3000, 2, LAYOUT_NHWC);
    int r2d[2][4] = {{522240, 4, 1, 1}, {522240, 4, 1, 1}}; int o2d[4] = {522240, 8, 1, 1};
    run_concat("R2_L0_522240_CU2P2", 1, 2, r2d, o2d, 0, DT_FLOAT, false, false, 1, true, 5, 2, 2, 3000, 2, LAYOUT_NHWC);
    run_concat("R2_L0_522240_CU1P0", 1, 2, r2d, o2d, 0, DT_FLOAT, false, false, 1, true, 5, 1, 0, 3000, 2, LAYOUT_NHWC);
    int uc1[2][4] = {{1, 4, 6, 4}, {1, 4, 6, 8}}; int ou1[4] = {1, 4, 6, 12};
    run_concat("UC_small_4_8_to_12", 3, 2, uc1, ou1, 0, DT_FLOAT, false, false, 2, false, 0, 2, 2, 1500);
    int uc2[2][4] = {{1, 64, 64, 4}, {1, 64, 64, 8}}; int ou2[4] = {1, 64, 64, 12};
    run_concat("UC_64x64_4_8_to_12", 3, 2, uc2, ou2, 0, DT_FLOAT, false, false, 1, true, 5, 2, 2, 1500);
    int uc3[3][4] = {{1, 4, 6, 4}, {1, 4, 6, 4}, {1, 4, 6, 4}}; int ou3[4] = {1, 4, 6, 12};
    run_concat("UC_n3_small_4x3_to_12", 3, 3, uc3, ou3, 0, DT_FLOAT, false, false, 1, false, 0, 2, 2, 1500);
    int uc4[3][4] = {{1, 46, 32, 4}, {1, 46, 32, 4}, {1, 46, 32, 4}}; int ou4[4] = {1, 46, 32, 12};
    run_concat("UC_n3_46x32", 3, 3, uc4, ou4, 0, DT_FLOAT, false, false, 1, true, 5, 2, 2, 1500);
    int h1[2][4] = {{1, 4, 6, 8}, {1, 2, 6, 8}}; int ho1[4] = {1, 6, 6, 8};
    run_concat("UH_small_4p2", 1, 2, h1, ho1, 0, DT_FLOAT, true, false, 2, false, 0, 2, 2, 1500);
    int h2[2][4] = {{1, 46, 32, 8}, {1, 2, 32, 8}}; int ho2[4] = {1, 48, 32, 8};
    run_concat("UH_46x32_p2", 1, 2, h2, ho2, 0, DT_FLOAT, true, false, 1, true, 5, 2, 2, 1500);
    int h3[2][4] = {{1, 135, 240, 8}, {1, 1, 240, 8}}; int ho3[4] = {1, 136, 240, 8};
    run_concat("UH_135x240_p1", 1, 2, h3, ho3, 0, DT_FLOAT, true, false, 1, true, 1, 2, 2, 1500);
    int h4[2][4] = {{1, 136, 480, 8}, {1, 2, 480, 8}}; int ho4[4] = {1, 138, 480, 8};
    run_concat("UH_136x480_p2", 1, 2, h4, ho4, 0, DT_FLOAT, true, false, 1, true, 1, 2, 2, 1500);
    int t1[2][4] = {{1, 16, 16, 4}, {1, 16, 16, 4}}; int to1[4] = {1, 16, 16, 8};
    run_concat("T_8KB", 3, 2, t1, to1, 0, DT_FLOAT, false, false, 1, true, 10, 2, 2, 1500);
    int t2[2][4] = {{1, 46, 32, 4}, {1, 46, 32, 4}}; int to2[4] = {1, 46, 32, 8};
    run_concat("T_46KB", 3, 2, t2, to2, 0, DT_FLOAT, false, false, 1, true, 10, 2, 2, 1500);
    int t3[2][4] = {{1, 512, 512, 4}, {1, 512, 512, 4}}; int to3[4] = {1, 512, 512, 8};
    run_concat("T_8MB", 3, 2, t3, to3, 0, DT_FLOAT, false, false, 1, true, 1, 2, 2, 1500);
    printf("M2_DONE checks=%d fails=%d\n", g_checks, g_fails);
}

static void cmd_g32(int argc, char **argv) {
    printf("===== G32 gather int8 crow=32 (chunk=65536) =====\n");
    if (argc >= 3) {
        uint32_t K = (uint32_t)strtoul(argv[2], nullptr, 0);
        uint32_t chunk = argc > 3 ? (uint32_t)strtoul(argv[3], nullptr, 0) : 65536;
        int cu = argc > 4 ? atoi(argv[4]) : 2, perf = argc > 5 ? atoi(argv[5]) : 2;
        int iters = argc > 6 ? atoi(argv[6]) : 5;
        uint32_t to = argc > 7 ? (uint32_t)strtoul(argv[7], nullptr, 0) : 10000;
        int layout = argc > 8 ? atoi(argv[8]) : LAYOUT_NHWC;
        run_gather32("G32", K, chunk, cu, perf, iters, to, true, layout);
        printf("G32_DONE checks=%d fails=%d\n", g_checks, g_fails);
        return;
    }
    uint32_t ks[] = {2, 100, 65536, 65537, 261120};
    for (int i = 0; i < 5; i++) {
        char lab[32]; snprintf(lab, sizeof lab, "G32_K%u", ks[i]);
        run_gather32(lab, ks[i], 65536, 2, 2, ks[i] >= 65536 ? 5 : 3, 10000, true, LAYOUT_NHWC);
    }
    run_gather32("G32_K261120_CU1P0", 261120, 65536, 1, 0, 5, 10000, true, LAYOUT_NHWC);
    printf("G32_DONE checks=%d fails=%d\n", g_checks, g_fails);
}

// ===========================================================================
// FG3 add-on 1: n-ary rank-2 Concat (V3 e0_in: [N,8]+[N,4]+[N,4] -> [N,16])
// ===========================================================================
static void run_concat2x(const char *label, int cu, int perf, int iters, uint32_t timeout) {
    const int N = 130560;
    DevCtx D;
    if (dev_init(D)) { g_fails++; return; }
    int d8[4] = {N, 8, 1, 1}, d4[4] = {N, 4, 1, 1}, d12[4] = {N, 12, 1, 1}, d16[4] = {N, 16, 1, 1};
    std::vector<uint8_t> in0((size_t)N * 8 * 4), in1((size_t)N * 4 * 4), in2((size_t)N * 4 * 4);
    fill_pattern(in0, 101); fill_pattern(in1, 108); fill_pattern(in2, 115);
    // sequential reference: tmp=[in0,in1] (N,12), out=[tmp,in2] (N,16)
    std::vector<uint8_t> e1, exp;
    std::vector<std::vector<uint8_t>> two(2);
    two[0] = in0; two[1] = in1;
    int in2a[2][4] = {{N, 8, 1, 1}, {N, 4, 1, 1}};
    if (!expected_concat(two, 2, in2a, d12, 1, 2, e1)) { printf("[%s] ref1 fail\n", label); g_fails++; return; }
    two[0] = e1; two[1] = in2;
    int in2b[2][4] = {{N, 12, 1, 1}, {N, 4, 1, 1}};
    if (!expected_concat(two, 2, in2b, d16, 1, 2, exp)) { printf("[%s] ref2 fail\n", label); g_fails++; return; }
    uint64_t out_bytes = (uint64_t)N * 16 * 4;
    uint64_t out_n = (uint64_t)N * 16;
    Buf b0{}, b1{}, b2{}, btmp{}, bout{};
    if (balloc(D.dev, b0, in0.size(), "c2x_i0") || balloc(D.dev, b1, in1.size(), "c2x_i1") ||
        balloc(D.dev, b2, in2.size(), "c2x_i2") ||
        balloc(D.dev, btmp, (size_t)N * 12 * 4, "c2x_tmp") ||
        balloc(D.dev, bout, out_bytes + 4096, "c2x_out")) { g_fails++; return; }
    bwrite(b0, in0.data(), in0.size());
    bwrite(b1, in1.data(), in1.size());
    bwrite(b2, in2.data(), in2.size());
    bmemset(bout, 0xCD, out_bytes + 4096);
    void *di0 = nullptr, *di1 = nullptr, *di2 = nullptr, *dtmp = nullptr, *do_ = nullptr;
    if (A->create_desc(&di0) || A->create_desc(&di1) || A->create_desc(&di2) ||
        A->create_desc(&dtmp) || A->create_desc(&do_) ||
        A->set_desc(di0, d8, 2, LAYOUT_NHWC, DT_FLOAT, 0, std::string("c2x_i0")) ||
        A->set_desc(di1, d4, 2, LAYOUT_NHWC, DT_FLOAT, 0, std::string("c2x_i1")) ||
        A->set_desc(di2, d4, 2, LAYOUT_NHWC, DT_FLOAT, 0, std::string("c2x_i2")) ||
        A->set_desc(dtmp, d12, 2, LAYOUT_NHWC, DT_FLOAT, 0, std::string("c2x_tmp")) ||
        A->set_desc(do_, d16, 2, LAYOUT_NHWC, DT_FLOAT, 0, std::string("c2x_out"))) {
        printf("[%s] desc fail\n", label); g_fails++; return;
    }
    void *sub = nullptr, *exec = nullptr;
    if (A->sub_create(&sub, D.dev, nullptr) || !sub) { printf("[%s] sub_create fail\n", label); g_fails++; return; }
    void *id1[2] = {di0, di1};
    void *ip1[2] = {(void *)b0.va, (void *)b1.va};
    int rc1 = A->concat(D.xh, sub, 1, dtmp, (void *)btmp.va, id1, ip1, 2, 0);
    void *id2[2] = {dtmp, di2};
    void *ip2[2] = {(void *)btmp.va, (void *)b2.va};
    int rc2 = A->concat(D.xh, sub, 1, do_, (void *)bout.va, id2, ip2, 2, 0);
    printf("[%s] chain2x2 rc1=%d rc2=%d", label, rc1, rc2);
    int lr0 = -1;
    if (rc1 == 0 && rc2 == 0) {
        midaSubgraphExecParams ep; memset(&ep, 0, sizeof ep);
        if (A->sub_instantiate(&exec, sub, &ep) || !exec) { printf(" INST_FAIL\n"); g_fails++; }
        else {
            LT l = launch_it(D, exec, cu, perf, timeout);
            lr0 = l.lr ? l.lr : l.sr;
            std::vector<uint8_t> outbuf(out_bytes + 4096);
            bread(bout, outbuf.data(), outbuf.size());
            bool canary_ok = true;
            for (size_t k = out_bytes; k < out_bytes + 4096; k++)
                if (outbuf[k] != 0xCD) { canary_ok = false; break; }
            std::string mo = md5_of(outbuf.data(), (size_t)out_bytes), me = md5_of(exp.data(), exp.size());
            uint64_t match = 0; size_t bad = (size_t)-1;
            for (uint64_t j = 0; j < out_n; j++)
                if (!memcmp(&outbuf[j * 4], &exp[j * 4], 4)) match++;
                else if (bad == (size_t)-1) bad = (size_t)j;
            printf(" lr=%d sr=%d canary_ok=%d md5_out=%s md5_exp=%s match_elems=%llu/%llu",
                   lr0, l.lr ? l.lr : l.sr, (int)canary_ok, mo.c_str(), me.c_str(),
                   (unsigned long long)match, (unsigned long long)out_n);
            if (bad != (size_t)-1) printf(" first_bad_elem=%zu", bad);
            g_checks++;
            if (lr0 || !canary_ok || match != out_n || mo != me) g_fails++;
            if (lr0 == 0) {
                LT w = launch_it(D, exec, cu, perf, timeout);
                double s = 0, mn = 1e18, mx = 0; int ok = 0;
                for (int k = 0; k < iters; k++) {
                    LT t = launch_it(D, exec, cu, perf, timeout);
                    if (t.lr || t.sr) { printf(" PERF_TIMEOUT k=%d lr=%d sr=%d", k, t.lr, t.sr); break; }
                    s += t.t_tot; if (t.t_tot < mn) mn = t.t_tot; if (t.t_tot > mx) mx = t.t_tot; ok++;
                }
                bread(bout, outbuf.data(), outbuf.size());
                if (memcmp(outbuf.data(), exp.data(), (size_t)out_bytes)) g_fails++;
                printf(" warm_ms=%.3f PERF cu=%d perf=%d iters=%d avg_ms=%.3f min_ms=%.3f max_ms=%.3f",
                       w.t_tot, cu, perf, iters, ok ? s / ok : 0, ok ? mn : 0, ok ? mx : 0);
            }
            printf("\n");
            fflush(stdout);
        }
    } else {
        printf(" (create rejected)\n");
        g_checks++; g_fails++;
    }
    if (exec) A->sub_exec_destroy(exec);
    if (sub) A->sub_destroy(sub);
    if (di0) A->destroy_desc(di0);
    if (di1) A->destroy_desc(di1);
    if (di2) A->destroy_desc(di2);
    if (dtmp) A->destroy_desc(dtmp);
    if (do_) A->destroy_desc(do_);
    bfree(b0); bfree(b1); bfree(b2); bfree(btmp); bfree(bout);
    if (D.stream) A->stream_destroy(D.stream);
    if (D.xh) A->xdestroy(D.xh);
}

static void cmd_m3() {
    printf("===== M3 n-ary rank2 Concat (V3 e0_in, NHWC FLOAT) =====\n");
    const int N = 130560;
    // small sanity
    {
        int a3[3][4] = {{16, 8, 1, 1}, {16, 4, 1, 1}, {16, 4, 1, 1}};
        int o3[4] = {16, 16, 1, 1};
        run_concat("M3s_n3_8416", 1, 3, a3, o3, 0, DT_FLOAT, false, false, 2, false, 0, 2, 2, 1500, 2);
        int b3[3][4] = {{16, 4, 1, 1}, {16, 4, 1, 1}, {16, 8, 1, 1}};
        run_concat("M3s_n3_448", 1, 3, b3, o3, 0, DT_FLOAT, false, false, 2, false, 0, 2, 2, 1500, 2);
        int c4[4][4] = {{16, 8, 1, 1}, {16, 8, 1, 1}, {16, 8, 1, 1}, {16, 8, 1, 1}};
        int o4[4] = {16, 32, 1, 1};
        run_concat("M3s_n4_8x4", 1, 4, c4, o4, 0, DT_FLOAT, false, false, 2, false, 0, 2, 2, 1500, 2);
    }
    // big N=130560
    {
        int a3[3][4] = {{N, 8, 1, 1}, {N, 4, 1, 1}, {N, 4, 1, 1}};
        int o3[4] = {N, 16, 1, 1};
        run_concat("M3_n3_8416_CU2P2", 1, 3, a3, o3, 0, DT_FLOAT, false, true, 1, true, 5, 2, 2, 10000, 2);
        run_concat("M3_n3_8416_CU4P2", 1, 3, a3, o3, 0, DT_FLOAT, false, true, 1, true, 5, 4, 2, 10000, 2);
        int b3[3][4] = {{N, 4, 1, 1}, {N, 4, 1, 1}, {N, 8, 1, 1}};
        run_concat("M3_n3_448_CU2P2", 1, 3, b3, o3, 0, DT_FLOAT, false, true, 1, true, 5, 2, 2, 10000, 2);
        run_concat("M3_n3_448_CU4P2", 1, 3, b3, o3, 0, DT_FLOAT, false, true, 1, true, 5, 4, 2, 10000, 2);
        int c4[4][4] = {{N, 8, 1, 1}, {N, 8, 1, 1}, {N, 8, 1, 1}, {N, 8, 1, 1}};
        int o4[4] = {N, 32, 1, 1};
        run_concat("M3_n4_8x4_CU2P2", 1, 4, c4, o4, 0, DT_FLOAT, false, true, 1, true, 5, 2, 2, 10000, 2);
        run_concat("M3_n4_8x4_CU4P2", 1, 4, c4, o4, 0, DT_FLOAT, false, true, 1, true, 5, 4, 2, 10000, 2);
        int p2[2][4] = {{N, 8, 1, 1}, {N, 4, 1, 1}};
        int op12[4] = {N, 12, 1, 1};
        run_concat("M3_n2_84_CU2P2", 1, 2, p2, op12, 0, DT_FLOAT, false, true, 1, true, 5, 2, 2, 10000, 2);
        run_concat("M3_n2_84_CU4P2", 1, 2, p2, op12, 0, DT_FLOAT, false, true, 1, true, 5, 4, 2, 10000, 2);
    }
    // two-node n=2 chain comparison
    run_concat2x("M3_chain2x2_CU2P2", 2, 2, 5, 10000);
    run_concat2x("M3_chain2x2_CU4P2", 4, 2, 5, 10000);
    printf("M3_DONE checks=%d fails=%d\n", g_checks, g_fails);
}

// ===========================================================================
// FG3 add-on 2: ScatterNd single-node D2S permutation (int8 NHWC)
//   base/output [1,H,W,C] i8 NHWC, updates [K,C] i8, indices [K,3] i32 (b,h,w)
//   output pixel p=(h*W+w) receives updates row k for k->p bijection.
// ===========================================================================
static void run_scatter_d2s(const char *label, int H, int W, int C, bool inplace,
                            int upd_layout, bool idx_rank3, int cu, int perf,
                            int iters, uint32_t timeout) {
    uint64_t K = (uint64_t)H * W;
    int CU = C;
    DevCtx D;
    if (dev_init(D)) { g_fails++; return; }
    uint64_t mult = 1000003ull % K; if (!mult) mult = 1;
    for (;;) {
        uint64_t a = mult, b = K;
        while (b) { uint64_t t = a % b; a = b; b = t; }
        if (a == 1) break;
        mult--;
    }
    uint64_t upd_bytes = K * (uint64_t)CU;
    std::vector<uint8_t> upd((size_t)upd_bytes);
    for (uint64_t i = 0; i < upd_bytes; i++)
        upd[i] = (uint8_t)((i * 131 + (i / 16) * 17 + 23) & 0xff);
    std::vector<int32_t> idx((size_t)K * 3);
    std::vector<uint8_t> exp((size_t)upd_bytes);
    for (uint64_t k = 0; k < K; k++) {
        uint64_t p = (k * mult) % K;
        idx[k * 3 + 0] = 0;
        idx[k * 3 + 1] = (int32_t)(p / (uint64_t)W);
        idx[k * 3 + 2] = (int32_t)(p % (uint64_t)W);
        memcpy(&exp[p * CU], &upd[k * CU], CU);
    }
    Buf bupd{}, bidx{}, bbase{}, bout{};
    if (balloc(D.dev, bupd, upd_bytes, "s_upd") || balloc(D.dev, bidx, idx.size() * 4, "s_idx") ||
        balloc(D.dev, bout, upd_bytes + 4096, "s_out")) { g_fails++; return; }
    uint64_t base_va;
    if (inplace) base_va = bout.va;
    else {
        if (balloc(D.dev, bbase, upd_bytes, "s_base")) { g_fails++; return; }
        bmemset(bbase, 0xAA, upd_bytes);
        base_va = bbase.va;
    }
    bwrite(bupd, upd.data(), upd.size());
    bwrite(bidx, (const uint8_t *)idx.data(), idx.size() * 4);
    bmemset(bout, 0xCD, upd_bytes + 4096);
    int db[4] = {1, H, W, CU};
    void *din = nullptr, *dout = nullptr, *didx = nullptr, *dupd = nullptr;
    bool desc_ok = !A->create_desc(&din) && !A->create_desc(&dout) && !A->create_desc(&didx) &&
                   !A->create_desc(&dupd) &&
                   !A->set_desc(din, db, 4, LAYOUT_NHWC, DT_INT8, 0, std::string("s_in")) &&
                   !A->set_desc(dout, db, 4, LAYOUT_NHWC, DT_INT8, 0, std::string("s_out"));
    int upd_rank = idx_rank3 ? 3 : 2;
    if (desc_ok) {
        if (!idx_rank3) {
            int di[4] = {(int)K, 3, 1, 1}, du[4] = {(int)K, CU, 1, 1};
            if (A->set_desc(didx, di, 2, LAYOUT_LINEAR, DT_INT32, 0, std::string("s_idx")) ||
                A->set_desc(dupd, du, 2, upd_layout, DT_INT8, 0, std::string("s_upd"))) desc_ok = false;
        } else {
            int di[4] = {(int)(K / 2), 2, 3, 1}, du[4] = {(int)(K / 2), 2, CU, 1};
            if (A->set_desc(didx, di, 3, LAYOUT_LINEAR, DT_INT32, 0, std::string("s_idx")) ||
                A->set_desc(dupd, du, 3, upd_layout, DT_INT8, 0, std::string("s_upd"))) desc_ok = false;
        }
    }
    if (!desc_ok) { printf("[%s] desc fail\n", label); g_fails++; return; }
    void *sub = nullptr, *exec = nullptr;
    if (A->sub_create(&sub, D.dev, nullptr) || !sub) { printf("[%s] sub_create fail\n", label); g_fails++; return; }
    int rc = A->scatternd(D.xh, sub, din, (void *)base_va, didx, (void *)bidx.va, dupd,
                          (void *)bupd.va, dout, (void *)bout.va, 0);
    printf("[%s] scatter H=%d W=%d C=%d K=%llu upd_rank=%d upd_layout=%d inplace=%d idx_rank=%d rc=%d",
           label, H, W, CU, (unsigned long long)K, upd_rank, upd_layout, (int)inplace,
           idx_rank3 ? 3 : 2, rc);
    if (rc == 0) {
        midaSubgraphExecParams ep; memset(&ep, 0, sizeof ep);
        if (A->sub_instantiate(&exec, sub, &ep) || !exec) { printf(" INST_FAIL\n"); g_fails++; }
        else {
            LT l = launch_it(D, exec, cu, perf, timeout);
            std::vector<uint8_t> outbuf(upd_bytes + 4096);
            bread(bout, outbuf.data(), outbuf.size());
            bool canary_ok = true;
            for (size_t k = upd_bytes; k < upd_bytes + 4096; k++)
                if (outbuf[k] != 0xCD) { canary_ok = false; break; }
            uint64_t match_rows = 0, bad_row = (uint64_t)-1;
            for (uint64_t k = 0; k < K; k++)
                if (!memcmp(&outbuf[k * CU], &exp[k * CU], CU)) match_rows++;
                else if (bad_row == (uint64_t)-1) bad_row = k;
            std::string mo = md5_of(outbuf.data(), (size_t)upd_bytes);
            std::string me = md5_of(exp.data(), exp.size());
            printf(" lr=%d sr=%d canary_ok=%d match_rows=%llu/%llu md5_out=%s md5_exp=%s",
                   l.lr ? l.lr : l.sr, l.lr ? l.lr : l.sr, (int)canary_ok,
                   (unsigned long long)match_rows, (unsigned long long)K, mo.c_str(), me.c_str());
            if (bad_row != (uint64_t)-1) printf(" first_bad_row=%llu", (unsigned long long)bad_row);
            g_checks++;
            if (l.lr || l.sr || !canary_ok || match_rows != K || mo != me) g_fails++;
            if (l.lr == 0 && l.sr == 0) {
                LT w = launch_it(D, exec, cu, perf, timeout);
                double s = 0, mn = 1e18, mx = 0; int ok = 0;
                for (int k = 0; k < iters; k++) {
                    LT t = launch_it(D, exec, cu, perf, timeout);
                    if (t.lr || t.sr) { printf(" PERF_TIMEOUT k=%d lr=%d sr=%d", k, t.lr, t.sr); break; }
                    s += t.t_tot; if (t.t_tot < mn) mn = t.t_tot; if (t.t_tot > mx) mx = t.t_tot; ok++;
                }
                bread(bout, outbuf.data(), outbuf.size());
                std::string mf = md5_of(outbuf.data(), (size_t)upd_bytes);
                if (mf != me) g_fails++;
                printf(" warm_ms=%.3f PERF cu=%d perf=%d iters=%d avg_ms=%.3f min_ms=%.3f max_ms=%.3f md5_final_ok=%d",
                       w.t_tot, cu, perf, iters, ok ? s / ok : 0, ok ? mn : 0, ok ? mx : 0,
                       (int)(mf == me));
            }
            printf("\n");
            fflush(stdout);
        }
    } else {
        printf(" (create rejected)\n");
        g_checks++; g_fails++;
    }
    if (exec) A->sub_exec_destroy(exec);
    if (sub) A->sub_destroy(sub);
    if (din) A->destroy_desc(din);
    if (dout) A->destroy_desc(dout);
    if (didx) A->destroy_desc(didx);
    if (dupd) A->destroy_desc(dupd);
    bfree(bupd); bfree(bidx); bfree(bbase); bfree(bout);
    if (D.stream) A->stream_destroy(D.stream);
    if (D.xh) A->xdestroy(D.xh);
}

static void cmd_s1(int argc, char **argv) {
    printf("===== S1 ScatterNd single-node D2S (int8 NHWC) =====\n");
    const char *mode = argc > 2 ? argv[2] : "small";
    int cu = argc > 3 ? atoi(argv[3]) : 4, perf = argc > 4 ? atoi(argv[4]) : 2;
    int iters = argc > 5 ? atoi(argv[5]) : 3;
    bool do_small = false, do_b0 = false, do_b1 = false, do_b2 = false, do_b3 = false;
    if (!strcmp(mode, "small")) do_small = true;
    else if (!strcmp(mode, "big0")) do_b0 = true;
    else if (!strcmp(mode, "big1")) do_b1 = true;
    else if (!strcmp(mode, "big2")) do_b2 = true;
    else if (!strcmp(mode, "big3")) do_b3 = true;
    else if (!strcmp(mode, "all")) { do_small = do_b0 = do_b1 = do_b2 = do_b3 = true; }
    else { printf("usage: s1 <small|big0|big1|big2|big3|all> [cu perf iters]\n"); return; }
    if (do_small) {
        run_scatter_d2s("S1s_sep_lin", 64, 64, 16, false, LAYOUT_LINEAR, false, 2, 2, 2, 3000);
        run_scatter_d2s("S1s_inpl_lin", 64, 64, 16, true, LAYOUT_LINEAR, false, 2, 2, 2, 3000);
    }
    if (do_b0) {
        run_scatter_d2s("S1_big_sep_lin_CU2P2", 544, 960, 16, false, LAYOUT_LINEAR, false, 2, 2, iters, 10000);
        run_scatter_d2s("S1_big_sep_lin_CU4P2", 544, 960, 16, false, LAYOUT_LINEAR, false, 4, 2, iters, 10000);
    }
    if (do_b1) {
        run_scatter_d2s("S1_big_inpl_lin_CU2P2", 544, 960, 16, true, LAYOUT_LINEAR, false, 2, 2, iters, 10000);
        run_scatter_d2s("S1_big_inpl_lin_CU4P2", 544, 960, 16, true, LAYOUT_LINEAR, false, 4, 2, iters, 10000);
    }
    if (do_b2) {
        run_scatter_d2s("S1_big_sep_nhwc_upd", 544, 960, 16, false, LAYOUT_NHWC, false, cu, perf, iters, 10000);
    }
    if (do_b3) {
        run_scatter_d2s("S1_big_sep_lin_idxr3", 544, 960, 16, false, LAYOUT_LINEAR, true, cu, perf, iters, 10000);
    }
    printf("S1_DONE checks=%d fails=%d\n", g_checks, g_fails);
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <m2|g32|md5test|small|big|perf|all|m3|s1> [args]\n", argv[0]); return 1; }
    const char *c = argv[1];
    if (!strcmp(c, "m3")) { load_libs(); cmd_m3(); return g_fails ? 1 : 0; }
    if (!strcmp(c, "s1")) { load_libs(); cmd_s1(argc, argv); return g_fails ? 1 : 0; }
    if (!strcmp(c, "m2")) { load_libs(); cmd_m2(); return g_fails ? 1 : 0; }
    if (!strcmp(c, "g32")) { load_libs(); cmd_g32(argc, argv); return g_fails ? 1 : 0; }
    if (!strcmp(c, "md5test")) {
        const char *s = "abc";
        MD5 m; m.update((const uint8_t *)s, 3);
        printf("md5(abc)=%s\n", m.hex().c_str());
        std::vector<uint8_t> v; fill_pattern(v, 17);
        printf("pattern(seed17,size=%zu) md5=%s\n", v.size(), md5_of(v).c_str());
        return 0;
    }
    if (!strcmp(c, "small")) { cmd_small(); return g_fails ? 1 : 0; }
    if (!strcmp(c, "big")) { cmd_big(); return g_fails ? 1 : 0; }
    if (!strcmp(c, "cases")) { cmd_cases(); return g_fails ? 1 : 0; }
    if (!strcmp(c, "sweep")) { cmd_sweep(); return g_fails ? 1 : 0; }
    if (!strcmp(c, "perf")) { cmd_perf(); return g_fails ? 1 : 0; }
    if (!strcmp(c, "all")) {
        load_libs();
        cmd_small();
        cmd_big();
        cmd_perf();
        printf("ALL_DONE checks=%d fails=%d\n", g_checks, g_fails);
        return g_fails ? 1 : 0;
    }
    fprintf(stderr, "unknown cmd %s\n", c);
    return 1;
}
