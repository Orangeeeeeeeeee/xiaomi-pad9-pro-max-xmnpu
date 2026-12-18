// xmnpu_elf_run.cpp - generic .mida ELF-file loader + raw mida kernel-node runner.
//
// Loads an arbitrary ELF file from disk through libxnumd's midaModuleLoadData
// (no libxnnl / no embedded ELF index lookup), gets a kernel function with
// midaModuleGetFunction, builds a raw mida graph with a single kernel node,
// launches it on the stream and prints rc / timing / buffer results.
//
// Usage:
//   xmnpu_elf_run --elf FILE --kernel NAME [--arg SPEC]... [options]
//   xmnpu_elf_run --selftest [--elf-dir DIR] [--self-kernel NAME]
//
// --arg SPEC forms (order == kernel parameter order):
//   ptr:NAME:SIZE[:init]   allocate buffer (if new) and pass 8-byte device VA
//   ptr:NAME               pass device VA of a previously declared buffer
//   u32:VAL                4-byte inline scalar (xparam type 0)
//   u64:VAL                8-byte inline scalar (xparam type 0)
//   va:NAME                device VA of an existing buffer as 8-byte scalar
//   tma:BUF:FMT:GID:WxR    raw 64-byte TMA descriptor (xparam type 1),
//                          p1={W,R,1} p2={W,R,1,1} p3={W,R,1,1}
//   tma:BUF:FMT:GID:P1:P2:P3  explicit p1(3),p2(4),p3(4) comma lists
//   raw:HEX[:TYPE]         raw struct bytes (xparam type TYPE, default len>8?1:0)
//
// --buf NAME:SIZE[:init]   declare a buffer without adding a kernel parameter.
//                          init: zero (default) | in (pattern) | out (0x55 sentinel)
// --in-file NAME:PATH      load file bytes into buffer (after allocation)
// --write  NAME[:OFF]:HEX  write literal hex bytes into buffer at OFFSET
// --out-file NAME:PATH     dump full buffer after run
// --dump NAME[:N]          hex dump first N bytes (default 64) after run
//
// Options:
//   --dispatch N[,N2,N3]   dispatchDim (default 1,1,1)
//   --block N[,N2,N3]      thdblkDim   (default 128,1,1)
//   --grid N[,N2,N3]       gridDim     (default 1,1,1)
//   --shared BYTES         sharedMemBytes (default 0x20000)
//   --interleave N         xnode.interleave (default 1)
//   --traversal N          xnode.traversal  (default 1)
//   --iters N              launch iterations (default 1)
//   --mem-flag N           midaMemoryAlloc flag (default 5)
//   --tma-tflags N         bit0 sets word0 bit22 (default 0; keep 0 on O3!)
//   --lib PATH             libxnumd path (default $XNUMD_LIB or /vendor/lib64/libxnumd.so)
//   --elf-dir DIR          selftest ELF directory (default /data/local/tmp/fsr4_npu/xmnpu)
//   --self-kernel NAME     run only this selftest (dqadd|dqquant|copy|demoadd)
//   --verbose              extra logs
//
// Buffer init pattern for "in": byte i = (i*37 + 11) & 0xff (deterministic).
// "out" buffers are pre-filled with 0x55 so changed-byte count is meaningful.
//
// Kernel ABI notes (tools/kernel_abi.py + notes/xnnl-reverse.md):
//   * xparam {data,size,type}: type 0 = inline value/pointer, type 1 = struct
//     memcpy (e.g. 64-byte TMA descriptor).
//   * Raw kernel node launch: midaGraphCreate -> midaGraphAddKernelNode ->
//     midaGraphInstantiate -> midaStreamLaunchGraphAsync -> midaStreamSynchronize
//     -> midaDeviceSynchronize.  No midaSubgraph is needed for this path.
//   * Every allocation is followed immediately by midaMemoryCacheStart+End to
//     clean dirty cache lines left by the dmabuf allocator; CPU writes/reads are
//     bracketed by CacheStart/CacheEnd.
//   * TMA word0 bit22 (0x400000) must be 0 on this firmware; bit22=1 (what the
//     xnnl planner emits) makes DequantAdd/Quant silently not write output.

#include <dlfcn.h>
#include <time.h>

#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <utility>
#include <vector>

struct midaDeviceConfig {
    uint32_t type, reserved04, mode, flag, count, dsmem_large, power_policy;
};
struct midaStreamConfig {
    uint32_t priority, type;
    uint8_t drm_protect, pad[3];
};

struct xparam {
    void *data;
    uint32_t size;
    uint32_t type;
};
struct xnode {
    uint32_t dispatchDim[3], thdblkDim[3], baseThdblkId[3], gridDim[3];
    uint32_t sharedMemBytes, reserved34;
    void *func;
    xparam *params;
    uint32_t subGridId, gridId, interleave, traversal;
};

struct api_t {
    int (*device_get)(void **, int, midaDeviceConfig *);
    int (*mem_alloc)(void **, void *, uint64_t, uint32_t, uint32_t, const char *);
    int (*mem_free)(void *);
    void *(*mem_ptr)(void *);
    uint64_t (*mem_va)(void *);
    int (*mem_cache_start)(void *);
    int (*mem_cache_end)(void *);
    int (*stream_create)(void **, void *, midaStreamConfig *);
    int (*stream_sync)(void *);
    int (*dev_sync)(void *);
    int (*mod_load)(void **, void *, const void *, uint32_t);
    int (*mod_fn)(void **, void *, const char *);
    int (*g_create)(void **, void *);
    int (*g_add)(void **, void *, void **, uint32_t, void *);
    int (*g_inst)(void **, void *);
    int (*g_launch)(void *, void *, void *);
    int (*g_exec_destroy)(void *);
    int (*g_destroy)(void *);
    int (*mod_unload)(void *);
};
static api_t *A = nullptr;
static void *g_hnumd = nullptr;
static bool g_verbose = false;

template <typename T>
static void need(void *lib, T &fn, const char *name) {
    fn = reinterpret_cast<T>(dlsym(lib, name));
    if (!fn) {
        fprintf(stderr, "missing symbol %s\n", name);
        exit(2);
    }
}
static void load_lib(const char *path) {
    const char *p = path && *path ? path : getenv("XNUMD_LIB");
    if (!p || !*p) p = "/vendor/lib64/libxnumd.so";
    g_hnumd = dlopen(p, RTLD_NOW | RTLD_GLOBAL);
    if (!g_hnumd) {
        fprintf(stderr, "dlopen %s: %s\n", p, dlerror());
        exit(2);
    }
    if (g_verbose) printf("dlopen %s ok\n", p);
}
static void bind_api() {
    A = (api_t *)calloc(1, sizeof(api_t));
    need(g_hnumd, A->device_get, "midaDeviceGet");
    need(g_hnumd, A->mem_alloc, "midaMemoryAlloc");
    need(g_hnumd, A->mem_free, "midaMemoryFree");
    need(g_hnumd, A->mem_ptr, "midaMemoryGetPtr");
    need(g_hnumd, A->mem_va, "midaMemoryGetDeviceVa");
    need(g_hnumd, A->mem_cache_start, "midaMemoryCacheStart");
    need(g_hnumd, A->mem_cache_end, "midaMemoryCacheEnd");
    need(g_hnumd, A->stream_create, "midaStreamCreate");
    need(g_hnumd, A->stream_sync, "midaStreamSynchronize");
    need(g_hnumd, A->dev_sync, "midaDeviceSynchronize");
    need(g_hnumd, A->mod_load, "midaModuleLoadData");
    need(g_hnumd, A->mod_fn, "midaModuleGetFunction");
    need(g_hnumd, A->g_create, "midaGraphCreate");
    need(g_hnumd, A->g_add, "midaGraphAddKernelNode");
    need(g_hnumd, A->g_inst, "midaGraphInstantiate");
    need(g_hnumd, A->g_launch, "midaStreamLaunchGraphAsync");
    A->g_exec_destroy = reinterpret_cast<int (*)(void *)>(dlsym(g_hnumd, "midaGraphExecDestroy"));
    A->g_destroy = reinterpret_cast<int (*)(void *)>(dlsym(g_hnumd, "midaGraphDestroy"));
    A->mod_unload = reinterpret_cast<int (*)(void *)>(dlsym(g_hnumd, "midaModuleUnload"));
}
static double now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}

// ---- TMA descriptor builder (matches xnnl planner bytes, minus bit22) -------
// Layout (64 bytes):
//   [0..3]   word0 = (fmt&7) | (3<<3) | (gid<<5) | (1<<26) | [tflags&1 ? 0x400000 : 0]
//   [8..19]  u16 p1[0..2], p2[0..2]
//   [20]     p2[3] & 0xff
//   [21..26] VA 40-bit: p24(va & 0xffffff), p16((va>>24) & 0xffff)
//   [26..31] u16 p3[0..2]
//   [32..33] p3[3] twice
//   [34..39] u16 p3[0..2] again
// fmt: 3 = 4B (f32), 2 = 2B (f16/i16), 1 = 1B (i8).  Keep tflags=0 on O3.
static void build_tma(uint64_t va, uint32_t fmt, const uint32_t p1[3], const uint32_t p2[4],
                      const uint32_t p3[4], uint16_t gid, int tflags, uint8_t out[64]) {
    memset(out, 0, 64);
    auto p16 = [&](int off, uint32_t v) {
        out[off] = (uint8_t)(v & 0xff);
        out[off + 1] = (uint8_t)((v >> 8) & 0xff);
    };
    auto p24 = [&](int off, uint32_t v) {
        out[off] = (uint8_t)(v & 0xff);
        out[off + 1] = (uint8_t)((v >> 8) & 0xff);
        out[off + 2] = (uint8_t)((v >> 16) & 0xff);
    };
    uint32_t w0 = (fmt & 7u) | (3u << 3) | (((uint32_t)gid & 0xffffu) << 5) | (1u << 26);
    if (tflags & 1) w0 |= 0x00400000u;
    out[0] = (uint8_t)(w0 & 0xff);
    out[1] = (uint8_t)((w0 >> 8) & 0xff);
    out[2] = (uint8_t)((w0 >> 16) & 0xff);
    out[3] = (uint8_t)((w0 >> 24) & 0xff);
    p16(8, p1[0]);
    p16(10, p1[1]);
    p16(12, p1[2]);
    p16(14, p2[0]);
    p16(16, p2[1]);
    p16(18, p2[2]);
    out[20] = (uint8_t)(p2[3] & 0xff);
    uint64_t v = va & 0xffffffffffULL;
    p24(21, (uint32_t)(v & 0xffffff));
    p16(24, (uint32_t)((v >> 24) & 0xffff));
    p16(26, p3[0]);
    p16(28, p3[1]);
    p16(30, p3[2]);
    out[32] = (uint8_t)(p3[3] & 0xff);
    out[33] = (uint8_t)(p3[3] & 0xff);
    p16(34, p3[0]);
    p16(36, p3[1]);
    p16(38, p3[2]);
}

// ---- runtime / buffers ------------------------------------------------------
struct Rt {
    void *dev = nullptr;
    void *stream = nullptr;
    void *mod = nullptr;
};

struct Buffer {
    std::string name;
    void *mem = nullptr;
    void *cpu = nullptr;
    uint64_t va = 0;
    uint64_t size = 0;  // requested size (bytes)
    int init = 0;       // 0 zero, 1 pattern, 2 sentinel(0x55)
};
static std::vector<Buffer> g_bufs;

static void die(const char *msg, const std::string &arg = std::string()) {
    fprintf(stderr, "error: %s%s%s\n", msg, arg.empty() ? "" : " ", arg.c_str());
    exit(1);
}
static void fill_pattern(void *p, uint64_t n) {
    uint8_t *b = (uint8_t *)p;
    for (uint64_t i = 0; i < n; i++) b[i] = (uint8_t)((i * 37u + 11u) & 0xffu);
}
static int rt_init(Rt &rt) {
    midaDeviceConfig dcfg;
    memset(&dcfg, 0, sizeof dcfg);
    int rc = A->device_get(&rt.dev, 0, &dcfg);
    printf("midaDeviceGet -> %d dev=%p (type=%u mode=%u flag=%u count=%u)\n", rc, rt.dev,
           dcfg.type, dcfg.mode, dcfg.flag, dcfg.count);
    if (rc || !rt.dev) return 3;
    midaStreamConfig scfg;
    memset(&scfg, 0, sizeof scfg);
    scfg.type = 1;
    rc = A->stream_create(&rt.stream, rt.dev, &scfg);
    printf("midaStreamCreate -> %d stream=%p\n", rc, rt.stream);
    if (rc || !rt.stream) return 3;
    return 0;
}
static int alloc_buffer(Rt &rt, Buffer &b, const std::string &name, uint64_t size, int init,
                        int mem_flag) {
    b = Buffer();
    b.name = name;
    b.size = size;
    b.init = init;
    uint64_t want = (size + 0xfff) & ~0xfffull;
    if (!want) want = 0x1000;
    int rc = A->mem_alloc(&b.mem, rt.dev, want, (uint32_t)mem_flag, 0, name.c_str());
    if (rc || !b.mem) {
        fprintf(stderr, "midaMemoryAlloc(%s,%llu) -> %d\n", name.c_str(),
                (unsigned long long)want, rc);
        return -1;
    }
    // Critical: clean dirty cache lines left by the dmabuf allocator immediately.
    A->mem_cache_start(b.mem);
    A->mem_cache_end(b.mem);
    b.cpu = A->mem_ptr(b.mem);
    b.va = A->mem_va(b.mem);
    if (!b.cpu || !b.va) {
        fprintf(stderr, "alloc(%s): cpu=%p va=0x%llx\n", name.c_str(), b.cpu,
                (unsigned long long)b.va);
        return -1;
    }
    A->mem_cache_start(b.mem);
    if (init == 1)
        fill_pattern(b.cpu, size);
    else if (init == 2)
        memset(b.cpu, 0x55, size);
    else
        memset(b.cpu, 0, size);
    A->mem_cache_end(b.mem);
    printf("alloc %-10s req=%llu alloc=%llu va=0x%llx init=%d\n", name.c_str(),
           (unsigned long long)size, (unsigned long long)want, (unsigned long long)b.va, init);
    return 0;
}
static Buffer *find_buf(const std::string &name) {
    for (auto &b : g_bufs)
        if (b.name == name) return &b;
    return nullptr;
}
static int alloc_new(Rt &rt, const std::string &name, uint64_t size, int init, int mem_flag) {
    if (find_buf(name)) {
        fprintf(stderr, "duplicate buffer name %s\n", name.c_str());
        return -1;
    }
    Buffer b;
    int rc = alloc_buffer(rt, b, name, size, init, mem_flag);
    if (rc) return rc;
    g_bufs.push_back(b);
    return 0;
}
static void cpu_write(Buffer &b, const void *src, uint64_t n, uint64_t off = 0) {
    A->mem_cache_start(b.mem);
    memcpy((uint8_t *)b.cpu + off, src, n);
    A->mem_cache_end(b.mem);
}
static void cpu_read(Buffer &b, void *dst, uint64_t n, uint64_t off = 0) {
    A->mem_cache_start(b.mem);
    memcpy(dst, (uint8_t *)b.cpu + off, n);
    A->mem_cache_end(b.mem);
}
static void flush_all() {
    for (auto &b : g_bufs)
        if (b.mem) A->mem_cache_end(b.mem);
}
static void free_all() {
    for (auto &b : g_bufs)
        if (b.mem) A->mem_free(b.mem);
    g_bufs.clear();
}
static uint64_t fnv64(const uint8_t *p, uint64_t n) {
    uint64_t h = 1469598103934665603ULL;
    for (uint64_t i = 0; i < n; i++) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

// ---- ELF loading ------------------------------------------------------------
static int load_kernel_file(Rt &rt, const std::string &path, const std::string &kernel,
                            void **fn_out, std::vector<uint8_t> &elf) {
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) {
        fprintf(stderr, "cannot open ELF %s\n", path.c_str());
        return 5;
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0) {
        fclose(f);
        fprintf(stderr, "empty ELF %s\n", path.c_str());
        return 5;
    }
    elf.resize((size_t)sz);
    size_t got = fread(elf.data(), 1, (size_t)sz, f);
    fclose(f);
    if (got != (size_t)sz) {
        fprintf(stderr, "short read %zu/%ld on %s\n", got, sz, path.c_str());
        return 5;
    }
    printf("elf file: %s size=%zu magic=%02x %02x %02x %02x\n", path.c_str(), elf.size(),
           elf[0], elf[1], elf[2], elf[3]);
    if (elf.size() < 64 || elf[0] != 0x7f || elf[1] != 'E' || elf[2] != 'L' || elf[3] != 'F') {
        fprintf(stderr, "not an ELF file: %s\n", path.c_str());
        return 5;
    }
    void *mod = nullptr;
    int rc = A->mod_load(&mod, rt.dev, elf.data(), (uint32_t)elf.size());
    printf("midaModuleLoadData -> %d mod=%p\n", rc, mod);
    if (rc || !mod) return 5;
    rt.mod = mod;
    void *fn = nullptr;
    rc = A->mod_fn(&fn, mod, kernel.c_str());
    printf("midaModuleGetFunction(%s) -> %d fn=%p\n", kernel.c_str(), rc, fn);
    if (rc || !fn) return 5;
    *fn_out = fn;
    return 0;
}
static void unload_mod(Rt &rt) {
    if (rt.mod && A->mod_unload) A->mod_unload(rt.mod);
    rt.mod = nullptr;
}

// ---- graph launch -----------------------------------------------------------
static int run_graph(Rt &rt, xnode &np, int iters, double *avg_ms_out) {
    void *graph = nullptr, *node = nullptr, *exec = nullptr;
    int rc = A->g_create(&graph, rt.dev);
    printf("midaGraphCreate -> %d graph=%p\n", rc, graph);
    int rc2 = rc ? rc : A->g_add(&node, graph, nullptr, 0, &np);
    printf("midaGraphAddKernelNode -> %d node=%p\n", rc2, node);
    int rc3 = rc2 ? rc2 : A->g_inst(&exec, graph);
    printf("midaGraphInstantiate -> %d exec=%p\n", rc3, exec);
    if (rc3) {
        if (graph && A->g_destroy) A->g_destroy(graph);
        return 7;
    }
    flush_all();
    int fail = 0;
    double sum = 0;
    for (int it = 0; it < iters; it++) {
        double t0 = now_ms();
        int lrc = A->g_launch(exec, nullptr, rt.stream);
        int src = lrc == 0 ? A->stream_sync(rt.stream) : lrc;
        int drc = (lrc == 0 && src == 0) ? A->dev_sync(rt.dev) : (src ? src : lrc);
        double dt = now_ms() - t0;
        sum += dt;
        printf("LaunchGraphAsync=%d StreamSync=%d DeviceSync=%d (%.3f ms)\n", lrc, src, drc, dt);
        if (lrc || src || drc) {
            fail = 1;
            break;
        }
    }
    if (avg_ms_out) *avg_ms_out = iters > 0 ? sum / iters : 0;
    if (A->g_exec_destroy) A->g_exec_destroy(exec);
    if (A->g_destroy) A->g_destroy(graph);
    return fail ? 8 : 0;
}

// ---- CLI structures ---------------------------------------------------------
struct BufSpec {
    std::string name;
    uint64_t size = 0;
    int init = 0;
};
struct PendingArg {
    int kind = 0;  // 0 ptr, 1 u32, 2 u64, 3 va, 4 tma, 5 raw
    std::string name;
    uint64_t val = 0;
    uint32_t u32v = 0;
    uint32_t fmt = 0, gid = 0;
    uint32_t p1[3] = {1, 1, 1}, p2[4] = {1, 1, 1, 1}, p3[4] = {1, 1, 1, 1};
    std::vector<uint8_t> raw;
    int raw_type = 0;
};
struct Arg {
    uint32_t type = 0;
    std::vector<uint8_t> blob;
};
struct WriteOp {
    std::string name;
    uint64_t off = 0;
    std::vector<uint8_t> bytes;
};
struct FileOp {
    std::string name, path;
};

static bool parse_u64(const std::string &s, uint64_t *out) {
    if (s.empty()) return false;
    char *end = nullptr;
    errno = 0;
    unsigned long long v = strtoull(s.c_str(), &end, 0);
    if (errno || end == s.c_str() || *end) return false;
    *out = (uint64_t)v;
    return true;
}
static bool parse_u32(const std::string &s, uint32_t *out) {
    uint64_t v;
    if (!parse_u64(s, &v)) return false;
    *out = (uint32_t)v;
    return true;
}
static bool parse_hex_bytes(const std::string &s, std::vector<uint8_t> &out) {
    if (s.size() % 2) return false;
    out.clear();
    for (size_t i = 0; i < s.size(); i += 2) {
        auto hv = [](char c) -> int {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'a' && c <= 'f') return c - 'a' + 10;
            if (c >= 'A' && c <= 'F') return c - 'A' + 10;
            return -1;
        };
        int hi = hv(s[i]), lo = hv(s[i + 1]);
        if (hi < 0 || lo < 0) return false;
        out.push_back((uint8_t)((hi << 4) | lo));
    }
    return true;
}
static std::vector<std::string> split(const std::string &s, char sep) {
    std::vector<std::string> out;
    size_t st = 0;
    for (;;) {
        size_t p = s.find(sep, st);
        if (p == std::string::npos) {
            out.push_back(s.substr(st));
            break;
        }
        out.push_back(s.substr(st, p - st));
        st = p + 1;
    }
    return out;
}
static bool parse_dims(const std::string &s, uint32_t d[3]) {
    auto t = split(s, ',');
    if (t.empty() || t.size() > 3) return false;
    d[0] = d[1] = d[2] = 1;
    for (size_t i = 0; i < t.size(); i++) {
        uint32_t v;
        if (!parse_u32(t[i], &v)) return false;
        d[i] = v;
    }
    return true;
}
static bool parse_u32_list(const std::string &s, uint32_t *out, int n) {
    auto t = split(s, ',');
    if ((int)t.size() != n) return false;
    for (int i = 0; i < n; i++) {
        if (!parse_u32(t[i], &out[i])) return false;
    }
    return true;
}
static int parse_init_flag(const std::string &s) {
    if (s == "in" || s == "inout" || s == "pattern") return 1;
    if (s == "out" || s == "sentinel") return 2;
    if (s == "zero" || s == "none" || s.empty()) return 0;
    return -1;
}
static void add_buf_spec(std::vector<BufSpec> &specs, const std::string &name, uint64_t size,
                         int init) {
    for (auto &b : specs) {
        if (b.name == name) {
            if (b.size != size) die("buffer redeclared with different size:", name);
            if (init) b.init = init;
            return;
        }
    }
    BufSpec b;
    b.name = name;
    b.size = size;
    b.init = init;
    specs.push_back(b);
}

// ---- selftest helpers -------------------------------------------------------
static int selftest_dqadd(const std::string &dir, Rt &rt, int mem_flag);
static int selftest_dqquant(const std::string &dir, Rt &rt, int mem_flag, const char *kernel,
                            int oq_dtype /*0=f32,1=f16*/, int zp_dtype /*0=s8,1=s16*/, float oq,
                            int zp);
static int selftest_copy(const std::string &dir, Rt &rt, int mem_flag);
static int selftest_demoadd(const std::string &dir, Rt &rt, int mem_flag);

static void push_tma(std::vector<Arg> &args, uint64_t va, uint32_t fmt, uint32_t gid,
                     const uint32_t p1[3], const uint32_t p2[4], const uint32_t p3[4],
                     int tflags = 0) {
    Arg a;
    a.type = 1;
    a.blob.resize(64);
    build_tma(va, fmt, p1, p2, p3, (uint16_t)gid, tflags, a.blob.data());
    args.push_back(a);
}
static void push_u32(std::vector<Arg> &args, uint32_t v) {
    Arg a;
    a.type = 0;
    a.blob.resize(4);
    memcpy(a.blob.data(), &v, 4);
    args.push_back(a);
}
static void push_u64(std::vector<Arg> &args, uint64_t v) {
    Arg a;
    a.type = 0;
    a.blob.resize(8);
    memcpy(a.blob.data(), &v, 8);
    args.push_back(a);
}
static int selftest_run(Rt &rt, const std::string &elfpath, const std::string &kernel,
                        std::vector<Arg> &args, uint32_t disp0, int iters, uint32_t block0 = 128,
                        uint32_t traversal = 1) {
    std::vector<uint8_t> elf;
    void *fn = nullptr;
    int rc = load_kernel_file(rt, elfpath, kernel, &fn, elf);
    if (rc) return rc;
    std::vector<xparam> kp(args.size());
    for (size_t i = 0; i < args.size(); i++) {
        kp[i].data = args[i].blob.empty() ? nullptr : args[i].blob.data();
        kp[i].size = (uint32_t)args[i].blob.size();
        kp[i].type = args[i].type;
    }
    xnode np;
    memset(&np, 0, sizeof np);
    np.dispatchDim[0] = disp0;
    np.dispatchDim[1] = 1;
    np.dispatchDim[2] = 1;
    np.thdblkDim[0] = block0;
    np.thdblkDim[1] = 1;
    np.thdblkDim[2] = 1;
    np.gridDim[0] = disp0;
    np.gridDim[1] = 1;
    np.gridDim[2] = 1;
    np.sharedMemBytes = 0x20000;
    np.func = fn;
    np.params = kp.data();
    np.interleave = 1;
    np.traversal = traversal;
    rc = run_graph(rt, np, iters, nullptr);
    unload_mod(rt);
    return rc;
}
static uint64_t count_changed(Buffer &b, uint8_t sentinel) {
    std::vector<uint8_t> d(b.size);
    cpu_read(b, d.data(), b.size);
    uint64_t ch = 0;
    for (uint64_t i = 0; i < b.size; i++)
        if (d[i] != sentinel) ch++;
    return ch;
}

static int selftest_dqadd(const std::string &dir, Rt &rt, int mem_flag) {
    printf("\n--- selftest: DequantAdd (elf23) ---\n");
    const int W = 8, R = 2;
    const uint64_t n = (uint64_t)W * R;
    const uint64_t bytes = n * 4 + 4096;  // same as rawdq probe
    if (alloc_new(rt, "in", bytes, 0, mem_flag) || alloc_new(rt, "scale", bytes, 0, mem_flag) ||
        alloc_new(rt, "bias", bytes, 0, mem_flag) || alloc_new(rt, "res", bytes, 0, mem_flag) ||
        alloc_new(rt, "out", bytes, 2, mem_flag)) {
        free_all();
        return 1;
    }
    Buffer *bi = find_buf("in"), *bs = find_buf("scale"), *bb = find_buf("bias"),
           *br = find_buf("res"), *bo = find_buf("out");
    std::vector<float> in(bytes / 4, 0.0f), sc(bytes / 4, 0.0f), bi32(bytes / 4, 0.0f);
    std::vector<__fp16> re(bytes / 2, (__fp16)0);
    for (uint64_t i = 0; i < n; i++) in[i] = 0.25f * (float)((int)(i % 33) - 16);
    for (int c = 0; c < W; c++) {
        sc[c] = 1.0f + 0.25f * (float)(c % 5);
        bi32[c] = -0.5f + 0.125f * (float)(c % 7);
    }
    for (uint64_t i = 0; i < n; i++) re[i] = (__fp16)(0.25f * (float)((int)(i % 17) - 8));
    cpu_write(*bi, in.data(), bytes);
    cpu_write(*bs, sc.data(), bytes);
    cpu_write(*bb, bi32.data(), bytes);
    cpu_write(*br, re.data(), bytes);

    std::vector<Arg> args;
    uint32_t pin[3] = {(uint32_t)W, (uint32_t)R, 1};
    uint32_t pin2[4] = {(uint32_t)W, (uint32_t)R, 1, 1};
    uint32_t p3[4] = {(uint32_t)W, (uint32_t)R, 1, 1};
    uint32_t paux[3] = {512, 1, 1};
    uint32_t paux2[4] = {512, 1, 1, 1};
    uint32_t paux3[4] = {512, 1, 1, 1};
    push_tma(args, bi->va, 3, 0, pin, pin2, p3);
    push_tma(args, bs->va, 3, 1, paux, paux2, paux3);
    push_tma(args, bb->va, 3, 2, paux, paux2, paux3);
    push_tma(args, br->va, 2, 3, pin, pin2, p3);
    push_tma(args, bo->va, 2, 4, pin, pin2, p3);
    push_u32(args, (uint32_t)W);
    push_u32(args, (uint32_t)R);
    int rc = selftest_run(rt, dir + "/elf23_DequantAdd.elf", "DequantAdd", args, 1, 1);
    if (rc) {
        printf("selftest DequantAdd: RUN FAIL rc=%d\n", rc);
        free_all();
        return 1;
    }
    std::vector<uint8_t> got(n * 2);
    cpu_read(*bo, got.data(), n * 2);
    const __fp16 *out16 = reinterpret_cast<const __fp16 *>(got.data());
    size_t mism = 0;
    for (uint64_t i = 0; i < n; i++) {
        int c = (int)(i % W);
        float a = in[i] * sc[c] + bi32[c] + (float)re[i];
        __fp16 e = (__fp16)a;
        uint16_t eb = 0, gb = 0;
        memcpy(&eb, &e, 2);
        memcpy(&gb, &out16[i], 2);
        if (eb != gb) {
            if (mism < 8)
                printf("  MIS[%llu] c=%d in=%.6g sc=%.6g bi=%.6g res=%.6g exp=%04x got=%04x\n",
                       (unsigned long long)i, c, in[i], sc[c], bi32[c], (float)re[i], eb, gb);
            mism++;
        }
    }
    uint64_t changed = count_changed(*bo, 0x55);
    printf("selftest DequantAdd: W=%d R=%d mismatches=%zu/%llu out_changed=%llu -> %s\n", W, R,
           mism, (unsigned long long)n, (unsigned long long)changed,
           (mism == 0 && changed > 0) ? "PASS" : "FAIL");
    free_all();
    return (mism == 0 && changed > 0) ? 0 : 1;
}

static int selftest_dqquant(const std::string &dir, Rt &rt, int mem_flag, const char *kernel,
                            int oq_dtype, int zp_dtype, float oq, int zp) {
    printf("\n--- selftest: %s (elf23) ---\n", kernel);
    const int W = 8, R = 1;
    const uint64_t n = (uint64_t)W * R;
    const uint64_t bytes = n * 4 + 4096;
    if (alloc_new(rt, "in", bytes, 0, mem_flag) || alloc_new(rt, "scale", bytes, 0, mem_flag) ||
        alloc_new(rt, "bias", bytes, 0, mem_flag) || alloc_new(rt, "oq", 4096, 0, mem_flag) ||
        alloc_new(rt, "ozp", 4096, 0, mem_flag) || alloc_new(rt, "out", bytes, 2, mem_flag)) {
        free_all();
        return 1;
    }
    Buffer *bi = find_buf("in"), *bs = find_buf("scale"), *bb = find_buf("bias"),
           *bq = find_buf("oq"), *bz = find_buf("ozp"), *bo = find_buf("out");
    std::vector<float> in(bytes / 4, 0.0f), sc(bytes / 4, 0.0f), bi32(bytes / 4, 0.0f);
    for (uint64_t i = 0; i < n; i++) in[i] = (float)((int)(i % 31) - 15);
    for (int c = 0; c < W; c++) {
        sc[c] = 1.0f + 0.25f * (float)(c % 5);
        bi32[c] = -0.5f + 0.125f * (float)(c % 7);
    }
    cpu_write(*bi, in.data(), bytes);
    cpu_write(*bs, sc.data(), bytes);
    cpu_write(*bb, bi32.data(), bytes);
    if (oq_dtype == 0) {
        cpu_write(*bq, &oq, 4);
    } else {
        __fp16 h = (__fp16)oq;
        cpu_write(*bq, &h, 2);
    }
    if (zp_dtype == 0) {
        int8_t z = (int8_t)zp;
        cpu_write(*bz, &z, 1);
    } else {
        int16_t z = (int16_t)zp;
        cpu_write(*bz, &z, 2);
    }
    std::vector<Arg> args;
    uint32_t pin[3] = {(uint32_t)W, (uint32_t)R, 1};
    uint32_t pin2[4] = {(uint32_t)W, (uint32_t)R, 1, 1};
    uint32_t p3[4] = {(uint32_t)W, (uint32_t)R, 1, 1};
    uint32_t paux[3] = {512, 1, 1};
    uint32_t paux2[4] = {512, 1, 1, 1};
    uint32_t paux3[4] = {512, 1, 1, 1};
    push_tma(args, bi->va, 3, 0, pin, pin2, p3);
    push_tma(args, bs->va, 3, 1, paux, paux2, paux3);
    push_tma(args, bb->va, 3, 2, paux, paux2, paux3);
    push_tma(args, bo->va, 2, 3, pin, pin2, p3);
    push_u32(args, (uint32_t)W);
    push_u32(args, (uint32_t)R);
    push_u64(args, bq->va);
    push_u64(args, bz->va);
    int rc = selftest_run(rt, dir + "/elf23_DequantAdd.elf", kernel, args, 1, 1);
    if (rc) {
        printf("selftest %s: RUN FAIL rc=%d\n", kernel, rc);
        free_all();
        return 1;
    }
    std::vector<uint8_t> got(n * 2);
    cpu_read(*bo, got.data(), n * 2);
    const int16_t *o16 = reinterpret_cast<const int16_t *>(got.data());
    float oq_val = oq;
    int zp_val = zp;
    uint64_t mism = 0;
    for (uint64_t i = 0; i < n; i++) {
        int c = (int)(i % W);
        float x = in[i] * sc[c] + bi32[c];
        float y = x / oq_val;
        double dy = (double)y;
        long r = (long)(dy >= 0.0 ? floor(dy + 0.5) : ceil(dy - 0.5));
        long e = r + zp_val;
        if (e < -32768) e = -32768;
        if (e > 32767) e = 32767;
        if ((long)o16[i] != e) {
            if (mism < 8)
                printf("  MIS[%llu] c=%d x=%.6g y=%.6g exp=%ld got=%d\n",
                       (unsigned long long)i, c, x, y, e, (int)o16[i]);
            mism++;
        }
    }
    uint64_t changed = count_changed(*bo, 0x55);
    printf("selftest %s: W=%d R=%d mismatches=%llu/%llu out_changed=%llu -> %s\n", kernel, W, R,
           (unsigned long long)mism, (unsigned long long)n, (unsigned long long)changed,
           (mism == 0 && changed > 0) ? "PASS" : "FAIL");
    free_all();
    return (mism == 0 && changed > 0) ? 0 : 1;
}

static int selftest_copy(const std::string &dir, Rt &rt, int mem_flag) {
    printf("\n--- selftest: copyKernel (elf07) ---\n");
    const uint64_t len = 300;
    if (alloc_new(rt, "out", 4096, 2, mem_flag) || alloc_new(rt, "in", 4096, 1, mem_flag)) {
        free_all();
        return 1;
    }
    Buffer *bo = find_buf("out"), *bi = find_buf("in");
    std::vector<Arg> args;
    uint64_t va_out = bo->va, va_in = bi->va, n = len;
    Arg a;
    a.type = 0;
    a.blob.resize(8);
    memcpy(a.blob.data(), &va_out, 8);
    args.push_back(a);
    a.blob.assign(8, 0);
    memcpy(a.blob.data(), &va_in, 8);
    args.push_back(a);
    a.blob.assign(8, 0);
    memcpy(a.blob.data(), &n, 8);
    args.push_back(a);
    int rc = selftest_run(rt, dir + "/elf07_copyKernel.elf", "copyKernel", args, 1, 1);
    if (rc) {
        printf("selftest copyKernel: RUN FAIL rc=%d\n", rc);
        free_all();
        return 1;
    }
    std::vector<uint8_t> got(len), exp(4096);
    cpu_read(*bo, got.data(), len);
    cpu_read(*bi, exp.data(), 4096);
    size_t mism = 0;
    for (uint64_t i = 0; i < len; i++) {
        if (got[i] != exp[i]) {
            if (mism < 8)
                printf("  MIS[%llu] exp=%02x got=%02x\n", (unsigned long long)i, exp[i], got[i]);
            mism++;
        }
    }
    uint64_t ch = count_changed(*bo, 0x55);
    printf("selftest copyKernel: len=%llu mismatches=%zu out_changed=%llu -> %s\n",
           (unsigned long long)len, mism, (unsigned long long)ch,
           (mism == 0 && ch > 0) ? "PASS" : "FAIL");
    free_all();
    return (mism == 0 && ch > 0) ? 0 : 1;
}
static int selftest_demoadd(const std::string &dir, Rt &rt, int mem_flag) {
    printf("\n--- selftest: DemoAddKernel (elf22) ---\n");
    const int W = 512, R = 1;
    const uint64_t bytes = (uint64_t)W * R * 4;
    if (alloc_new(rt, "A", bytes, 0, mem_flag) || alloc_new(rt, "B", bytes, 0, mem_flag) ||
        alloc_new(rt, "C", bytes, 2, mem_flag)) {
        free_all();
        return 1;
    }
    Buffer *ba = find_buf("A"), *bb = find_buf("B"), *bc = find_buf("C");
    std::vector<float> fa(W * R), fb(W * R);
    for (int i = 0; i < W * R; i++) {
        fa[i] = 0.25f * (float)(i % 17) - 2.0f;
        fb[i] = 0.5f * (float)(i % 11) + 0.125f;
    }
    cpu_write(*ba, fa.data(), bytes);
    cpu_write(*bb, fb.data(), bytes);
    std::vector<Arg> args;
    uint32_t p1[3] = {(uint32_t)W, (uint32_t)R, 1};
    uint32_t p2[4] = {(uint32_t)W, (uint32_t)R, 1, 1};
    uint32_t p3[4] = {(uint32_t)W, (uint32_t)R, 1, 1};
    push_tma(args, ba->va, 3, 0, p1, p2, p3);
    push_tma(args, bb->va, 3, 1, p1, p2, p3);
    push_tma(args, bc->va, 3, 2, p1, p2, p3);
    push_u32(args, 0);
    push_u32(args, 0);
    push_u32(args, 0);
    int rc = selftest_run(rt, dir + "/elf22_DemoAddKernel.elf", "DemoAddKernel", args, 1, 1, 512, 0);
    if (rc) {
        printf("selftest DemoAddKernel: RUN FAIL rc=%d\n", rc);
        free_all();
        return 1;
    }
    std::vector<uint8_t> got(bytes);
    cpu_read(*bc, got.data(), bytes);
    const float *out = reinterpret_cast<const float *>(got.data());
    size_t mism = 0;
    for (int i = 0; i < W * R; i++) {
        float e = fa[i] + fb[i];
        uint32_t eb = 0, gb = 0;
        memcpy(&eb, &e, 4);
        memcpy(&gb, &out[i], 4);
        if (eb != gb) {
            if (mism < 8)
                printf("  MIS[%d] a=%.6g b=%.6g exp=%.6g(0x%08x) got=%.6g(0x%08x)\n", i, fa[i],
                       fb[i], e, eb, out[i], gb);
            mism++;
        }
    }
    uint64_t ch = count_changed(*bc, 0x55);
    printf("selftest DemoAddKernel: W=%d R=%d mismatches=%zu/%d out_changed=%llu -> %s\n", W, R,
           mism, W * R, (unsigned long long)ch, (mism == 0 && ch > 0) ? "PASS" : "FAIL");
    free_all();
    return (mism == 0 && ch > 0) ? 0 : 1;
}

static void usage(const char *prog) {
    printf(
        "Usage:\n"
        "  %s --elf FILE --kernel NAME [--arg SPEC]... [options]\n"
        "  %s --selftest [--elf-dir DIR] [--self-kernel dqadd|dqquant|copy|demoadd]\n"
        "\n"
        "Arg specs (in kernel parameter order):\n"
        "  ptr:NAME:SIZE[:init]   allocate + pass device VA (init: zero|in|out)\n"
        "  ptr:NAME               pass VA of existing buffer\n"
        "  u32:VAL | u64:VAL      inline scalar (xparam type 0)\n"
        "  va:NAME                existing buffer VA as u64 scalar\n"
        "  tma:BUF:FMT:GID:WxR    raw 64B TMA descriptor (xparam type 1)\n"
        "  tma:BUF:FMT:GID:P1:P2:P3  explicit p1(3),p2(4),p3(4)\n"
        "  raw:HEX[:TYPE]         raw struct bytes (xparam type TYPE)\n"
        "Buffer/opts:\n"
        "  --buf NAME:SIZE[:init]  declare buffer (zero|in|out)\n"
        "  --write NAME[:OFF]:HEX  literal hex bytes into buffer\n"
        "  --in-file NAME:PATH     load file into buffer\n"
        "  --out-file NAME:PATH    save buffer after run\n"
        "  --dump NAME[:N]         hex dump N bytes (default 64)\n"
        "  --dispatch N[,N2,N3] --block N[,N2,N3] --grid N[,N2,N3]\n"
        "  --shared BYTES --interleave N --traversal N --iters N\n"
        "  --mem-flag N --tma-tflags N --lib PATH --elf-dir DIR --verbose\n",
        prog, prog);
}

int main(int argc, char **argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    setvbuf(stderr, nullptr, _IONBF, 0);

    bool selftest = false;
    std::string elf_dir = "/data/local/tmp/fsr4_npu/xmnpu";
    std::string selftest_filter;
    std::string elf_path, kernel, lib_path;
    std::vector<BufSpec> specs;
    std::vector<PendingArg> pargs;
    std::vector<WriteOp> writes;
    std::vector<FileOp> infiles, outfiles;
    std::vector<std::pair<std::string, int>> dumps;
    uint32_t dispatch[3] = {1, 1, 1}, block[3] = {128, 1, 1}, grid[3] = {1, 1, 1};
    uint32_t shared = 0x20000;
    int interleave = 1, traversal = 1, iters = 1, mem_flag = 5, tma_tflags = 0;

    auto need_val = [&](int &i, const char *opt) -> std::string {
        if (i + 1 >= argc) die("missing value for option:", opt);
        return argv[++i];
    };

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--elf") {
            elf_path = need_val(i, "--elf");
        } else if (a == "--kernel") {
            kernel = need_val(i, "--kernel");
        } else if (a == "--selftest") {
            selftest = true;
        } else if (a == "--elf-dir") {
            elf_dir = need_val(i, "--elf-dir");
        } else if (a == "--self-kernel") {
            selftest_filter = need_val(i, "--self-kernel");
        } else if (a == "--lib") {
            lib_path = need_val(i, "--lib");
        } else if (a == "--dispatch") {
            if (!parse_dims(need_val(i, a.c_str()), dispatch)) die("bad --dispatch");
        } else if (a == "--block") {
            if (!parse_dims(need_val(i, a.c_str()), block)) die("bad --block");
        } else if (a == "--grid") {
            if (!parse_dims(need_val(i, a.c_str()), grid)) die("bad --grid");
        } else if (a == "--shared") {
            if (!parse_u32(need_val(i, a.c_str()), &shared)) die("bad --shared");
        } else if (a == "--interleave" || a == "--traversal" || a == "--iters" ||
                   a == "--mem-flag" || a == "--tma-tflags") {
            uint32_t v;
            if (!parse_u32(need_val(i, a.c_str()), &v)) die("bad numeric option", a);
            if (a == "--interleave") interleave = (int)v;
            else if (a == "--traversal") traversal = (int)v;
            else if (a == "--iters") iters = (int)v;
            else if (a == "--mem-flag") mem_flag = (int)v;
            else tma_tflags = (int)v;
        } else if (a == "--verbose") {
            g_verbose = true;
        } else if (a == "--help" || a == "-h") {
            usage(argv[0]);
            return 0;
        } else if (a == "--buf") {
            std::string v = need_val(i, a.c_str());
            auto t = split(v, ':');
            if (t.size() < 2 || t.size() > 3) die("bad --buf spec", v);
            uint64_t sz;
            if (!parse_u64(t[1], &sz)) die("bad --buf size", v);
            int init = 0;
            if (t.size() == 3) {
                init = parse_init_flag(t[2]);
                if (init < 0) die("bad --buf init", v);
            }
            add_buf_spec(specs, t[0], sz, init);
        } else if (a == "--arg") {
            std::string v = need_val(i, a.c_str());
            auto t = split(v, ':');
            PendingArg p;
            if (t[0] == "ptr") {
                if (t.size() < 2 || t.size() > 4) die("bad ptr arg", v);
                p.kind = 0;
                p.name = t[1];
                if (t.size() >= 3) {
                    uint64_t sz;
                    if (!parse_u64(t[2], &sz)) die("bad ptr size", v);
                    int init = 0;
                    if (t.size() == 4) {
                        init = parse_init_flag(t[3]);
                        if (init < 0) die("bad ptr init", v);
                    }
                    add_buf_spec(specs, t[1], sz, init);
                }
            } else if (t[0] == "u32") {
                if (t.size() != 2 || !parse_u32(t[1], &p.u32v)) die("bad u32 arg", v);
                p.kind = 1;
            } else if (t[0] == "u64") {
                if (t.size() != 2 || !parse_u64(t[1], &p.val)) die("bad u64 arg", v);
                p.kind = 2;
            } else if (t[0] == "va") {
                if (t.size() != 2) die("bad va arg", v);
                p.kind = 3;
                p.name = t[1];
            } else if (t[0] == "tma") {
                if (t.size() != 5 && t.size() != 7) die("bad tma arg", v);
                p.kind = 4;
                p.name = t[1];
                if (!parse_u32(t[2], &p.fmt) || !parse_u32(t[3], &p.gid))
                    die("bad tma fmt/gid", v);
                if (t.size() == 5) {
                    auto wr = split(t[4], 'x');
                    if (wr.size() != 2) wr = split(t[4], 'X');
                    uint32_t wv = 0, rv = 0;
                    if (wr.size() != 2 || !parse_u32(wr[0], &wv) || !parse_u32(wr[1], &rv))
                        die("bad tma WxR", v);
                    p.p1[0] = wv;
                    p.p1[1] = rv;
                    p.p1[2] = 1;
                    p.p2[0] = wv;
                    p.p2[1] = rv;
                    p.p2[2] = 1;
                    p.p2[3] = 1;
                    p.p3[0] = wv;
                    p.p3[1] = rv;
                    p.p3[2] = 1;
                    p.p3[3] = 1;
                } else {
                    if (!parse_u32_list(t[4], p.p1, 3) || !parse_u32_list(t[5], p.p2, 4) ||
                        !parse_u32_list(t[6], p.p3, 4))
                        die("bad tma P1:P2:P3", v);
                }
            } else if (t[0] == "raw") {
                if (t.size() < 2 || t.size() > 3) die("bad raw arg", v);
                if (!parse_hex_bytes(t[1], p.raw)) die("bad raw hex", v);
                p.raw_type = p.raw.size() <= 8 ? 0 : 1;
                if (t.size() == 3) {
                    uint32_t tv;
                    if (!parse_u32(t[2], &tv)) die("bad raw type", v);
                    p.raw_type = (int)tv;
                }
                p.kind = 5;
            } else {
                die("unknown arg kind", v);
            }
            pargs.push_back(p);
        } else if (a == "--write") {
            std::string v = need_val(i, a.c_str());
            auto t = split(v, ':');
            WriteOp w;
            if (t.size() == 2) {
                w.name = t[0];
                if (!parse_hex_bytes(t[1], w.bytes)) die("bad --write hex", v);
            } else if (t.size() == 3) {
                w.name = t[0];
                if (!parse_u64(t[1], &w.off)) die("bad --write offset", v);
                if (!parse_hex_bytes(t[2], w.bytes)) die("bad --write hex", v);
            } else {
                die("bad --write spec", v);
            }
            writes.push_back(w);
        } else if (a == "--in-file" || a == "--out-file") {
            std::string v = need_val(i, a.c_str());
            size_t p = v.find(':');
            if (p == std::string::npos) die("bad file spec", v);
            FileOp fo;
            fo.name = v.substr(0, p);
            fo.path = v.substr(p + 1);
            (a == "--in-file" ? infiles : outfiles).push_back(fo);
        } else if (a == "--dump") {
            std::string v = need_val(i, a.c_str());
            size_t p = v.find(':');
            std::string nm = p == std::string::npos ? v : v.substr(0, p);
            int n = 64;
            if (p != std::string::npos) {
                uint32_t nv;
                if (!parse_u32(v.substr(p + 1), &nv)) die("bad --dump size", v);
                n = (int)nv;
            }
            dumps.push_back(std::make_pair(nm, n));
        } else {
            die("unknown option", a);
        }
    }

    if (selftest) {
        load_lib(lib_path.c_str());
        bind_api();
        Rt rt;
        if (rt_init(rt)) return 3;
        int fails = 0;
        auto want = [&](const char *nm) {
            return selftest_filter.empty() || selftest_filter == nm;
        };
        if (want("dqadd")) fails += selftest_dqadd(elf_dir, rt, mem_flag) ? 1 : 0;
        if (want("dqquant")) {
            fails += selftest_dqquant(elf_dir, rt, mem_flag, "DequantQuant_f32_s8", 0, 0, 31.0f, 3)
                         ? 1
                         : 0;
            fails += selftest_dqquant(elf_dir, rt, mem_flag, "DequantQuant_f16_s8", 1, 0, 31.0f, 3)
                         ? 1
                         : 0;
            fails += selftest_dqquant(elf_dir, rt, mem_flag, "DequantQuant_f32_s16", 0, 1, 31.0f,
                                      259)
                         ? 1
                         : 0;
        }
        if (want("copy")) fails += selftest_copy(elf_dir, rt, mem_flag) ? 1 : 0;
        if (want("demoadd")) fails += selftest_demoadd(elf_dir, rt, mem_flag) ? 1 : 0;
        printf("\nselftest summary: %d failed\n", fails);
        free_all();
        return fails ? 1 : 0;
    }

    if (elf_path.empty()) die("missing --elf (or use --selftest)");
    if (kernel.empty()) die("missing --kernel");
    load_lib(lib_path.c_str());
    bind_api();
    Rt rt;
    if (rt_init(rt)) return 3;

    for (auto &s : specs) {
        if (alloc_new(rt, s.name, s.size, s.init, mem_flag)) {
            free_all();
            return 4;
        }
    }
    for (auto &fo : infiles) {
        Buffer *b = find_buf(fo.name);
        if (!b) die("--in-file unknown buffer", fo.name);
        FILE *f = fopen(fo.path.c_str(), "rb");
        if (!f) die("cannot open in-file", fo.path);
        fseek(f, 0, SEEK_END);
        long sz = ftell(f);
        fseek(f, 0, SEEK_SET);
        if (sz < 0) die("bad in-file", fo.path);
        std::vector<uint8_t> d((size_t)sz);
        if (sz > 0 && fread(d.data(), 1, (size_t)sz, f) != (size_t)sz) die("short read", fo.path);
        fclose(f);
        uint64_t n = (uint64_t)sz > b->size ? b->size : (uint64_t)sz;
        if (n) cpu_write(*b, d.data(), n);
        printf("in-file %s <- %s (%llu bytes)\n", fo.name.c_str(), fo.path.c_str(),
               (unsigned long long)n);
    }
    for (auto &w : writes) {
        Buffer *b = find_buf(w.name);
        if (!b) die("--write unknown buffer", w.name);
        if (w.off + w.bytes.size() > b->size) die("--write out of range", w.name);
        cpu_write(*b, w.bytes.data(), w.bytes.size(), w.off);
    }
    std::vector<Arg> args;
    args.reserve(pargs.size());
    for (auto &p : pargs) {
        Arg a;
        if (p.kind == 0 || p.kind == 3) {
            Buffer *b = find_buf(p.name);
            if (!b) die("unknown buffer for arg:", p.name);
            a.type = 0;
            a.blob.resize(8);
            memcpy(a.blob.data(), &b->va, 8);
        } else if (p.kind == 1) {
            a.type = 0;
            a.blob.resize(4);
            memcpy(a.blob.data(), &p.u32v, 4);
        } else if (p.kind == 2) {
            a.type = 0;
            a.blob.resize(8);
            memcpy(a.blob.data(), &p.val, 8);
        } else if (p.kind == 4) {
            Buffer *b = find_buf(p.name);
            if (!b) die("unknown buffer for tma arg:", p.name);
            a.type = 1;
            a.blob.resize(64);
            build_tma(b->va, p.fmt, p.p1, p.p2, p.p3, (uint16_t)p.gid, tma_tflags, a.blob.data());
        } else if (p.kind == 5) {
            a.type = (uint32_t)p.raw_type;
            a.blob = p.raw;
        }
        args.push_back(a);
    }
    std::vector<uint8_t> elf;
    void *fn = nullptr;
    int rc = load_kernel_file(rt, elf_path, kernel, &fn, elf);
    if (rc) {
        free_all();
        return rc;
    }
    std::vector<xparam> kp(args.size());
    for (size_t i = 0; i < args.size(); i++) {
        kp[i].data = args[i].blob.empty() ? nullptr : args[i].blob.data();
        kp[i].size = (uint32_t)args[i].blob.size();
        kp[i].type = args[i].type;
    }
    xnode np;
    memset(&np, 0, sizeof np);
    for (int i = 0; i < 3; i++) {
        np.dispatchDim[i] = dispatch[i];
        np.thdblkDim[i] = block[i];
        np.gridDim[i] = grid[i];
    }
    np.sharedMemBytes = shared;
    np.func = fn;
    np.params = kp.data();
    np.interleave = (uint32_t)interleave;
    np.traversal = (uint32_t)traversal;
    printf("node: dispatch={%u,%u,%u} thdblk={%u,%u,%u} grid={%u,%u,%u} shared=0x%x "
           "interleave=%d traversal=%d params=%zu\n",
           np.dispatchDim[0], np.dispatchDim[1], np.dispatchDim[2], np.thdblkDim[0],
           np.thdblkDim[1], np.thdblkDim[2], np.gridDim[0], np.gridDim[1], np.gridDim[2], shared,
           interleave, traversal, args.size());
    double avg = 0;
    rc = run_graph(rt, np, iters, &avg);
    for (auto &b : g_bufs) {
        int dn = -1;
        for (auto &d : dumps)
            if (d.first == b.name) dn = d.second;
        bool autoout = (b.init == 2);
        if (!autoout && dn < 0) continue;
        std::vector<uint8_t> data(b.size);
        cpu_read(b, data.data(), b.size);
        uint64_t ch = 0;
        for (uint64_t i = 0; i < b.size; i++)
            if (data[i] != 0x55) ch++;
        printf("buf %-10s va=0x%llx size=%llu fnv64=%016llx changed_vs_0x55=%llu\n",
               b.name.c_str(), (unsigned long long)b.va, (unsigned long long)b.size,
               (unsigned long long)fnv64(data.data(), b.size), (unsigned long long)ch);
        int show = dn >= 0 ? dn : (autoout ? 64 : 0);
        if (show > 0) {
            if ((uint64_t)show > b.size) show = (int)b.size;
            for (int off = 0; off < show; off += 16) {
                printf("  %04x:", off);
                for (int j = 0; j < 16 && off + j < show; j++) printf(" %02x", data[off + j]);
                printf("\n");
            }
        }
    }
    for (auto &fo : outfiles) {
        Buffer *b = find_buf(fo.name);
        if (!b) die("--out-file unknown buffer", fo.name);
        std::vector<uint8_t> data(b->size);
        cpu_read(*b, data.data(), b->size);
        FILE *f = fopen(fo.path.c_str(), "wb");
        if (!f) die("cannot open out-file", fo.path);
        fwrite(data.data(), 1, data.size(), f);
        fclose(f);
        printf("out-file %s -> %s (%llu bytes)\n", fo.name.c_str(), fo.path.c_str(),
               (unsigned long long)b->size);
    }
    if (iters > 1) printf("avg over %d iters: %.3f ms\n", iters, avg);
    unload_mod(rt);
    free_all();
    return rc;
}
