// xmnpu_kgraph_run.cpp - multi-kernel-node mida graph runner for Xuanjie O3 / xmnpu.
//
// Loads one or more .mida ELF files via libxnumd's midaModuleLoadData, resolves
// kernels with midaModuleGetFunction, builds a mida graph with N kernel nodes
// (optionally with explicit dependencies), instantiates it, launches it on a
// stream and reports rc / timing / buffer results.
//
// Usage:
//   xmnpu_kgraph_run --plan FILE [options]
//   xmnpu_kgraph_run --selftest [--elf-dir DIR] [options]
//
// Plan format (text, one directive per line, '#' comments):
//   buf NAME SIZE [zero|in|out]        allocate a buffer (init default zero)
//   node ID ELF KERNEL [key=val|arg=SPEC ...]...
//       keys: deps=ID[,ID...]          dependencies passed to AddKernelNode
//             dispatch=W[,H[,D]]       default 1,1,1
//             block=W[,H[,D]]          default 128,1,1
//             grid=W[,H[,D]]           default 1,1,1
//             shared=N                 default 0x20000
//             interleave=N traversal=N subgrid=N gridid=N
//       arg=SPEC (repeated, in kernel parameter order):
//           ptr:NAME[:SIZE[:init]]   device VA of buffer (auto-created if SIZE)
//           u32:VAL / u64:VAL        inline scalar
//           va:NAME                  device VA of existing buffer as u64
//           raw:HEX[:TYPE]           raw struct bytes (xparam type)
//           va5:HEX:NAME             raw struct bytes, patch 5-byte VA at offset 0x15 with buffer NAME's VA
//           tma:NAME:FMT:GID[:WxR|P1:P2:P3] 64B TMA descriptor (xparam type 1),
//                                   buffer VA resolved at run time
//   edge FROM TO                       TO depends on FROM (midaGraphAddDependencies)
//
// Options:
//   --plan FILE        plan file
//   --selftest         built-in multi-node tests (uses --elf-dir)
//   --elf-dir DIR      prefix for relative ELF paths (default for selftest:
//                      /data/local/tmp/fsr4_npu/xmnpu)
//   --iters N          launch iterations (default 1)
//   --mem-flag N       midaMemoryAlloc flag (default 5)
//   --chain            add sequential deps node[i-1] -> node[i] via
//                      midaGraphAddDependencies after all nodes are added
//   --clobber-after-add  zero/0xEE param blobs + xnode params/func pointers
//                      after AddKernelNode, before Instantiate (proves deep copy)
//   --out-file NAME:PATH  dump full buffer after run
//   --in-file NAME:PATH   load file bytes into buffer before run
//   --dump NAME[:N]    hex dump first N bytes (default 64) after run
//   --lib PATH         libxnumd path (default $XNUMD_LIB or /vendor/lib64/libxnumd.so)
//   --verbose          extra logs
//
// Kernel ABI notes: see xmnpu_elf_run.cpp / notes/xmnpu-runner.md.
// Buffer init "in": byte i = (i*37+11)&0xff; "out": 0x55 sentinel.

#include <dlfcn.h>
#include <time.h>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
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
    int (*g_add_deps)(void *, void **, void **, uint32_t);
    int (*g_roots)(void *, void **, uint32_t *);
    int (*g_edges)(void *, void **, void **, uint32_t *);
    int (*g_node_type)(void *, uint32_t *);
    int (*g_inst)(void **, void *);
    int (*g_launch)(void *, void *, void *);
    int (*g_exec_destroy)(void *);
    int (*g_destroy)(void *);
    int (*g_print)(void *);
    int (*g_exec_print)(void *);
    int (*mod_unload)(void *);
};
static api_t *A = nullptr;
static void *g_hnumd = nullptr;
static bool g_verbose = false;
static std::string g_elf_dir;
static int g_mem_flag = 5;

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
    need(g_hnumd, A->g_add_deps, "midaGraphAddDependencies");
    need(g_hnumd, A->g_roots, "midaGraphGetRootNodes");
    need(g_hnumd, A->g_edges, "midaGraphGetEdges");
    need(g_hnumd, A->g_node_type, "midaGraphNodeGetType");
    need(g_hnumd, A->g_inst, "midaGraphInstantiate");
    need(g_hnumd, A->g_launch, "midaStreamLaunchGraphAsync");
    A->g_exec_destroy = reinterpret_cast<int (*)(void *)>(dlsym(g_hnumd, "midaGraphExecDestroy"));
    A->g_destroy = reinterpret_cast<int (*)(void *)>(dlsym(g_hnumd, "midaGraphDestroy"));
    A->g_print = reinterpret_cast<int (*)(void *)>(dlsym(g_hnumd, "midaGraphPrintInfo"));
    A->g_exec_print = reinterpret_cast<int (*)(void *)>(dlsym(g_hnumd, "midaGraphExecPrintInfo"));
    A->mod_unload = reinterpret_cast<int (*)(void *)>(dlsym(g_hnumd, "midaModuleUnload"));
}

static double now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}

// ---- generic parsing helpers -------------------------------------------------
static void die(const char *msg, const std::string &arg = std::string()) {
    fprintf(stderr, "error: %s%s%s\n", msg, arg.empty() ? "" : " ", arg.c_str());
    exit(1);
}
static uint64_t parse_u64(const std::string &s) {
    char *end = nullptr;
    errno = 0;
    unsigned long long v = strtoull(s.c_str(), &end, 0);
    if (errno || !end || *end) die("bad number", s);
    return (uint64_t)v;
}
static int parse_init(const std::string &s) {
    if (s == "zero" || s == "0") return 0;
    if (s == "in" || s == "1") return 1;
    if (s == "out" || s == "sentinel" || s == "2") return 2;
    die("bad init token", s);
    return 0;
}
static std::vector<std::string> split_char(const std::string &s, char sep) {
    std::vector<std::string> out;
    size_t pos = 0;
    while (true) {
        size_t q = s.find(sep, pos);
        if (q == std::string::npos) {
            out.push_back(s.substr(pos));
            break;
        }
        out.push_back(s.substr(pos, q - pos));
        pos = q + 1;
    }
    return out;
}
static std::vector<uint8_t> parse_hex(const std::string &s) {
    std::string h = s;
    if (h.size() >= 2 && h[0] == '0' && (h[1] == 'x' || h[1] == 'X')) h = h.substr(2);
    if (h.size() % 2) h = "0" + h;
    std::vector<uint8_t> out;
    out.reserve(h.size() / 2);
    for (size_t i = 0; i + 1 < h.size(); i += 2) {
        auto nib = [&](char c) -> int {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'a' && c <= 'f') return c - 'a' + 10;
            if (c >= 'A' && c <= 'F') return c - 'A' + 10;
            die("bad hex digit in raw", s);
            return 0;
        };
        out.push_back((uint8_t)((nib(h[i]) << 4) | nib(h[i + 1])));
    }
    return out;
}
static void parse_dims(const std::string &s, uint32_t d[3]) {
    d[0] = d[1] = d[2] = 1;
    auto parts = split_char(s, ',');
    for (size_t i = 0; i < parts.size() && i < 3; i++) {
        if (!parts[i].empty()) d[i] = (uint32_t)parse_u64(parts[i]);
    }
}

// ---- runtime / buffers -------------------------------------------------------
struct Rt {
    void *dev = nullptr;
    void *stream = nullptr;
};

struct Buffer {
    std::string name;
    void *mem = nullptr;
    void *cpu = nullptr;
    uint64_t va = 0;
    uint64_t size = 0;
    int init = 0;
    bool alias = false;   // subbuf view into another buffer (not freed/allocated)
};
static std::vector<Buffer> g_bufs;
static std::map<std::string, size_t> g_buf_idx;

static void fill_pattern(void *p, uint64_t n, uint64_t base = 0) {
    uint8_t *b = (uint8_t *)p;
    for (uint64_t i = 0; i < n; i++) b[i] = (uint8_t)(((base + i) * 37u + 11u) & 0xffu);
}
static int rt_init(Rt &rt) {
    midaDeviceConfig dcfg;
    memset(&dcfg, 0, sizeof dcfg);
    int rc = A->device_get(&rt.dev, 0, &dcfg);
    printf("midaDeviceGet -> %d dev=%p\n", rc, rt.dev);
    if (rc || !rt.dev) return 3;
    midaStreamConfig scfg;
    memset(&scfg, 0, sizeof scfg);
    scfg.type = 1;
    rc = A->stream_create(&rt.stream, rt.dev, &scfg);
    printf("midaStreamCreate -> %d stream=%p\n", rc, rt.stream);
    if (rc || !rt.stream) return 3;
    return 0;
}
static int alloc_buffer(Rt &rt, Buffer &b, const std::string &name, uint64_t size, int init) {
    b = Buffer();
    b.name = name;
    b.size = size;
    b.init = init;
    uint64_t want = (size + 0xfff) & ~0xfffull;
    if (!want) want = 0x1000;
    int rc = A->mem_alloc(&b.mem, rt.dev, want, (uint32_t)g_mem_flag, 0, name.c_str());
    if (rc || !b.mem) {
        fprintf(stderr, "midaMemoryAlloc(%s,%llu) -> %d\n", name.c_str(),
                (unsigned long long)want, rc);
        return -1;
    }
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
    auto it = g_buf_idx.find(name);
    if (it == g_buf_idx.end()) return nullptr;
    return &g_bufs[it->second];
}
static int ensure_buf(Rt &rt, const std::string &name, uint64_t size, int init) {
    if (find_buf(name)) return 0;
    Buffer b;
    int rc = alloc_buffer(rt, b, name, size, init);
    if (rc) return rc;
    g_buf_idx[name] = g_bufs.size();
    g_bufs.push_back(b);
    return 0;
}
static void reset_buf(const std::string &name, int init) {
    Buffer *b = find_buf(name);
    if (!b) return;
    A->mem_cache_start(b->mem);
    if (init == 1)
        fill_pattern(b->cpu, b->size);
    else if (init == 2)
        memset(b->cpu, 0x55, b->size);
    else
        memset(b->cpu, 0, b->size);
    A->mem_cache_end(b->mem);
    b->init = init;
}
static std::vector<uint8_t> read_buf(const std::string &name, uint64_t off, uint64_t n) {
    Buffer *b = find_buf(name);
    if (!b) die("read_buf: no buffer", name);
    if (off > b->size) off = b->size;
    if (off + n > b->size) n = b->size - off;
    std::vector<uint8_t> v(n);
    A->mem_cache_start(b->mem);
    memcpy(v.data(), (uint8_t *)b->cpu + off, n);
    A->mem_cache_end(b->mem);
    return v;
}
static std::vector<std::pair<std::string, std::string>> g_in_files;
static void write_buf(const std::string &name, uint64_t off, const std::vector<uint8_t> &data) {
    Buffer *b = find_buf(name);
    if (!b) die("write_buf: no buffer", name);
    if (off > b->size) off = b->size;
    uint64_t n = data.size();
    if (off + n > b->size) n = b->size - off;
    A->mem_cache_start(b->mem);
    memcpy((uint8_t *)b->cpu + off, data.data(), n);
    A->mem_cache_end(b->mem);
}
static void free_all_bufs() {
    for (auto &b : g_bufs)
        if (b.mem && !b.alias) A->mem_free(b.mem);
    g_bufs.clear();
    g_buf_idx.clear();
}
static uint64_t fnv64(const uint8_t *p, uint64_t n) {
    uint64_t h = 1469598103934665603ULL;
    for (uint64_t i = 0; i < n; i++) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

// ---- ELF / module cache ------------------------------------------------------
struct ElfMod {
    std::string path;
    std::vector<uint8_t> data;
    void *mod = nullptr;
    std::map<std::string, void *> funcs;
};
static std::vector<ElfMod> g_mods;
static std::map<std::string, size_t> g_mod_idx;

static std::pair<int, void *> get_func(Rt &rt, const std::string &path_in,
                                       const std::string &kernel) {
    std::string path = path_in;
    if (!g_elf_dir.empty() && !path.empty() && path[0] != '/') path = g_elf_dir + "/" + path;
    size_t mi;
    auto it = g_mod_idx.find(path);
    if (it == g_mod_idx.end()) {
        FILE *f = fopen(path.c_str(), "rb");
        if (!f) {
            fprintf(stderr, "cannot open ELF %s\n", path.c_str());
            return {5, nullptr};
        }
        fseek(f, 0, SEEK_END);
        long sz = ftell(f);
        fseek(f, 0, SEEK_SET);
        if (sz <= 0) {
            fclose(f);
            fprintf(stderr, "empty ELF %s\n", path.c_str());
            return {5, nullptr};
        }
        ElfMod m;
        m.path = path;
        m.data.resize((size_t)sz);
        size_t got = fread(m.data.data(), 1, (size_t)sz, f);
        fclose(f);
        if (got != (size_t)sz) {
            fprintf(stderr, "short read %zu/%ld on %s\n", got, sz, path.c_str());
            return {5, nullptr};
        }
        printf("elf file: %s size=%zu magic=%02x %02x %02x %02x\n", path.c_str(), m.data.size(),
               m.data[0], m.data[1], m.data[2], m.data[3]);
        if (m.data.size() < 64 || m.data[0] != 0x7f || m.data[1] != 'E' || m.data[2] != 'L' ||
            m.data[3] != 'F') {
            fprintf(stderr, "not an ELF file: %s\n", path.c_str());
            return {5, nullptr};
        }
        int rc = A->mod_load(&m.mod, rt.dev, m.data.data(), (uint32_t)m.data.size());
        printf("midaModuleLoadData -> %d mod=%p\n", rc, m.mod);
        if (rc || !m.mod) return {5, nullptr};
        mi = g_mods.size();
        g_mod_idx[path] = mi;
        g_mods.push_back(std::move(m));
    } else {
        mi = it->second;
    }
    ElfMod &m = g_mods[mi];
    auto fit = m.funcs.find(kernel);
    if (fit != m.funcs.end()) return {0, fit->second};
    void *fn = nullptr;
    int rc = A->mod_fn(&fn, m.mod, kernel.c_str());
    printf("midaModuleGetFunction(%s:%s) -> %d fn=%p\n", m.path.c_str(), kernel.c_str(), rc, fn);
    if (rc || !fn) return {5, nullptr};
    m.funcs[kernel] = fn;
    return {0, fn};
}
static void unload_all_mods() {
    if (A && A->mod_unload) {
        for (auto &m : g_mods)
            if (m.mod) A->mod_unload(m.mod);
    }
    g_mods.clear();
    g_mod_idx.clear();
}

// ---- node / param descriptions ----------------------------------------------
struct Param {
    int kind = 0;  // 0 ptr existing, 1 u32, 2 u64, 3 va existing, 4 raw, 5 ptr new, 6 tma, 7 va5 struct
    std::string name;
    uint64_t val = 0;
    uint64_t size = 0;
    int init = 0;
    int type = 0;
    std::vector<uint8_t> raw;
    uint32_t fmt = 3, gid = 0;
    uint32_t p1[3] = {512, 1, 1};
    uint32_t p2[4] = {512, 1, 1, 1};
    uint32_t p3[4] = {512, 1, 1, 1};
};
static Param Pptr(const std::string &name) {
    Param p;
    p.kind = 0;
    p.name = name;
    return p;
}
static Param Pptr_new(const std::string &name, uint64_t size, int init = 0) {
    Param p;
    p.kind = 5;
    p.name = name;
    p.size = size;
    p.init = init;
    return p;
}
static Param Pu32(uint64_t v) {
    Param p;
    p.kind = 1;
    p.val = v;
    return p;
}
static Param Pu64(uint64_t v) {
    Param p;
    p.kind = 2;
    p.val = v;
    return p;
}
static Param Praw(const std::vector<uint8_t> &bytes, int type = 1) {
    Param p;
    p.kind = 4;
    p.raw = bytes;
    p.type = type;
    return p;
}
static Param parse_param(const std::string &spec) {
    auto p = split_char(spec, ':');
    if (p.empty() || p[0].empty()) die("empty arg spec");
    Param r;
    if (p[0] == "ptr") {
        if (p.size() < 2) die("ptr arg needs buffer name", spec);
        r.name = p[1];
        if (p.size() >= 3 && !p[2].empty()) {
            r.kind = 5;
            r.size = parse_u64(p[2]);
            r.init = (p.size() >= 4) ? parse_init(p[3]) : 0;
        } else {
            r.kind = 0;
        }
    } else if (p[0] == "u32") {
        r.kind = 1;
        r.val = parse_u64(p.at(1));
    } else if (p[0] == "u64") {
        r.kind = 2;
        r.val = parse_u64(p.at(1));
    } else if (p[0] == "va") {
        r.kind = 3;
        r.name = p.at(1);
    } else if (p[0] == "raw") {
        r.kind = 4;
        r.raw = parse_hex(p.at(1));
        r.type = (p.size() >= 3) ? (int)parse_u64(p[2]) : (r.raw.size() > 8 ? 1 : 0);
    } else if (p[0] == "va5") {
        if (p.size() < 3) die("va5 arg needs hex:buffer", spec);
        r.kind = 7;
        r.raw = parse_hex(p.at(1));
        if (r.raw.size() < 26) die("va5 struct too short for TMA VA at 0x15", spec);
        r.name = p.at(2);
        r.type = (p.size() >= 4) ? (int)parse_u64(p[3]) : 1;
    } else if (p[0] == "tma") {
        if (p.size() != 5 && p.size() != 7) die("bad tma arg", spec);
        r.kind = 6;
        r.name = p.at(1);
        r.fmt = (uint32_t)parse_u64(p.at(2));
        r.gid = (uint32_t)parse_u64(p.at(3));
        if (p.size() == 5) {
            uint32_t wv = 0, rv = 0;
            auto xpos = p[4].find('x');
            if (xpos == std::string::npos) xpos = p[4].find('X');
            if (xpos == std::string::npos) die("bad tma WxR", spec);
            wv = (uint32_t)parse_u64(p[4].substr(0, xpos));
            rv = (uint32_t)parse_u64(p[4].substr(xpos + 1));
            r.p1[0] = wv; r.p1[1] = rv; r.p1[2] = 1;
            r.p2[0] = wv; r.p2[1] = rv; r.p2[2] = 1; r.p2[3] = 1;
            r.p3[0] = wv; r.p3[1] = rv; r.p3[2] = 1; r.p3[3] = 1;
        } else {
            auto c1 = split_char(p[4], ',');
            auto c2 = split_char(p[5], ',');
            auto c3 = split_char(p[6], ',');
            if (c1.size() != 3 || c2.size() != 4 || c3.size() != 4)
                die("bad tma P1:P2:P3", spec);
            for (size_t k = 0; k < 3; k++) r.p1[k] = (uint32_t)parse_u64(c1[k]);
            for (size_t k = 0; k < 4; k++) r.p2[k] = (uint32_t)parse_u64(c2[k]);
            for (size_t k = 0; k < 4; k++) r.p3[k] = (uint32_t)parse_u64(c3[k]);
        }
    } else {
        die("unknown arg spec prefix", p[0]);
    }
    return r;
}

struct NodeDef {
    std::string id, elf, kernel;
    std::vector<std::string> deps;
    uint32_t dispatch[3] = {1, 1, 1};
    uint32_t block[3] = {128, 1, 1};
    uint32_t grid[3] = {1, 1, 1};
    uint32_t shared = 0x20000;
    uint32_t interleave = 1, traversal = 1, subgrid = 0, gridid = 0;
    std::vector<Param> params;
    // runtime
    void *fn = nullptr;
    void *handle = nullptr;
    xnode xn;
    std::vector<xparam> xps;
    std::vector<std::vector<uint8_t>> blobs;
};

struct GraphOpts {
    int iters = 1;
    int split_nodes = 0;
    bool clobber = false;
    bool chain = false;
    bool expect_inst_fail = false;
    bool no_inspect = false;
};

static std::string node_label(const std::vector<NodeDef> &nodes, const std::vector<void *> &h,
                              void *p) {
    for (size_t i = 0; i < h.size(); i++)
        if (h[i] == p) return nodes[i].id;
    return "?";
}

// Build xnodes/xparams, create graph, add nodes, add edges, instantiate, launch.
static void build_tma_desc(uint64_t va, uint32_t fmt, const uint32_t p1[3],
                           const uint32_t p2[4], const uint32_t p3[4], uint32_t gid,
                           uint8_t out[64]) {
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
    uint32_t w0 = (fmt & 7u) | (3u << 3) | ((gid & 0xffffu) << 5) | (1u << 26);
    out[0] = (uint8_t)(w0 & 0xff);
    out[1] = (uint8_t)((w0 >> 8) & 0xff);
    out[2] = (uint8_t)((w0 >> 16) & 0xff);
    out[3] = (uint8_t)((w0 >> 24) & 0xff);
    p16(8, p1[0]); p16(10, p1[1]); p16(12, p1[2]);
    p16(14, p2[0]); p16(16, p2[1]); p16(18, p2[2]);
    out[20] = (uint8_t)(p2[3] & 0xff);
    uint64_t v = va & 0xffffffffffULL;
    p24(21, (uint32_t)(v & 0xffffff));
    p16(24, (uint32_t)((v >> 24) & 0xffff));
    p16(26, p3[0]); p16(28, p3[1]); p16(30, p3[2]);
    out[32] = (uint8_t)(p3[3] & 0xff);
    out[33] = (uint8_t)(p3[3] & 0xff);
    p16(34, p3[0]); p16(36, p3[1]); p16(38, p3[2]);
}

static int run_graph_nodes(Rt &rt, std::vector<NodeDef> &nodes,
                           const std::vector<std::pair<std::string, std::string>> &edges,
                           const GraphOpts &o) {
    if (nodes.empty()) {
        fprintf(stderr, "error: empty node list\n");
        return 7;
    }
    // ---- build nodes ---------------------------------------------------------
    for (auto &nd : nodes) {
        auto pr = get_func(rt, nd.elf, nd.kernel);
        if (pr.first) {
            fprintf(stderr, "node %s: load kernel %s/%s failed rc=%d\n", nd.id.c_str(),
                    nd.elf.c_str(), nd.kernel.c_str(), pr.first);
            return 6;
        }
        nd.fn = pr.second;
        for (auto &p : nd.params) {
            if ((p.kind == 5 || p.kind == 6 || p.kind == 7) && !find_buf(p.name)) {
                if (ensure_buf(rt, p.name, p.size ? p.size : 0x1000, p.init)) return 6;
            }
        }
        memset(&nd.xn, 0, sizeof nd.xn);
        for (int j = 0; j < 3; j++) {
            nd.xn.dispatchDim[j] = nd.dispatch[j];
            nd.xn.thdblkDim[j] = nd.block[j];
            nd.xn.gridDim[j] = nd.grid[j];
        }
        nd.xn.sharedMemBytes = nd.shared;
        nd.xn.func = nd.fn;
        nd.xn.subGridId = nd.subgrid;
        nd.xn.gridId = nd.gridid;
        nd.xn.interleave = nd.interleave;
        nd.xn.traversal = nd.traversal;
        nd.xps.assign(nd.params.size(), xparam{nullptr, 0, 0});
        nd.blobs.resize(nd.params.size());
        for (size_t i = 0; i < nd.params.size(); i++) {
            Param &p = nd.params[i];
            xparam &xp = nd.xps[i];
            switch (p.kind) {
                case 0:
                case 5: {
                    Buffer *b = find_buf(p.name);
                    if (!b) {
                        fprintf(stderr, "node %s: no buffer %s\n", nd.id.c_str(), p.name.c_str());
                        return 6;
                    }
                    // type 0: xparam.data points to the host bytes of the 8-byte VA
                    nd.blobs[i].resize(8);
                    memcpy(nd.blobs[i].data(), &b->va, 8);
                    xp.data = nd.blobs[i].data();
                    xp.size = 8;
                    xp.type = 0;
                    break;
                }
                case 1: {
                    uint32_t v = (uint32_t)p.val;
                    nd.blobs[i].resize(4);
                    memcpy(nd.blobs[i].data(), &v, 4);
                    xp.data = nd.blobs[i].data();
                    xp.size = 4;
                    xp.type = 0;
                    break;
                }
                case 2:
                    nd.blobs[i].resize(8);
                    memcpy(nd.blobs[i].data(), &p.val, 8);
                    xp.data = nd.blobs[i].data();
                    xp.size = 8;
                    xp.type = 0;
                    break;
                case 3: {
                    Buffer *b = find_buf(p.name);
                    if (!b) {
                        fprintf(stderr, "node %s: no buffer %s\n", nd.id.c_str(), p.name.c_str());
                        return 6;
                    }
                    uint64_t va = b->va;
                    nd.blobs[i].resize(8);
                    memcpy(nd.blobs[i].data(), &va, 8);
                    xp.data = nd.blobs[i].data();
                    xp.size = 8;
                    xp.type = 0;
                    break;
                }
                case 4:
                    nd.blobs[i] = p.raw;
                    xp.data = nd.blobs[i].data();
                    xp.size = (uint32_t)nd.blobs[i].size();
                    xp.type = (uint32_t)p.type;
                    break;
                case 6: {
                    Buffer *b = find_buf(p.name);
                    if (!b) {
                        fprintf(stderr, "node %s: no buffer %s\n", nd.id.c_str(), p.name.c_str());
                        return 6;
                    }
                    nd.blobs[i].resize(64);
                    build_tma_desc(b->va, p.fmt, p.p1, p.p2, p.p3, p.gid, nd.blobs[i].data());
                    xp.data = nd.blobs[i].data();
                    xp.size = 64;
                    xp.type = 1;
                    break;
                }
                case 7: {
                    Buffer *b = find_buf(p.name);
                    if (!b) {
                        fprintf(stderr, "node %s: no buffer %s\n", nd.id.c_str(), p.name.c_str());
                        return 6;
                    }
                    nd.blobs[i] = p.raw;
                    uint64_t va = b->va & 0xffffffffffULL;
                    for (int k = 0; k < 5; k++) nd.blobs[i][0x15 + k] = (uint8_t)((va >> (8 * k)) & 0xff);
                    xp.data = nd.blobs[i].data();
                    xp.size = (uint32_t)nd.blobs[i].size();
                    xp.type = (uint32_t)p.type;
                    break;
                }
                default:
                    fprintf(stderr, "node %s: bad param kind %d\n", nd.id.c_str(), p.kind);
                    return 6;
            }
        }
        nd.xn.params = nd.xps.empty() ? nullptr : nd.xps.data();
        printf("node %-4s kernel=%-16s fn=%p args=%zu dispatch=%u,%u,%u block=%u,%u,%u "
               "shared=%u il=%u tr=%u\n",
               nd.id.c_str(), nd.kernel.c_str(), nd.fn, nd.params.size(), nd.dispatch[0],
               nd.dispatch[1], nd.dispatch[2], nd.block[0], nd.block[1], nd.block[2], nd.shared,
               nd.interleave, nd.traversal);
    }

    // ---- graph validation (one id map for the whole plan) -------------------
    std::map<std::string, size_t> id2idx;
    for (size_t i = 0; i < nodes.size(); i++) {
        if (id2idx.count(nodes[i].id))
            die("duplicate node id", nodes[i].id);
        id2idx[nodes[i].id] = i;
    }
    for (auto &e : edges) {
        if (id2idx.find(e.first) == id2idx.end()) die("edge unknown from", e.first);
        if (id2idx.find(e.second) == id2idx.end()) die("edge unknown to", e.second);
    }
    for (size_t i = 0; i < nodes.size(); i++) {
        for (auto &d : nodes[i].deps) {
            auto it = id2idx.find(d);
            if (it == id2idx.end()) die("unknown dep id in node", nodes[i].id + ":" + d);
            if (it->second >= i) die("dep must refer to an earlier node", nodes[i].id + ":" + d);
        }
    }
    // ---- graph creation + nodes (optionally split into sequential subgraphs) --
    const size_t ntotal = nodes.size();
    const size_t split = o.split_nodes > 0 ? (size_t)o.split_nodes : ntotal;
    const int rounds = o.iters > 0 ? o.iters : 1;
    double sum = 0.0;
    int fail = 0;
    for (int round = 0; round < rounds && !fail; round++) {
        for (size_t seg_start = 0; seg_start < ntotal; seg_start += split) {
            size_t seg_end = std::min(ntotal, seg_start + split);
            size_t seg_len = seg_end - seg_start;
            void *graph = nullptr;
            int rc = A->g_create(&graph, rt.dev);
            printf("midaGraphCreate -> %d graph=%p (segment %zu..%zu)\n", rc, graph, seg_start,
                   seg_end - 1);
            if (rc || !graph) return 7;
            std::map<std::string, size_t> local_idx;
            for (size_t i = 0; i < seg_len; i++)
                local_idx[nodes[seg_start + i].id] = i;
            std::vector<void *> handles(seg_len, nullptr);
            for (size_t i = 0; i < seg_len; i++) {
                NodeDef &nd = nodes[seg_start + i];
                std::vector<void *> dh;
                for (auto &d : nd.deps) {
                    auto it = local_idx.find(d);
                    if (it == local_idx.end()) continue; // earlier subgraph; sequential launch orders it
                    if (it->second >= i || !handles[it->second])
                        die("dep must refer to an earlier node", nd.id + ":" + d);
                    dh.push_back(handles[it->second]);
                }
                void *h = nullptr;
                rc = A->g_add(&h, graph, dh.empty() ? nullptr : dh.data(), (uint32_t)dh.size(),
                              &nd.xn);
                printf("midaGraphAddKernelNode[%s] -> %d node=%p deps=%zu\n", nd.id.c_str(), rc, h,
                       dh.size());
                if (rc || !h) {
                    if (A->g_destroy) A->g_destroy(graph);
                    return 7;
                }
                handles[i] = h;
                nd.handle = h;
            }
            for (auto &e : edges) {
                size_t fi = id2idx[e.first], ti = id2idx[e.second];
                if (fi < seg_start || fi >= seg_end || ti < seg_start || ti >= seg_end) continue;
                rc = A->g_add_deps(graph, &handles[fi - seg_start], &handles[ti - seg_start], 1);
                printf("midaGraphAddDependencies(%s->%s) -> %d\n", e.first.c_str(),
                       e.second.c_str(), rc);
                if (rc) {
                    if (A->g_destroy) A->g_destroy(graph);
                    return 7;
                }
            }
            if (o.chain) {
                for (size_t i = 1; i < seg_len; i++) {
                    rc = A->g_add_deps(graph, &handles[i - 1], &handles[i], 1);
                    printf("midaGraphAddDependencies(chain %s->%s) -> %d\n",
                           nodes[seg_start + i - 1].id.c_str(), nodes[seg_start + i].id.c_str(), rc);
                    if (rc) {
                        if (A->g_destroy) A->g_destroy(graph);
                        return 7;
                    }
                }
            }
            if (round == 0) {
                if (!o.no_inspect) {
                    size_t n = seg_len;
                    std::vector<void *> roots(n, nullptr);
                    uint32_t rn = (uint32_t)n;
                    int rrc = A->g_roots(graph, roots.data(), &rn);
                    auto label = [&](void *p) -> std::string {
                        for (size_t j = 0; j < n; j++)
                            if (handles[j] == p) return nodes[seg_start + j].id;
                        return "?";
                    };
                    printf("graph roots(%u) rc=%d:", rn, rrc);
                    for (uint32_t i = 0; i < rn && i < n; i++)
                        printf(" %s", label(roots[i]).c_str());
                    printf("\n");
                    if (n <= 4096) {
                        std::vector<void *> ef(n * n, nullptr), et(n * n, nullptr);
                        uint32_t en = (uint32_t)(n * n);
                        int erc = A->g_edges(graph, ef.data(), et.data(), &en);
                        printf("graph edges(%u) rc=%d:", en, erc);
                        for (uint32_t i = 0; i < en && (size_t)i < n * n; i++)
                            printf(" %s->%s", label(ef[i]).c_str(), label(et[i]).c_str());
                        printf("\n");
                    } else {
                        printf("graph edges skipped (n=%zu > 4096; n*n inspection too large)\n", n);
                    }
                    if (g_verbose || n <= 4096) {
                        for (size_t i = 0; i < n; i++) {
                            uint32_t t = 0xffffffffu;
                            int trc = A->g_node_type(handles[i], &t);
                            if (g_verbose)
                                printf("nodeType[%s] -> rc=%d type=%u\n",
                                       nodes[seg_start + i].id.c_str(), trc, t);
                        }
                    } else {
                        printf("graph node-type inspection skipped (n=%zu > 4096; --verbose to force)\n",
                               n);
                    }
                } else {
                    printf("graph inspection skipped (--no-inspect)\n");
                }
            }
            if (o.clobber) {
                for (size_t i = 0; i < seg_len; i++) {
                    NodeDef &nd = nodes[seg_start + i];
                    for (auto &b : nd.blobs)
                        for (auto &c : b) c = 0xEE;
                    for (auto &xp : nd.xps) {
                        xp.data = nullptr;
                        xp.size = 0;
                    }
                    nd.xn.params = nullptr;
                    nd.xn.func = nullptr;
                }
                printf("clobber-after-add: blobs->0xEE, xps.data=NULL, xn.params=NULL, xn.func=NULL\n");
            }
            void *exec = nullptr;
            double t0 = now_ms();
            printf("instantiate: graph nodes=%zu (segment %zu..%zu)\n", seg_len, seg_start,
                   seg_end - 1);
            fflush(stdout);
            rc = A->g_inst(&exec, graph);
            double tinst = now_ms() - t0;
            printf("midaGraphInstantiate -> %d exec=%p (%.3f ms)\n", rc, exec, tinst);
            if (rc || !exec) {
                if (o.expect_inst_fail) {
                    printf("expected-instantiate-failure observed: rc=%d\n", rc);
                    if (A->g_destroy) A->g_destroy(graph);
                    for (auto &nd : nodes) nd.handle = nullptr;
                    return 0;
                }
                if (A->g_destroy) A->g_destroy(graph);
                for (auto &nd : nodes) nd.handle = nullptr;
                return 7;
            }
            if (o.expect_inst_fail) {
                printf("UNEXPECTED: instantiate succeeded on cyclic graph\n");
                if (A->g_exec_destroy) A->g_exec_destroy(exec);
                if (A->g_destroy) A->g_destroy(graph);
                for (auto &nd : nodes) nd.handle = nullptr;
                return 8;
            }
            if (o.iters > 0) {
                double l0 = now_ms();
                int lrc = A->g_launch(exec, nullptr, rt.stream);
                int src = lrc == 0 ? A->stream_sync(rt.stream) : lrc;
                int drc = (lrc == 0 && src == 0) ? A->dev_sync(rt.dev) : (src ? src : lrc);
                double dt = now_ms() - l0;
                sum += dt;
                printf("LaunchGraphAsync=%d StreamSync=%d DeviceSync=%d (%.3f ms)\n", lrc, src, drc,
                       dt);
                if (lrc || src || drc) fail = 1;
            }
            if (A->g_exec_destroy) A->g_exec_destroy(exec);
            if (A->g_destroy) A->g_destroy(graph);
            for (size_t i = 0; i < seg_len; i++) nodes[seg_start + i].handle = nullptr;
            if (fail) break;
        }
    }
    if (o.iters > 0)
        printf("graph-launch nodes=%zu iters=%d avg=%.3f ms%s\n", ntotal, o.iters, sum / o.iters,
               fail ? " FAILED" : "");
    return fail ? 8 : 0;
}

// ---- selftest ----------------------------------------------------------------
static bool eq_pattern(const std::vector<uint8_t> &v, uint64_t base) {
    for (size_t i = 0; i < v.size(); i++)
        if (v[i] != (uint8_t)(((base + i) * 37u + 11u) & 0xffu)) return false;
    return true;
}
static bool eq_byte(const std::vector<uint8_t> &v, uint8_t c) {
    for (uint8_t x : v)
        if (x != c) return false;
    return true;
}
static std::string hex_snippet(const std::vector<uint8_t> &v, size_t n = 8) {
    char buf[128];
    std::string s;
    for (size_t i = 0; i < v.size() && i < n; i++) {
        snprintf(buf, sizeof buf, "%02x", v[i]);
        s += buf;
    }
    return s;
}
static void print_post(const std::vector<std::string> &names) {
    for (auto &nm : names) {
        Buffer *b = find_buf(nm);
        if (!b) continue;
        auto v = read_buf(nm, 0, b->size);
        uint64_t diff = 0;
        for (uint8_t x : v)
            if (x != 0x55) diff++;
        printf("post %-8s fnv64=%016llx changed_vs_0x55=%llu head=%s\n", nm.c_str(),
               (unsigned long long)fnv64(v.data(), v.size()), (unsigned long long)diff,
               hex_snippet(v).c_str());
    }
}

static int selftest(const std::string &elf_dir, int iters) {
    Rt rt;
    if (rt_init(rt)) return 3;
    std::string copy_elf = elf_dir + "/asm_copyKernel.elf";
    std::string kern_elf = elf_dir + "/asm_kernels.elf";
    int total = 0, fail = 0;
    auto report = [&](bool ok, const std::string &name, const std::string &detail) {
        total++;
        if (!ok) fail++;
        printf("selftest %-26s %s %s\n", name.c_str(), ok ? "PASS" : "FAIL", detail.c_str());
    };

    // ---- t1: 3-node chain, 2 ELFs, no explicit deps --------------------------
    {
        ensure_buf(rt, "in", 4096, 1);
        ensure_buf(rt, "tmp", 4096, 2);
        ensure_buf(rt, "out", 4096, 2);
        ensure_buf(rt, "out2", 4096, 2);
        std::vector<NodeDef> nodes(3);
        nodes[0].id = "n1";
        nodes[0].elf = copy_elf;
        nodes[0].kernel = "copyKernel";
        nodes[0].params = {Pptr("tmp"), Pptr("in"), Pu64(300)};
        nodes[1].id = "n2";
        nodes[1].elf = kern_elf;
        nodes[1].kernel = "fillKernelAB";
        nodes[1].params = {Pptr("out2"), Pptr("in"), Pu64(300)};
        nodes[2].id = "n3";
        nodes[2].elf = copy_elf;
        nodes[2].kernel = "copyKernel";
        nodes[2].params = {Pptr("out"), Pptr("tmp"), Pu64(300)};
        GraphOpts o;
        o.iters = iters;
        int rc = run_graph_nodes(rt, nodes, {}, o);
        auto vout = read_buf("out", 0, 4096);
        auto vout2 = read_buf("out2", 0, 4096);
        auto vtmp = read_buf("tmp", 0, 4096);
        bool ok = rc == 0 && eq_pattern({vout.begin(), vout.begin() + 300}, 0) &&
                  eq_byte({vout.begin() + 300, vout.end()}, 0x55) &&
                  eq_byte({vout2.begin(), vout2.begin() + 300}, 0xAB) &&
                  eq_byte({vout2.begin() + 300, vout2.end()}, 0x55) &&
                  eq_pattern({vtmp.begin(), vtmp.begin() + 300}, 0) &&
                  eq_byte({vtmp.begin() + 300, vtmp.end()}, 0x55);
        print_post({"tmp", "out", "out2"});
        report(ok, "t1-chain-3node-2elf",
               std::string("rc=") + std::to_string(rc) + " out[0..4]=" + hex_snippet(vout) +
                   " out2[0..4]=" + hex_snippet(vout2));
    }

    // ---- t2a: no-deps write-write hazard, AB then A5 -------------------------
    {
        ensure_buf(rt, "hin", 4096, 1);
        ensure_buf(rt, "hsh", 4096, 2);
        ensure_buf(rt, "hout", 4096, 2);
        std::vector<NodeDef> nodes(3);
        nodes[0].id = "w1";
        nodes[0].elf = kern_elf;
        nodes[0].kernel = "fillKernelAB";
        nodes[0].params = {Pptr("hsh"), Pptr("hin"), Pu64(300)};
        nodes[1].id = "w2";
        nodes[1].elf = kern_elf;
        nodes[1].kernel = "fillKernelA5";
        nodes[1].params = {Pptr("hsh"), Pptr("hin"), Pu64(300)};
        nodes[2].id = "w3";
        nodes[2].elf = copy_elf;
        nodes[2].kernel = "copyKernel";
        nodes[2].params = {Pptr("hout"), Pptr("hsh"), Pu64(300)};
        GraphOpts o;
        o.iters = 1;
        int rc = run_graph_nodes(rt, nodes, {}, o);
        auto v = read_buf("hout", 0, 4096);
        bool ok = rc == 0 && eq_byte({v.begin(), v.begin() + 300}, 0xA5) &&
                  eq_byte({v.begin() + 300, v.end()}, 0x55);
        print_post({"hsh", "hout"});
        report(ok, "t2a-write-write-nodeps", "rc=" + std::to_string(rc) + " hout[0..4]=" +
                                                  hex_snippet(v) + " expect a5");
    }
    // ---- t2b: reversed writers AB last --------------------------------------
    {
        reset_buf("hsh", 2);
        reset_buf("hout", 2);
        std::vector<NodeDef> nodes(3);
        nodes[0].id = "w1";
        nodes[0].elf = kern_elf;
        nodes[0].kernel = "fillKernelA5";
        nodes[0].params = {Pptr("hsh"), Pptr("hin"), Pu64(300)};
        nodes[1].id = "w2";
        nodes[1].elf = kern_elf;
        nodes[1].kernel = "fillKernelAB";
        nodes[1].params = {Pptr("hsh"), Pptr("hin"), Pu64(300)};
        nodes[2].id = "w3";
        nodes[2].elf = copy_elf;
        nodes[2].kernel = "copyKernel";
        nodes[2].params = {Pptr("hout"), Pptr("hsh"), Pu64(300)};
        GraphOpts o;
        int rc = run_graph_nodes(rt, nodes, {}, o);
        auto v = read_buf("hout", 0, 4096);
        bool ok = rc == 0 && eq_byte({v.begin(), v.begin() + 300}, 0xAB) &&
                  eq_byte({v.begin() + 300, v.end()}, 0x55);
        report(ok, "t2b-write-write-rev", "rc=" + std::to_string(rc) + " hout[0..4]=" +
                                               hex_snippet(v) + " expect ab");
    }
    // ---- t2c: same as t2a but explicit edges AB->A5->copy --------------------
    {
        reset_buf("hsh", 2);
        reset_buf("hout", 2);
        std::vector<NodeDef> nodes(3);
        nodes[0].id = "w1";
        nodes[0].elf = kern_elf;
        nodes[0].kernel = "fillKernelAB";
        nodes[0].params = {Pptr("hsh"), Pptr("hin"), Pu64(300)};
        nodes[1].id = "w2";
        nodes[1].elf = kern_elf;
        nodes[1].kernel = "fillKernelA5";
        nodes[1].params = {Pptr("hsh"), Pptr("hin"), Pu64(300)};
        nodes[2].id = "w3";
        nodes[2].elf = copy_elf;
        nodes[2].kernel = "copyKernel";
        nodes[2].params = {Pptr("hout"), Pptr("hsh"), Pu64(300)};
        std::vector<std::pair<std::string, std::string>> edges = {{"w1", "w2"}, {"w2", "w3"}};
        GraphOpts o;
        int rc = run_graph_nodes(rt, nodes, edges, o);
        auto v = read_buf("hout", 0, 4096);
        bool ok = rc == 0 && eq_byte({v.begin(), v.begin() + 300}, 0xA5) &&
                  eq_byte({v.begin() + 300, v.end()}, 0x55);
        report(ok, "t2c-edges-adddeps", "rc=" + std::to_string(rc) + " hout[0..4]=" +
                                             hex_snippet(v) + " expect a5");
    }
    // ---- t3: same ELF two kernels, deps= passed to AddKernelNode (after zero)
    {
        ensure_buf(rt, "zin", 4096, 1);
        ensure_buf(rt, "zout", 4096, 2);
        std::vector<NodeDef> nodes(2);
        nodes[0].id = "zero";
        nodes[0].elf = kern_elf;
        nodes[0].kernel = "zeroKernel";
        nodes[0].params = {Pptr("zout"), Pptr("zin"), Pu64(300)};
        nodes[1].id = "fill";
        nodes[1].elf = kern_elf;
        nodes[1].kernel = "fillKernelA5";
        nodes[1].params = {Pptr("zout"), Pptr("zin"), Pu64(300)};
        nodes[1].deps = {"zero"};
        GraphOpts o;
        int rc = run_graph_nodes(rt, nodes, {}, o);
        auto v = read_buf("zout", 0, 4096);
        bool ok = rc == 0 && eq_byte({v.begin(), v.begin() + 300}, 0xA5) &&
                  eq_byte({v.begin() + 300, v.end()}, 0x55);
        print_post({"zout"});
        report(ok, "t3-same-elf-deps-key", "rc=" + std::to_string(rc) + " zout[0..4]=" +
                                               hex_snippet(v) + " expect a5");
    }
    // ---- t4: clobber params after AddKernelNode, before Instantiate ----------
    {
        reset_buf("tmp", 2);
        reset_buf("out", 2);
        reset_buf("out2", 2);
        std::vector<NodeDef> nodes(3);
        nodes[0].id = "n1";
        nodes[0].elf = copy_elf;
        nodes[0].kernel = "copyKernel";
        nodes[0].params = {Pptr("tmp"), Pptr("in"), Pu64(300)};
        nodes[1].id = "n2";
        nodes[1].elf = kern_elf;
        nodes[1].kernel = "fillKernelAB";
        nodes[1].params = {Pptr("out2"), Pptr("in"), Pu64(300)};
        nodes[2].id = "n3";
        nodes[2].elf = copy_elf;
        nodes[2].kernel = "copyKernel";
        nodes[2].params = {Pptr("out"), Pptr("tmp"), Pu64(300)};
        GraphOpts o;
        o.clobber = true;
        int rc = run_graph_nodes(rt, nodes, {}, o);
        auto vout = read_buf("out", 0, 4096);
        auto vout2 = read_buf("out2", 0, 4096);
        bool ok = rc == 0 && eq_pattern({vout.begin(), vout.begin() + 300}, 0) &&
                  eq_byte({vout.begin() + 300, vout.end()}, 0x55) &&
                  eq_byte({vout2.begin(), vout2.begin() + 300}, 0xAB);
        report(ok, "t4-clobber-after-add", "rc=" + std::to_string(rc) + " out[0..4]=" +
                                               hex_snippet(vout) + " expect in-pattern");
    }
    // ---- t5: cyclic dependencies must be rejected by instantiate -------------
    {
        reset_buf("tmp", 2);
        reset_buf("out", 2);
        std::vector<NodeDef> nodes(2);
        nodes[0].id = "c1";
        nodes[0].elf = copy_elf;
        nodes[0].kernel = "copyKernel";
        nodes[0].params = {Pptr("tmp"), Pptr("in"), Pu64(300)};
        nodes[1].id = "c2";
        nodes[1].elf = copy_elf;
        nodes[1].kernel = "copyKernel";
        nodes[1].params = {Pptr("out"), Pptr("tmp"), Pu64(300)};
        std::vector<std::pair<std::string, std::string>> edges = {{"c1", "c2"}, {"c2", "c1"}};
        GraphOpts o;
        o.iters = 0;
        o.expect_inst_fail = true;
        int rc = run_graph_nodes(rt, nodes, edges, o);
        bool ok = rc == 0;  // rc==0 means expected failure observed
        // sanity: buffers untouched
        auto v = read_buf("out", 0, 32);
        ok = ok && eq_byte(v, 0x55);
        report(ok, "t5-cycle-rejected", std::string("run_rc=") + std::to_string(rc));
    }

    free_all_bufs();
    unload_all_mods();
    printf("selftest: %d/%d passed%s\n", total - fail, total, fail ? " SOME FAILED" : " ALL PASS");
    return fail ? 1 : 0;
}

// ---- plan file mode ----------------------------------------------------------
struct OutFileReq {
    std::string name, path;
};
struct DumpReq {
    std::string name;
    uint64_t n = 64;
};

static int run_plan_on(Rt &rt, const std::string &plan_path, const GraphOpts &gopts,
                       const std::vector<OutFileReq> &out_files,
                       const std::vector<DumpReq> &dumps, bool keep_mods) {
    std::ifstream f(plan_path);
    if (!f) die("cannot open plan", plan_path);
    std::vector<NodeDef> nodes;
    std::vector<std::pair<std::string, std::string>> edges;
    std::vector<std::string> buf_order;
    std::string line;
    int lineno = 0;
    while (std::getline(f, line)) {
        lineno++;
        size_t hash = line.find('#');
        if (hash != std::string::npos) line = line.substr(0, hash);
        std::istringstream ss(line);
        std::string kw;
        if (!(ss >> kw)) continue;
        if (kw == "buf") {
            std::string name, inits;
            uint64_t size = 0;
            if (!(ss >> name >> size)) die("bad buf line", std::to_string(lineno));
            int init = 0;
            if (ss >> inits) init = parse_init(inits);
            auto it = g_buf_idx.find(name);
            if (it != g_buf_idx.end()) {
                if (g_bufs[it->second].size < size)
                    die("buffer redeclared with larger size", name);
            } else {
                if (ensure_buf(rt, name, size, init)) return 6;
                buf_order.push_back(name);
            }
        } else if (kw == "subbuf") {
            std::string name, parent;
            uint64_t off = 0, size = 0;
            if (!(ss >> name >> parent >> off))
                die("bad subbuf line", std::to_string(lineno));
            bool has_size = bool(ss >> size);
            Buffer *pb = find_buf(parent);
            if (!pb) die("subbuf: unknown parent", parent);
            if (find_buf(name)) die("subbuf: duplicate buffer", name);
            if (off > pb->size) die("subbuf: offset beyond parent", name);
            if (has_size && off + size > pb->size)
                die("subbuf: size beyond parent", name);
            Buffer ab;
            ab.name = name;
            ab.mem = pb->mem;
            ab.cpu = (uint8_t *)pb->cpu + off;
            ab.va = pb->va + off;
            ab.size = has_size ? size : (pb->size - off);
            ab.init = 0;
            ab.alias = true;
            g_buf_idx[name] = g_bufs.size();
            g_bufs.push_back(ab);
        } else if (kw == "node") {
            NodeDef nd;
            if (!(ss >> nd.id >> nd.elf >> nd.kernel)) die("bad node line", std::to_string(lineno));
            std::string tok;
            while (ss >> tok) {
                if (tok.rfind("arg=", 0) == 0) {
                    nd.params.push_back(parse_param(tok.substr(4)));
                    continue;
                }
                size_t eq = tok.find('=');
                if (eq == std::string::npos) die("bad node token", tok);
                std::string k = tok.substr(0, eq), v = tok.substr(eq + 1);
                if (k == "deps")
                    nd.deps = split_char(v, ',');
                else if (k == "dispatch")
                    parse_dims(v, nd.dispatch);
                else if (k == "block")
                    parse_dims(v, nd.block);
                else if (k == "grid")
                    parse_dims(v, nd.grid);
                else if (k == "shared")
                    nd.shared = (uint32_t)parse_u64(v);
                else if (k == "interleave")
                    nd.interleave = (uint32_t)parse_u64(v);
                else if (k == "traversal")
                    nd.traversal = (uint32_t)parse_u64(v);
                else if (k == "subgrid")
                    nd.subgrid = (uint32_t)parse_u64(v);
                else if (k == "gridid")
                    nd.gridid = (uint32_t)parse_u64(v);
                else
                    die("unknown node key", k);
            }
            nodes.push_back(std::move(nd));
        } else if (kw == "edge") {
            std::string from, to;
            if (!(ss >> from >> to)) die("bad edge line", std::to_string(lineno));
            edges.push_back({from, to});
        } else {
            die("unknown plan directive", kw);
        }
    }
    printf("plan: %s nodes=%zu edges=%zu bufs=%zu\n", plan_path.c_str(), nodes.size(),
           edges.size(), g_bufs.size());
    // Read each unique in-file path once (content cache; --io-cache maps many
    // buffer names to one sha256 file, --pool-in-files to one pool file).
    {
        std::map<std::string, std::vector<uint8_t>> cache;
        for (auto &inf : g_in_files) {
            auto it = cache.find(inf.second);
            if (it == cache.end()) {
                std::ifstream fi(inf.second, std::ios::binary);
                if (!fi) die("cannot open in-file", inf.second);
                std::vector<uint8_t> data((std::istreambuf_iterator<char>(fi)),
                                          std::istreambuf_iterator<char>());
                it = cache.emplace(inf.second, std::move(data)).first;
            }
            write_buf(inf.first, 0, it->second);
        }
    }
    int rc = run_graph_nodes(rt, nodes, edges, gopts);
    if (rc) {
        fprintf(stderr, "graph run failed rc=%d\n", rc);
        free_all_bufs();
        if (!keep_mods) unload_all_mods();
        return rc;
    }
    // ---- post-run buffer summaries -------------------------------------------
    for (auto &b : g_bufs) {
        if (b.alias) continue;
        auto v = read_buf(b.name, 0, b.size);
        uint64_t diff = 0;
        for (uint8_t x : v)
            if (x != 0x55) diff++;
        printf("buf %-10s va=0x%llx size=%llu fnv64=%016llx changed_vs_0x55=%llu\n",
               b.name.c_str(), (unsigned long long)b.va, (unsigned long long)b.size,
               (unsigned long long)fnv64(v.data(), v.size()), (unsigned long long)diff);
    }
    for (auto &d : dumps) {
        Buffer *b = find_buf(d.name);
        if (!b) {
            fprintf(stderr, "dump: no buffer %s\n", d.name.c_str());
            continue;
        }
        uint64_t n = d.n < b->size ? d.n : b->size;
        auto v = read_buf(d.name, 0, n);
        printf("dump %s (%llu bytes):\n", d.name.c_str(), (unsigned long long)n);
        for (uint64_t i = 0; i < n; i += 16) {
            printf("  %04llx:", (unsigned long long)i);
            for (uint64_t j = i; j < n && j < i + 16; j++) printf(" %02x", v[j]);
            printf("\n");
        }
    }
    for (auto &o : out_files) {
        Buffer *b = find_buf(o.name);
        if (!b) {
            fprintf(stderr, "out-file: no buffer %s\n", o.name.c_str());
            continue;
        }
        auto v = read_buf(o.name, 0, b->size);
        FILE *of = fopen(o.path.c_str(), "wb");
        if (!of) {
            fprintf(stderr, "cannot write %s\n", o.path.c_str());
            continue;
        }
        fwrite(v.data(), 1, v.size(), of);
        fclose(of);
        printf("wrote %s <- buf %s (%zu bytes)\n", o.path.c_str(), o.name.c_str(), v.size());
    }
    free_all_bufs();
    if (!keep_mods) unload_all_mods();
    return 0;
}

static int run_plan(const std::string &plan_path, const GraphOpts &gopts,
                    const std::vector<OutFileReq> &out_files,
                    const std::vector<DumpReq> &dumps) {
    Rt rt;
    if (rt_init(rt)) return 3;
    return run_plan_on(rt, plan_path, gopts, out_files, dumps, false);
}

// ---- batch mode: one process / one Rt / modules kept resident ---------------
// Batch file: one job per line, tokens `key=value`:
//   plan=<path> in_list=<path> out_list=<path> elf_dir=<dir>
//   [split_nodes=N] [no_inspect=0|1] [iters=N]
// Paths must not contain spaces.  A failed job stops the batch immediately.
static bool load_list_file(const std::string &lp, bool is_in,
                           std::vector<OutFileReq> &out_files) {
    std::ifstream lf(lp);
    if (!lf) {
        fprintf(stderr, "error: cannot open list file %s\n", lp.c_str());
        return false;
    }
    std::string ln;
    while (std::getline(lf, ln)) {
        if (ln.empty() || ln[0] == '#') continue;
        std::istringstream ls(ln);
        std::string nm, fp;
        if (!(ls >> nm >> fp)) {
            fprintf(stderr, "error: bad list line: %s\n", ln.c_str());
            return false;
        }
        if (is_in)
            g_in_files.push_back({nm, fp});
        else
            out_files.push_back({nm, fp});
    }
    return true;
}

static int run_batch(const std::string &batch_path) {
    std::ifstream bf(batch_path);
    if (!bf) die("cannot open batch file", batch_path);
    Rt rt;
    if (rt_init(rt)) return 3;
    std::string ln;
    int job = 0;
    while (std::getline(bf, ln)) {
        if (ln.empty() || ln[0] == '#') continue;
        std::istringstream ss(ln);
        std::string tok, plan, in_list, out_list, elf_dir;
        GraphOpts gopts;
        bool have_plan = false;
        while (ss >> tok) {
            size_t eq = tok.find('=');
            if (eq == std::string::npos) die("bad batch token", tok);
            std::string k = tok.substr(0, eq), v = tok.substr(eq + 1);
            if (k == "plan") {
                plan = v;
                have_plan = true;
            } else if (k == "in_list")
                in_list = v;
            else if (k == "out_list")
                out_list = v;
            else if (k == "elf_dir")
                elf_dir = v;
            else if (k == "split_nodes")
                gopts.split_nodes = (int)parse_u64(v);
            else if (k == "no_inspect")
                gopts.no_inspect = (parse_u64(v) != 0);
            else if (k == "iters")
                gopts.iters = (int)parse_u64(v);
            else
                die("unknown batch key", k);
        }
        if (!have_plan) die("batch job missing plan=", std::to_string(job));
        job++;
        g_in_files.clear();
        std::vector<OutFileReq> out_files;
        std::vector<DumpReq> dumps;
        if (!in_list.empty() && !load_list_file(in_list, true, out_files))
            return 7;
        if (!out_list.empty() && !load_list_file(out_list, false, out_files))
            return 7;
        g_elf_dir = elf_dir;
        printf("batch job %d: plan=%s in=%zu out=%zu split=%d no_inspect=%d\n",
               job, plan.c_str(), g_in_files.size(), out_files.size(),
               gopts.split_nodes, gopts.no_inspect ? 1 : 0);
        int rc = run_plan_on(rt, plan, gopts, out_files, dumps, true);
        if (rc) {
            printf("BATCH_JOB_FAIL %d rc=%d\n", job, rc);
            free_all_bufs();
            unload_all_mods();
            return rc;
        }
        printf("BATCH_JOB_OK %d\n", job);
    }
    free_all_bufs();
    unload_all_mods();
    printf("BATCH_DONE jobs=%d\n", job);
    return 0;
}

static void usage() {
    printf("usage: xmnpu_kgraph_run --plan FILE [options] | --batch FILE | --selftest [--elf-dir DIR]\n"
           "  --iters N --split-nodes N --mem-flag N --chain --clobber-after-add --lib PATH\n"
           "  --out-file NAME:PATH --dump NAME[:N] --elf-dir DIR --verbose --no-inspect\n"
           "  --batch FILE  (one job per line: plan=... in_list=... out_list=... elf_dir=...\n"
           "                 [split_nodes=N] [no_inspect=0|1] [iters=N]; single Rt, modules resident)\n");
}

int main(int argc, char **argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    std::string plan, lib, batch;
    bool selftest_mode = false;
    GraphOpts gopts;
    std::vector<OutFileReq> out_files;
    std::vector<DumpReq> dumps;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) die("missing value for", a);
            return argv[++i];
        };
        if (a == "--plan")
            plan = next();
        else if (a == "--batch")
            batch = next();
        else if (a == "--selftest")
            selftest_mode = true;
        else if (a == "--elf-dir")
            g_elf_dir = next();
        else if (a == "--iters")
            gopts.iters = (int)parse_u64(next());
        else if (a == "--split-nodes")
            gopts.split_nodes = (int)parse_u64(next());
        else if (a == "--mem-flag")
            g_mem_flag = (int)parse_u64(next());
        else if (a == "--chain")
            gopts.chain = true;
        else if (a == "--clobber-after-add")
            gopts.clobber = true;
        else if (a == "--lib")
            lib = next();
        else if (a == "--out-file") {
            auto v = next();
            auto p = split_char(v, ':');
            if (p.size() < 2) die("bad --out-file", v);
            size_t colon = v.find(':');
            out_files.push_back({v.substr(0, colon), v.substr(colon + 1)});
        } else if (a == "--in-file") {
            auto v = next();
            size_t colon = v.find(':');
            if (colon == std::string::npos) die("bad --in-file", v);
            g_in_files.push_back({v.substr(0, colon), v.substr(colon + 1)});
        } else if (a == "--in-list" || a == "--out-list") {
            // batch form: file with one "<buffer> <path>" per line (# comments ok)
            std::string lp = next();
            std::ifstream lf(lp);
            if (!lf) die("cannot open list file", lp);
            std::string ln;
            while (std::getline(lf, ln)) {
                if (ln.empty() || ln[0] == '#') continue;
                std::istringstream ls(ln);
                std::string nm, fp;
                if (!(ls >> nm >> fp)) die("bad list line", ln);
                if (a == "--in-list")
                    g_in_files.push_back({nm, fp});
                else
                    out_files.push_back({nm, fp});
            }
        } else if (a == "--dump") {
            auto v = next();
            std::string name = v;
            uint64_t n = 64;
            size_t colon = v.find(':');
            if (colon != std::string::npos) {
                name = v.substr(0, colon);
                n = parse_u64(v.substr(colon + 1));
            }
            dumps.push_back({name, n});
        } else if (a == "--verbose")
            g_verbose = true;
        else if (a == "--no-inspect")
            gopts.no_inspect = true;
        else if (a == "--help" || a == "-h") {
            usage();
            return 0;
        } else {
            die("unknown option", a);
        }
    }
    load_lib(lib.c_str());
    bind_api();
    if (selftest_mode) {
        std::string dir = g_elf_dir.empty() ? "/data/local/tmp/fsr4_npu/xmnpu" : g_elf_dir;
        int rc = selftest(dir, gopts.iters > 1 ? gopts.iters : 1);
        return rc;
    }
    if (!batch.empty()) {
        if (!plan.empty()) {
            fprintf(stderr, "error: --batch and --plan are mutually exclusive\n");
            return 2;
        }
        return run_batch(batch);
    }
    if (plan.empty()) {
        usage();
        return 2;
    }
    return run_plan(plan, gopts, out_files, dumps);
}
