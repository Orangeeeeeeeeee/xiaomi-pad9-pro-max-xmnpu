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
//   --timing           opt-in: emit one machine-readable TIMING JSON line per plan/batch job
//                      (phase ms/calls/bytes; default output unchanged when flag absent)
//   --quiet            opt-in: suppress per-node/alloc/elf/deps/graph logs and skip the
//                      post-run fnv64/changed buffer scan (explicitly marked in output;
//                      default safety/checks unchanged when flag absent)
//   --reuse N          opt-in R1: run N frames in one process, reusing modules, buffers,
//                      aliases, segment graphs and execs; each frame resets buffers to
//                      their plan init and reloads in-files; output paths containing
//                      {frame} expand per frame (otherwise frame>=1 gets ".frame<k>").
//                      --serve N is an alias for --reuse N.  Default one-shot unchanged.
//   --reuse-subgraph   opt-in R1c (requires --reuse/--serve): build each plan segment as
//                      ONE midaSubgraph (midaSubgraphCreate/AddKernelNode/Instantiate/
//                      StreamLaunchSubgraphAsync) instead of a graph of kernel nodes.
//                      Nodes run in add order (plan order); each resident segment costs
//                      O(1) driver buffers instead of ~3 per kernel node.
//                      R1c appends a barrier (mode=0) followed by a global cache flush
//                      node (l1c_mode=4, l2c_mode=2, cache_type=20) after every kernel
//                      node to make TMA stores visible to later reads of reused buffers
//                      (1080p FSR4 R1c p13 stale-read fix, verified 2026-12-24).
//   --reuse-subgraph-no-cache-flush  diagnostic/ablation: keep the per-node barrier but
//                      skip the cache flush node (reproduces the R1c stale-read bug).
//   --reuse-fd-budget N  opt-in R1c: override the automatic handle-budget preflight run
//                      before every segment instantiate (default min(RLIMIT_NOFILE,
//                      32768)-64).  Exceeding it refuses cleanly with exit code 12
//                      instead of exhausting driver handles mid-instantiate.
//   --frames N         reuse-path frame count (default 1; requires a reuse mode such as
//                      --reuse-stream/--reuse-subgraph, or use --reuse/--serve N alone).
//                      Equivalent to --reuse N when no reuse mode is selected; if both
//                      --frames and --reuse/--serve are passed they must agree.
//   --frame-seed BASE  opt-in deterministic per-frame input rewrite: frame k rewrites
//                      every in-file buffer with splitmix64 bytes seeded by (BASE+k,
//                      in-file path), keeping the file's length.  Without this flag each
//                      frame reloads the same in-files (R1/R2 default, unchanged).
//   --out-list paths may contain {frame} and missing parent directories are created.
//
// Kernel ABI notes: see xmnpu_elf_run.cpp / notes/xmnpu-runner.md.
// Buffer init "in": byte i = (i*37+11)&0xff; "out": 0x55 sentinel.

#include <dlfcn.h>
#include <time.h>
#include <dirent.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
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
// midaSubgraphAddCacheFlushNode params (48 bytes).  Layout verified against
// libxnumd CacheFlushNodeImpl::PrintInfo/ParamsCheck and the xnnl template
// (l1c_mode=4, l2c_mode=2, cache_type=20, va/len 0 => global flush).
struct midaCacheFlushParams {
    uint32_t reserved00;
    uint32_t l1b_invalid;
    uint32_t l2b_invalid;
    uint32_t l1c_mode;
    uint32_t l2c_mode;
    uint32_t reserved14;
    uint64_t l1c_va_base;
    uint64_t l1c_va_len;
    uint32_t cache_type;
    uint32_t reserved2c;
};
static_assert(sizeof(midaCacheFlushParams) == 48, "cache flush params ABI");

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
    // Optional R1c subgraph path (dlsym only: absent symbols keep R0/R1 behavior).
    int (*sub_create)(void **, void *, void *);
    int (*sub_add)(void **, void *, uint32_t, void *);
    int (*sub_barrier)(void **, void *, uint32_t, void *);
    int (*sub_cache_flush)(void **, void *, uint32_t, void *);
    int (*sub_inst)(void **, void *, midaSubgraphExecParams *);
    int (*sub_destroy)(void *);
    int (*sub_exec_destroy)(void *);
    int (*sub_launch)(void *, midaLaunchConfig *, void *);
};
static api_t *A = nullptr;
static void *g_hnumd = nullptr;
static bool g_verbose = false;
static std::string g_elf_dir;
static int g_mem_flag = 5;
static bool g_timing_on = false;
static bool g_quiet = false;
static bool g_reuse_progress = false;
static bool g_reuse_subgraph = false;
static bool g_reuse_stream = false;
static const char *reuse_progress_prefix() { return g_reuse_stream ? "R2P" : "R1P"; }
static int g_timing_job = 0;

// R0 instrumentation: all fields are only touched when g_timing_on is true.
struct PhaseStat {
    double ms = 0.0;
    uint64_t calls = 0;
    uint64_t bytes = 0;
};
struct Timing {
    std::string label;
    double start_ms = 0.0;
    PhaseStat plan_parse, build, instantiate, input_load, launch, stream_sync, device_sync;
    PhaseStat post_fnv, dump, write, graph_destroy, buffer_free, mod_unload;
    PhaseStat reset;  // R1 reuse: per-frame buffer init reset (not emitted in one-shot TIMING)
    PhaseStat alloc, alloc_init, module_load, inspect;
    uint64_t plan_lines = 0, plan_bytes = 0;
    uint64_t nodes = 0, edges = 0, bufs = 0, segments = 0;
    uint64_t inst_calls = 0, launch_calls = 0;
    uint64_t graph_nodes = 0, graph_deps = 0;
    uint64_t mod_loads = 0, elf_bytes = 0;
    uint64_t alloc_calls = 0, alloc_req_bytes = 0, alloc_bytes = 0;
    uint64_t input_files = 0, input_unique_files = 0, input_read_bytes = 0, input_write_bytes = 0;
    uint64_t fnv_buffers = 0, fnv_bytes = 0, fnv_skipped = 0;
    uint64_t out_files = 0, out_bytes = 0;
    uint64_t dump_calls = 0, dump_bytes = 0;
};
static Timing g_timing;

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
    A->sub_create = reinterpret_cast<int (*)(void **, void *, void *)>(
        dlsym(g_hnumd, "midaSubgraphCreate"));
    A->sub_add = reinterpret_cast<int (*)(void **, void *, uint32_t, void *)>(
        dlsym(g_hnumd, "midaSubgraphAddKernelNode"));
    A->sub_barrier = reinterpret_cast<int (*)(void **, void *, uint32_t, void *)>(
        dlsym(g_hnumd, "midaSubgraphAddBarrierNode"));
    A->sub_cache_flush = reinterpret_cast<int (*)(void **, void *, uint32_t, void *)>(
        dlsym(g_hnumd, "midaSubgraphAddCacheFlushNode"));
    A->sub_inst = reinterpret_cast<int (*)(void **, void *, midaSubgraphExecParams *)>(
        dlsym(g_hnumd, "midaSubgraphInstantiate"));
    A->sub_destroy =
        reinterpret_cast<int (*)(void *)>(dlsym(g_hnumd, "midaSubgraphDestroy"));
    A->sub_exec_destroy =
        reinterpret_cast<int (*)(void *)>(dlsym(g_hnumd, "midaSubgraphExecDestroy"));
    A->sub_launch = reinterpret_cast<int (*)(void *, midaLaunchConfig *, void *)>(
        dlsym(g_hnumd, "midaStreamLaunchSubgraphAsync"));
}

static double now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}

// ---- opt-in timing (R0): all counters are touched only when --timing is set ----
static std::string json_escape(const std::string &s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') {
            o += '\\';
            o += (char)c;
        } else if (c == '\n') {
            o += "\\n";
        } else if (c == '\r') {
            o += "\\r";
        } else if (c == '\t') {
            o += "\\t";
        } else if (c < 0x20) {
            char buf[8];
            snprintf(buf, sizeof buf, "\\u%04x", c);
            o += buf;
        } else {
            o += (char)c;
        }
    }
    return o;
}
static void timing_begin(const std::string &label) {
    if (!g_timing_on) return;
    g_timing = Timing();
    g_timing.label = label;
    g_timing.start_ms = now_ms();
}
static void add_phase(PhaseStat &p, double t0) {
    if (!g_timing_on) return;
    p.ms += now_ms() - t0;
    p.calls++;
}
static void emit_timing(int rc) {
    if (!g_timing_on) return;
    double total = now_ms() - g_timing.start_ms;
    double sync_ms = g_timing.stream_sync.ms + g_timing.device_sync.ms;
    double teardown_ms = g_timing.graph_destroy.ms + g_timing.buffer_free.ms +
                         g_timing.mod_unload.ms;
    printf("TIMING {\"schema\":\"xmnpu.runner.timing.v1\",\"label\":\"%s\",\"job\":%d,"
           "\"rc\":%d,\"quiet\":%s,\"fnv_skipped\":%s,\"total_ms\":%.3f,\"upload_ms\":0.0,"
           "\"launch_sync_ms\":%.3f,\"sync_ms\":%.3f,\"teardown_ms\":%.3f,\"phases\":{",
           json_escape(g_timing.label).c_str(), g_timing_job, rc, g_quiet ? "true" : "false",
           g_quiet ? "true" : "false", total, g_timing.launch.ms + sync_ms, sync_ms,
           teardown_ms);
    bool first = true;
    auto ph = [&](const char *name, const PhaseStat &p) {
        printf("%s\"%s\":{\"ms\":%.3f,\"calls\":%llu,\"bytes\":%llu}", first ? "" : ",",
               name, p.ms, (unsigned long long)p.calls, (unsigned long long)p.bytes);
        first = false;
    };
    ph("plan_parse", g_timing.plan_parse);
    ph("alloc", g_timing.alloc);
    ph("alloc_init", g_timing.alloc_init);
    ph("input_load", g_timing.input_load);
    ph("module_load", g_timing.module_load);
    ph("build", g_timing.build);
    ph("inspect", g_timing.inspect);
    ph("instantiate", g_timing.instantiate);
    ph("launch", g_timing.launch);
    ph("stream_sync", g_timing.stream_sync);
    ph("device_sync", g_timing.device_sync);
    ph("post_fnv", g_timing.post_fnv);
    ph("dump", g_timing.dump);
    ph("write", g_timing.write);
    ph("graph_destroy", g_timing.graph_destroy);
    ph("buffer_free", g_timing.buffer_free);
    ph("mod_unload", g_timing.mod_unload);
    printf("},\"counters\":{\"plan_lines\":%llu,\"plan_bytes\":%llu,\"nodes\":%llu,"
           "\"edges\":%llu,\"bufs\":%llu,\"segments\":%llu,\"inst_calls\":%llu,"
           "\"launch_calls\":%llu,\"graph_nodes\":%llu,\"graph_deps\":%llu,"
           "\"mod_loads\":%llu,\"elf_bytes\":%llu,\"alloc_calls\":%llu,"
           "\"alloc_req_bytes\":%llu,\"alloc_bytes\":%llu,\"input_files\":%llu,"
           "\"input_unique_files\":%llu,\"input_read_bytes\":%llu,"
           "\"input_write_bytes\":%llu,\"fnv_buffers\":%llu,\"fnv_bytes\":%llu,"
           "\"fnv_skipped\":%llu,\"out_files\":%llu,\"out_bytes\":%llu,"
           "\"dump_calls\":%llu,\"dump_bytes\":%llu},"
           "\"note\":\"upload is host adb push; runner measures input_load; plan_parse "
           "includes nested alloc; launch/stream_sync/device_sync separate\"}\n",
           (unsigned long long)g_timing.plan_lines, (unsigned long long)g_timing.plan_bytes,
           (unsigned long long)g_timing.nodes, (unsigned long long)g_timing.edges,
           (unsigned long long)g_timing.bufs, (unsigned long long)g_timing.segments,
           (unsigned long long)g_timing.inst_calls, (unsigned long long)g_timing.launch_calls,
           (unsigned long long)g_timing.graph_nodes, (unsigned long long)g_timing.graph_deps,
           (unsigned long long)g_timing.mod_loads, (unsigned long long)g_timing.elf_bytes,
           (unsigned long long)g_timing.alloc_calls, (unsigned long long)g_timing.alloc_req_bytes,
           (unsigned long long)g_timing.alloc_bytes, (unsigned long long)g_timing.input_files,
           (unsigned long long)g_timing.input_unique_files,
           (unsigned long long)g_timing.input_read_bytes,
           (unsigned long long)g_timing.input_write_bytes,
           (unsigned long long)g_timing.fnv_buffers, (unsigned long long)g_timing.fnv_bytes,
           (unsigned long long)g_timing.fnv_skipped, (unsigned long long)g_timing.out_files,
           (unsigned long long)g_timing.out_bytes, (unsigned long long)g_timing.dump_calls,
           (unsigned long long)g_timing.dump_bytes);
    fflush(stdout);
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
    double ta = g_timing_on ? now_ms() : 0.0;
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
    double ti = g_timing_on ? now_ms() : 0.0;
    if (init == 1)
        fill_pattern(b.cpu, size);
    else if (init == 2)
        memset(b.cpu, 0x55, size);
    else
        memset(b.cpu, 0, size);
    A->mem_cache_end(b.mem);
    if (g_timing_on) {
        double te = now_ms();
        g_timing.alloc.ms += te - ta;
        g_timing.alloc.calls++;
        g_timing.alloc.bytes += size;
        g_timing.alloc_init.ms += te - ti;
        g_timing.alloc_init.calls++;
        g_timing.alloc_init.bytes += size;
        g_timing.alloc_calls++;
        g_timing.alloc_req_bytes += size;
        g_timing.alloc_bytes += want;
    }
    if (!g_quiet)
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
        double tm = g_timing_on ? now_ms() : 0.0;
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
        if (!g_quiet)
            printf("elf file: %s size=%zu magic=%02x %02x %02x %02x\n", path.c_str(),
                   m.data.size(), m.data[0], m.data[1], m.data[2], m.data[3]);
        if (m.data.size() < 64 || m.data[0] != 0x7f || m.data[1] != 'E' || m.data[2] != 'L' ||
            m.data[3] != 'F') {
            fprintf(stderr, "not an ELF file: %s\n", path.c_str());
            return {5, nullptr};
        }
        int rc = A->mod_load(&m.mod, rt.dev, m.data.data(), (uint32_t)m.data.size());
        if (g_timing_on) {
            g_timing.module_load.ms += now_ms() - tm;
            g_timing.module_load.calls++;
        }
        if (!g_quiet || rc || !m.mod)
            printf("midaModuleLoadData -> %d mod=%p\n", rc, m.mod);
        if (rc || !m.mod) return {5, nullptr};
        if (g_timing_on) {
            g_timing.mod_loads++;
            g_timing.elf_bytes += m.data.size();
        }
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
    if (!g_quiet || rc || !fn)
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
    bool reuse_progress = false;
    bool reuse_preload = false;
    bool reuse_subgraph = false;
    bool reuse_subgraph_no_barrier = false;
    bool reuse_subgraph_no_cache_flush = false;
    bool reuse_stream = false;
    uint64_t reuse_fd_budget = 0;
    bool frames_explicit = false;
    bool frame_seed_given = false;
    uint64_t frame_seed = 0;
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
    double tb = g_timing_on ? now_ms() : 0.0;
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
        if (!g_quiet)
            printf("node %-4s kernel=%-16s fn=%p args=%zu dispatch=%u,%u,%u block=%u,%u,%u "
                   "shared=%u il=%u tr=%u\n",
                   nd.id.c_str(), nd.kernel.c_str(), nd.fn, nd.params.size(), nd.dispatch[0],
                   nd.dispatch[1], nd.dispatch[2], nd.block[0], nd.block[1], nd.block[2],
                   nd.shared, nd.interleave, nd.traversal);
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
    if (g_timing_on) {
        add_phase(g_timing.build, tb);
        g_timing.nodes = nodes.size();
        g_timing.edges = edges.size();
        g_timing.bufs = g_bufs.size();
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
            double tseg = g_timing_on ? now_ms() : 0.0;
            if (g_timing_on) g_timing.segments++;
            void *graph = nullptr;
            int rc = A->g_create(&graph, rt.dev);
            if (!g_quiet || rc || !graph)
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
                if (g_timing_on) g_timing.graph_nodes++;
                if (!g_quiet || rc || !h)
                    printf("midaGraphAddKernelNode[%s] -> %d node=%p deps=%zu\n", nd.id.c_str(),
                           rc, h, dh.size());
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
                if (g_timing_on) g_timing.graph_deps++;
                if (!g_quiet || rc)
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
                    if (g_timing_on) g_timing.graph_deps++;
                    if (!g_quiet || rc)
                        printf("midaGraphAddDependencies(chain %s->%s) -> %d\n",
                               nodes[seg_start + i - 1].id.c_str(),
                               nodes[seg_start + i].id.c_str(), rc);
                    if (rc) {
                        if (A->g_destroy) A->g_destroy(graph);
                        return 7;
                    }
                }
            }
            if (round == 0) {
                double tins = g_timing_on ? now_ms() : 0.0;
                if (!o.no_inspect && !g_quiet) {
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
                } else if (o.no_inspect && !g_quiet) {
                    printf("graph inspection skipped (--no-inspect)\n");
                }
                if (g_timing_on) add_phase(g_timing.inspect, tins);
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
                if (!g_quiet)
                    printf("clobber-after-add: blobs->0xEE, xps.data=NULL, xn.params=NULL, "
                           "xn.func=NULL\n");
            }
            if (g_timing_on) add_phase(g_timing.build, tseg);
            void *exec = nullptr;
            double t0 = now_ms();
            if (!g_quiet) {
                printf("instantiate: graph nodes=%zu (segment %zu..%zu)\n", seg_len, seg_start,
                       seg_end - 1);
                fflush(stdout);
            }
            rc = A->g_inst(&exec, graph);
            double tinst = now_ms() - t0;
            if (g_timing_on) {
                g_timing.instantiate.ms += tinst;
                g_timing.instantiate.calls++;
                g_timing.inst_calls++;
            }
            if (!g_quiet || rc || !exec)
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
                double tl0 = l0;
                int lrc = A->g_launch(exec, nullptr, rt.stream);
                double tlaunch = g_timing_on ? now_ms() : 0.0;
                int src = lrc == 0 ? A->stream_sync(rt.stream) : lrc;
                double tstream = g_timing_on ? now_ms() : 0.0;
                int drc = (lrc == 0 && src == 0) ? A->dev_sync(rt.dev) : (src ? src : lrc);
                double dt = now_ms() - l0;
                if (g_timing_on) {
                    double lend = l0 + dt;
                    g_timing.launch.ms += tlaunch - tl0;
                    g_timing.launch.calls++;
                    if (lrc == 0) {
                        g_timing.stream_sync.ms += tstream - tlaunch;
                        g_timing.stream_sync.calls++;
                    }
                    if (lrc == 0 && src == 0) {
                        g_timing.device_sync.ms += lend - tstream;
                        g_timing.device_sync.calls++;
                    }
                    g_timing.launch_calls++;
                }
                sum += dt;
                if (!g_quiet || lrc || src || drc)
                    printf("LaunchGraphAsync=%d StreamSync=%d DeviceSync=%d (%.3f ms)\n", lrc, src,
                           drc, dt);
                if (lrc || src || drc) fail = 1;
            }
            double td = g_timing_on ? now_ms() : 0.0;
            if (A->g_exec_destroy) A->g_exec_destroy(exec);
            if (A->g_destroy) A->g_destroy(graph);
            if (g_timing_on) add_phase(g_timing.graph_destroy, td);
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
    timing_begin(plan_path);
    if (g_quiet)
        printf("QUIET mode: per-node/alloc/elf/deps/graph logs suppressed; post-run "
               "fnv64/changed buffer scan skipped (explicit --quiet; outputs unchanged)\n");
    double tp = g_timing_on ? now_ms() : 0.0;
    std::ifstream f(plan_path);
    if (!f) die("cannot open plan", plan_path);
    if (g_timing_on) {
        f.seekg(0, std::ios::end);
        std::streamoff sz = f.tellg();
        g_timing.plan_bytes = sz > 0 ? (uint64_t)sz : 0;
        f.seekg(0, std::ios::beg);
    }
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
    if (g_timing_on) {
        g_timing.plan_lines = (uint64_t)lineno;
        add_phase(g_timing.plan_parse, tp);
    }
    printf("plan: %s nodes=%zu edges=%zu bufs=%zu\n", plan_path.c_str(), nodes.size(),
           edges.size(), g_bufs.size());
    // Read each unique in-file path once (content cache; --io-cache maps many
    // buffer names to one sha256 file, --pool-in-files to one pool file).
    double ti = g_timing_on ? now_ms() : 0.0;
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
                if (g_timing_on) {
                    g_timing.input_unique_files++;
                    g_timing.input_read_bytes += it->second.size();
                }
            }
            if (g_timing_on) {
                g_timing.input_files++;
                g_timing.input_write_bytes += it->second.size();
            }
            write_buf(inf.first, 0, it->second);
        }
    }
    if (g_timing_on) add_phase(g_timing.input_load, ti);
    int rc = run_graph_nodes(rt, nodes, edges, gopts);
    if (rc) {
        fprintf(stderr, "graph run failed rc=%d\n", rc);
        double tf = g_timing_on ? now_ms() : 0.0;
        free_all_bufs();
        if (g_timing_on) add_phase(g_timing.buffer_free, tf);
        double tu = g_timing_on ? now_ms() : 0.0;
        if (!keep_mods) unload_all_mods();
        if (g_timing_on && !keep_mods) add_phase(g_timing.mod_unload, tu);
        emit_timing(rc);
        return rc;
    }
    // ---- post-run buffer summaries -------------------------------------------
    if (g_quiet) {
        if (g_timing_on) g_timing.fnv_skipped = 1;
        size_t nb = 0;
        for (auto &b : g_bufs)
            if (!b.alias) nb++;
        printf("buf-summary skipped (--quiet): %zu non-alias buffers; fnv64/changed_vs_0x55 "
               "not computed\n",
               nb);
    } else {
        double tf = g_timing_on ? now_ms() : 0.0;
        for (auto &b : g_bufs) {
            if (b.alias) continue;
            auto v = read_buf(b.name, 0, b.size);
            uint64_t diff = 0;
            for (uint8_t x : v)
                if (x != 0x55) diff++;
            printf("buf %-10s va=0x%llx size=%llu fnv64=%016llx changed_vs_0x55=%llu\n",
                   b.name.c_str(), (unsigned long long)b.va, (unsigned long long)b.size,
                   (unsigned long long)fnv64(v.data(), v.size()), (unsigned long long)diff);
            if (g_timing_on) {
                g_timing.post_fnv.calls++;
                g_timing.post_fnv.bytes += b.size;
                g_timing.fnv_buffers++;
                g_timing.fnv_bytes += b.size;
            }
        }
        if (g_timing_on) g_timing.post_fnv.ms += now_ms() - tf;
    }
    double tdump = g_timing_on ? now_ms() : 0.0;
    for (auto &d : dumps) {
        Buffer *b = find_buf(d.name);
        if (!b) {
            fprintf(stderr, "dump: no buffer %s\n", d.name.c_str());
            continue;
        }
        uint64_t n = d.n < b->size ? d.n : b->size;
        auto v = read_buf(d.name, 0, n);
        if (g_timing_on) {
            g_timing.dump.calls++;
            g_timing.dump.bytes += n;
            g_timing.dump_calls++;
            g_timing.dump_bytes += n;
        }
        printf("dump %s (%llu bytes):\n", d.name.c_str(), (unsigned long long)n);
        for (uint64_t i = 0; i < n; i += 16) {
            printf("  %04llx:", (unsigned long long)i);
            for (uint64_t j = i; j < n && j < i + 16; j++) printf(" %02x", v[j]);
            printf("\n");
        }
    }
    if (g_timing_on) g_timing.dump.ms += now_ms() - tdump;
    double twrite = g_timing_on ? now_ms() : 0.0;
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
        if (g_timing_on) {
            g_timing.write.calls++;
            g_timing.write.bytes += v.size();
            g_timing.out_files++;
            g_timing.out_bytes += v.size();
        }
        printf("wrote %s <- buf %s (%zu bytes)\n", o.path.c_str(), o.name.c_str(), v.size());
    }
    if (g_timing_on) g_timing.write.ms += now_ms() - twrite;
    double tfree = g_timing_on ? now_ms() : 0.0;
    free_all_bufs();
    if (g_timing_on) add_phase(g_timing.buffer_free, tfree);
    double tunload = g_timing_on ? now_ms() : 0.0;
    if (!keep_mods) unload_all_mods();
    if (g_timing_on && !keep_mods) add_phase(g_timing.mod_unload, tunload);
    emit_timing(0);
    return 0;
}

static int run_plan(const std::string &plan_path, const GraphOpts &gopts,
                    const std::vector<OutFileReq> &out_files,
                    const std::vector<DumpReq> &dumps) {
    Rt rt;
    if (rt_init(rt)) return 3;
    return run_plan_on(rt, plan_path, gopts, out_files, dumps, false);
}

// ---- R1 reuse mode: build/instantiate once, reset buffers + reload inputs per frame ----
// Opt-in (--reuse N / --serve N).  Default one-shot and batch paths are untouched.
struct ReuseSeg {
    void *graph = nullptr;
    void *sub = nullptr;
    void *exec = nullptr;
    // R2 stream mode only: node range used to rebuild the graph in every frame.
    size_t start = 0;
    size_t len = 0;
};

static int parse_plan_reuse(Rt &rt, const std::string &plan_path,
                            std::vector<NodeDef> &nodes,
                            std::vector<std::pair<std::string, std::string>> &edges,
                            uint64_t &plan_lines, uint64_t &plan_bytes) {
    std::ifstream f(plan_path);
    if (!f) die("cannot open plan", plan_path);
    plan_bytes = 0;
    {
        std::ifstream fs(plan_path, std::ios::binary);
        fs.seekg(0, std::ios::end);
        std::streamoff sz = fs.tellg();
        plan_bytes = sz > 0 ? (uint64_t)sz : 0;
    }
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
    plan_lines = (uint64_t)lineno;
    return 0;
}

// Build xnodes/xparams once, validating the graph before any segment is created.
static int prepare_reuse_nodes(Rt &rt, std::vector<NodeDef> &nodes,
                               const std::vector<std::pair<std::string, std::string>> &edges) {
    if (nodes.empty()) {
        fprintf(stderr, "error: empty node list\n");
        return 7;
    }
    if (g_reuse_progress) {
        fprintf(stderr, "%s prepare start nodes=%zu edges=%zu\n", reuse_progress_prefix(),
                nodes.size(), edges.size());
        fflush(stderr);
    }
    double tb = g_timing_on ? now_ms() : 0.0;
    for (size_t ni = 0; ni < nodes.size(); ni++) {
        auto &nd = nodes[ni];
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
        if (!g_quiet)
            printf("node %-4s kernel=%-16s fn=%p args=%zu dispatch=%u,%u,%u block=%u,%u,%u "
                   "shared=%u il=%u tr=%u\n",
                   nd.id.c_str(), nd.kernel.c_str(), nd.fn, nd.params.size(), nd.dispatch[0],
                   nd.dispatch[1], nd.dispatch[2], nd.block[0], nd.block[1], nd.block[2],
                   nd.shared, nd.interleave, nd.traversal);
        if (g_reuse_progress && ((ni + 1) % 20000 == 0 || ni + 1 == nodes.size())) {
            fprintf(stderr, "%s prepare %zu/%zu bufs=%zu\n", reuse_progress_prefix(), ni + 1,
                    nodes.size(), g_bufs.size());
            fflush(stderr);
        }
    }
    if (g_reuse_progress) {
        fprintf(stderr, "%s validate start\n", reuse_progress_prefix());
        fflush(stderr);
    }
    std::map<std::string, size_t> id2idx;
    for (size_t i = 0; i < nodes.size(); i++) {
        if (id2idx.count(nodes[i].id)) die("duplicate node id", nodes[i].id);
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
    if (g_timing_on) {
        add_phase(g_timing.build, tb);
        g_timing.nodes = nodes.size();
        g_timing.edges = edges.size();
        g_timing.bufs = g_bufs.size();
    }
    if (g_reuse_progress) {
        fprintf(stderr, "%s prepare done bufs=%zu\n", reuse_progress_prefix(), g_bufs.size());
        fflush(stderr);
    }
    return 0;
}

static int count_open_fds() {
    DIR *d = opendir("/proc/self/fd");
    if (!d) return -1;
    int n = 0;
    while (struct dirent *e = readdir(d)) {
        if (e->d_name[0] == '.') continue;
        n++;
    }
    closedir(d);
    return n;
}

// Driver handle budget: R1b 1080p crashed inside seg=3 instantiate after ~32,752
// driver allocations succeeded (midaMemoryAlloc -> 9), i.e. the ~32,768 fd/handle
// limit.  Use min(RLIMIT_NOFILE, 32768) minus a 64-fd reserve unless overridden.
static uint64_t reuse_fd_budget(const GraphOpts &o) {
    if (o.reuse_fd_budget > 0) return o.reuse_fd_budget;
    uint64_t cap = 32768;
    struct rlimit rl;
    if (getrlimit(RLIMIT_NOFILE, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY &&
        (uint64_t)rl.rlim_cur < cap)
        cap = (uint64_t)rl.rlim_cur;
    return cap > 128 ? cap - 64 : cap / 2;
}

// Refuse before instantiate if the process would cross the estimate.  Graph mode
// instantiates ~3 driver buffers per kernel node (IB, always-nonempty OB, printf)
// plus a stack buffer for stack-using kernels -> 4/node + graph-level reserve.
// Subgraph mode allocates O(1) buffers per segment (IB/OB/stack), so 64 is ample.
static int reuse_handle_preflight(const GraphOpts &o, size_t seg_idx, size_t seg_len) {
    int cur = count_open_fds();
    if (cur < 0) {
        if (g_reuse_progress) {
            fprintf(stderr, "%s seg=%zu budget_check skipped (cannot read /proc/self/fd)\n",
                    reuse_progress_prefix(), seg_idx);
            fflush(stderr);
        }
        return 0;
    }
    uint64_t budget = reuse_fd_budget(o);
    uint64_t need = o.reuse_subgraph ? 64 : (uint64_t)seg_len * 4 + 16;
    if ((uint64_t)cur + need > budget) {
        fprintf(stderr,
                "error: reuse handle budget exceeded before segment %zu: open_fds=%d "
                "need<=%llu budget=%llu (use --reuse-subgraph for O(1) handles per segment, "
                "lower --split-nodes, or raise --reuse-fd-budget only if the device allows)\n",
                seg_idx, cur, (unsigned long long)need, (unsigned long long)budget);
        if (g_reuse_progress) {
            fprintf(stderr, "%s seg=%zu budget_refused open_fds=%d need=%llu budget=%llu\n",
                    reuse_progress_prefix(), seg_idx, cur, (unsigned long long)need,
                    (unsigned long long)budget);
            fflush(stderr);
        }
        return 12;
    }
    if (g_reuse_progress) {
        fprintf(stderr, "%s seg=%zu budget ok open_fds=%d need<=%llu budget=%llu\n",
                reuse_progress_prefix(), seg_idx, cur, (unsigned long long)need,
                (unsigned long long)budget);
        fflush(stderr);
    }
    return 0;
}

static int create_reuse_graphs(Rt &rt, std::vector<NodeDef> &nodes,
                               const std::vector<std::pair<std::string, std::string>> &edges,
                               const GraphOpts &o, std::vector<ReuseSeg> &segs) {
    std::map<std::string, size_t> id2idx;
    for (size_t i = 0; i < nodes.size(); i++) id2idx[nodes[i].id] = i;
    const size_t ntotal = nodes.size();
    const size_t split = o.split_nodes > 0 ? (size_t)o.split_nodes : ntotal;
    size_t seg_idx = 0;
    if (g_reuse_progress) {
        fprintf(stderr, "R1P create start nodes=%zu split=%zu\n", ntotal, split);
        fflush(stderr);
    }
    for (size_t seg_start = 0; seg_start < ntotal; seg_start += split) {
        size_t seg_end = std::min(ntotal, seg_start + split);
        size_t seg_len = seg_end - seg_start;
        double tseg = g_timing_on ? now_ms() : 0.0;
        if (g_timing_on) g_timing.segments++;
        void *graph = nullptr;
        int rc = A->g_create(&graph, rt.dev);
        if (!g_quiet || rc || !graph)
            printf("midaGraphCreate -> %d graph=%p (segment %zu..%zu)\n", rc, graph, seg_start,
                   seg_end - 1);
        if (rc || !graph) return 7;
        if (g_reuse_progress) {
            fprintf(stderr, "R1P seg=%zu start=%zu len=%zu graph_created\n", seg_idx, seg_start,
                    seg_len);
            fflush(stderr);
        }
        std::map<std::string, size_t> local_idx;
        for (size_t i = 0; i < seg_len; i++) local_idx[nodes[seg_start + i].id] = i;
        std::vector<void *> handles(seg_len, nullptr);
        for (size_t i = 0; i < seg_len; i++) {
            NodeDef &nd = nodes[seg_start + i];
            std::vector<void *> dh;
            for (auto &d : nd.deps) {
                auto it = local_idx.find(d);
                if (it == local_idx.end()) continue;
                if (it->second >= i || !handles[it->second])
                    die("dep must refer to an earlier node", nd.id + ":" + d);
                dh.push_back(handles[it->second]);
            }
            void *h = nullptr;
            rc = A->g_add(&h, graph, dh.empty() ? nullptr : dh.data(), (uint32_t)dh.size(),
                          &nd.xn);
            if (g_timing_on) g_timing.graph_nodes++;
            if (!g_quiet || rc || !h)
                printf("midaGraphAddKernelNode[%s] -> %d node=%p deps=%zu\n", nd.id.c_str(),
                       rc, h, dh.size());
            if (rc || !h) {
                if (A->g_destroy) A->g_destroy(graph);
                return 7;
            }
            handles[i] = h;
            nd.handle = h;
        }
        if (g_reuse_progress) {
            fprintf(stderr, "R1P seg=%zu nodes_added=%zu\n", seg_idx, seg_len);
            fflush(stderr);
        }
        for (auto &e : edges) {
            size_t fi = id2idx[e.first], ti = id2idx[e.second];
            if (fi < seg_start || fi >= seg_end || ti < seg_start || ti >= seg_end) continue;
            rc = A->g_add_deps(graph, &handles[fi - seg_start], &handles[ti - seg_start], 1);
            if (g_timing_on) g_timing.graph_deps++;
            if (!g_quiet || rc)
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
                if (g_timing_on) g_timing.graph_deps++;
                if (!g_quiet || rc)
                    printf("midaGraphAddDependencies(chain %s->%s) -> %d\n",
                           nodes[seg_start + i - 1].id.c_str(),
                           nodes[seg_start + i].id.c_str(), rc);
                if (rc) {
                    if (A->g_destroy) A->g_destroy(graph);
                    return 7;
                }
            }
        }
        double tins = g_timing_on ? now_ms() : 0.0;
        if (!o.no_inspect && !g_quiet) {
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
        } else if (o.no_inspect && !g_quiet) {
            printf("graph inspection skipped (--no-inspect)\n");
        }
        if (g_timing_on) add_phase(g_timing.inspect, tins);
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
            if (!g_quiet)
                printf("clobber-after-add: blobs->0xEE, xps.data=NULL, xn.params=NULL, "
                       "xn.func=NULL\n");
        }
        if (g_timing_on) add_phase(g_timing.build, tseg);
        rc = reuse_handle_preflight(o, seg_idx, seg_len);
        if (rc) {
            if (A->g_destroy) A->g_destroy(graph);
            return rc;
        }
        void *exec = nullptr;
        double t0 = now_ms();
        if (g_reuse_progress) {
            fprintf(stderr, "R1P seg=%zu instantiate start\n", seg_idx);
            fflush(stderr);
        }
        if (!g_quiet) {
            printf("instantiate: graph nodes=%zu (segment %zu..%zu)\n", seg_len, seg_start,
                   seg_end - 1);
            fflush(stdout);
        }
        rc = A->g_inst(&exec, graph);
        double tinst = now_ms() - t0;
        if (g_timing_on) {
            g_timing.instantiate.ms += tinst;
            g_timing.instantiate.calls++;
            g_timing.inst_calls++;
        }
        if (!g_quiet || rc || !exec)
            printf("midaGraphInstantiate -> %d exec=%p (%.3f ms)\n", rc, exec, tinst);
        if (rc || !exec) {
            if (A->g_destroy) A->g_destroy(graph);
            return 7;
        }
        if (g_reuse_progress) {
            fprintf(stderr, "R1P seg=%zu instantiated rc=%d exec=%p ms=%.1f\n", seg_idx, rc, exec,
                    tinst);
            fflush(stderr);
        }
        segs.push_back({graph, nullptr, exec});
        if (g_reuse_progress) {
            fprintf(stderr, "R1P seg=%zu kept segs=%zu\n", seg_idx, segs.size());
            fflush(stderr);
        }
        seg_idx++;
    }
    if (g_reuse_progress) {
        fprintf(stderr, "R1P create done segments=%zu\n", segs.size());
        fflush(stderr);
    }
    return 0;
}

// R1c: one midaSubgraph per plan segment.  Nodes execute in add order (which is
// plan order, topological: prepare_reuse_nodes rejects deps that point forward or
// outside the plan), and cross-segment edges are implied by the sequential
// launches.  A single subgraph exec allocates one IB/OB/stack set per segment
// instead of ~3 driver buffers per kernel node, keeping the 62-segment 1080p
// plan far below the ~32k handle limit that killed graph-based R1b.
static int create_reuse_subgraphs(Rt &rt, std::vector<NodeDef> &nodes, const GraphOpts &o,
                                  std::vector<ReuseSeg> &segs) {
    const size_t ntotal = nodes.size();
    const size_t split = o.split_nodes > 0 ? (size_t)o.split_nodes : ntotal;
    size_t seg_idx = 0;
    if (g_reuse_progress) {
        fprintf(stderr, "R1P create start nodes=%zu split=%zu subgraph=1\n", ntotal, split);
        fflush(stderr);
    }
    for (size_t seg_start = 0; seg_start < ntotal; seg_start += split) {
        size_t seg_end = std::min(ntotal, seg_start + split);
        size_t seg_len = seg_end - seg_start;
        double tseg = g_timing_on ? now_ms() : 0.0;
        if (g_timing_on) g_timing.segments++;
        void *sub = nullptr;
        int rc = A->sub_create(&sub, rt.dev, nullptr);
        if (!g_quiet || rc || !sub)
            printf("midaSubgraphCreate -> %d sub=%p (segment %zu..%zu)\n", rc, sub, seg_start,
                   seg_end - 1);
        if (rc || !sub) return 7;
        if (g_reuse_progress) {
            fprintf(stderr, "R1P seg=%zu start=%zu len=%zu subgraph_created\n", seg_idx,
                    seg_start, seg_len);
            fflush(stderr);
        }
        std::map<std::string, size_t> local_idx;
        for (size_t i = 0; i < seg_len; i++) local_idx[nodes[seg_start + i].id] = i;
        std::vector<void *> handles(seg_len, nullptr);
        size_t barriers_added = 0;
        size_t cache_flushes_added = 0;
        for (size_t i = 0; i < seg_len; i++) {
            NodeDef &nd = nodes[seg_start + i];
            for (auto &d : nd.deps) {
                auto it = local_idx.find(d);
                if (it == local_idx.end()) continue;
                if (it->second >= i || !handles[it->second])
                    die("dep must refer to an earlier node", nd.id + ":" + d);
            }
            void *h = nullptr;
            // The 3rd argument is the subgraph queue id (xnnl passes 0), not the
            // subGridId.  Existing FSR4 plans all use 0; keep passing the node
            // field so this path's behavior is unchanged.
            rc = A->sub_add(&h, sub, nd.xn.subGridId, &nd.xn);
            if (g_timing_on) g_timing.graph_nodes++;
            if (!g_quiet || rc || !h)
                printf("midaSubgraphAddKernelNode[%s] -> %d node=%p\n", nd.id.c_str(), rc, h);
            if (rc || !h) {
                if (A->sub_destroy) A->sub_destroy(sub);
                return 7;
            }
            handles[i] = h;
            nd.handle = h;
            // Subgraph kernel nodes need an explicit barrier between consecutive
            // nodes: the driver does not infer TMA store->load hazards here.  xnnl
            // appends midaSubgraphAddBarrierNode(mode=0) after every conv node.
            // Without it, a chain's next node reads its predecessor's stale buffer
            // (chain1500 split=256 produced 0x5556 = reset 0x5555 + c).
            if (!o.reuse_subgraph_no_barrier) {
                uint32_t barrier_mode = 0;
                void *bh = nullptr;
                int brc = A->sub_barrier(&bh, sub, nd.xn.subGridId, &barrier_mode);
                if (!g_quiet || brc || !bh)
                    printf("midaSubgraphAddBarrierNode[%s] -> %d node=%p\n", nd.id.c_str(), brc,
                           bh);
                if (brc || !bh) {
                    if (A->sub_destroy) A->sub_destroy(sub);
                    return 7;
                }
                barriers_added++;
                // Subgraph barrier ordering alone is not sufficient for TMA
                // stores into buffers that memplan reuses across tiles: the
                // following node's TMA load can observe a stale cache line.
                // xnnl's FlushCache template uses l1c=4/l2c=2/cache_type=20
                // with va=0,len=0 (global flush); insert it after the barrier.
                // Verified on the 1080p FSR4 R1c plan: without the flush the
                // p13 (CT2D) output was 1107/3240 bad tiles (stale tiles
                // repeated from earlier anchors); with it all 14 outputs match
                // byte-for-byte (2026-12-24).
                if (!o.reuse_subgraph_no_cache_flush) {
                    if (!A->sub_cache_flush) {
                        if (A->sub_destroy) A->sub_destroy(sub);
                        return 7;
                    }
                    midaCacheFlushParams cf{};
                    cf.l1c_mode = 4;
                    cf.l2c_mode = 2;
                    cf.cache_type = 20;
                    void *fh = nullptr;
                    int frc = A->sub_cache_flush(&fh, sub, nd.xn.subGridId, &cf);
                    if (!g_quiet || frc || !fh)
                        printf("midaSubgraphAddCacheFlushNode[%s] -> %d node=%p\n",
                               nd.id.c_str(), frc, fh);
                    if (frc || !fh) {
                        if (A->sub_destroy) A->sub_destroy(sub);
                        return 7;
                    }
                    cache_flushes_added++;
                }
            }
        }
        if (g_reuse_progress) {
            fprintf(stderr,
                    "R1P seg=%zu nodes_added=%zu barriers_added=%zu cache_flushes_added=%zu\n",
                    seg_idx, seg_len, barriers_added, cache_flushes_added);
            fflush(stderr);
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
            if (!g_quiet)
                printf("clobber-after-add: blobs->0xEE, xps.data=NULL, xn.params=NULL, "
                       "xn.func=NULL\n");
        }
        if (g_timing_on) add_phase(g_timing.build, tseg);
        rc = reuse_handle_preflight(o, seg_idx, seg_len);
        if (rc) {
            if (A->sub_destroy) A->sub_destroy(sub);
            return rc;
        }
        void *exec = nullptr;
        double t0 = now_ms();
        if (g_reuse_progress) {
            fprintf(stderr, "R1P seg=%zu instantiate start\n", seg_idx);
            fflush(stderr);
        }
        if (!g_quiet) {
            printf("instantiate: subgraph nodes=%zu (segment %zu..%zu)\n", seg_len, seg_start,
                   seg_end - 1);
            fflush(stdout);
        }
        // Zero params: libxnumd allocates its own single IB/OB/stack (flag 4,
        // "NPU_KernelStack") for the whole subgraph, like xnnl's zero params.
        midaSubgraphExecParams eparams;
        memset(&eparams, 0, sizeof eparams);
        rc = A->sub_inst(&exec, sub, &eparams);
        double tinst = now_ms() - t0;
        if (g_timing_on) {
            g_timing.instantiate.ms += tinst;
            g_timing.instantiate.calls++;
            g_timing.inst_calls++;
        }
        if (!g_quiet || rc || !exec)
            printf("midaSubgraphInstantiate -> %d exec=%p (%.3f ms)\n", rc, exec, tinst);
        if (rc || !exec) {
            if (A->sub_destroy) A->sub_destroy(sub);
            return 7;
        }
        if (g_reuse_progress) {
            fprintf(stderr, "R1P seg=%zu instantiated rc=%d exec=%p ms=%.1f\n", seg_idx, rc,
                    exec, tinst);
            fflush(stderr);
        }
        segs.push_back({nullptr, sub, exec});
        if (g_reuse_progress) {
            fprintf(stderr, "R1P seg=%zu kept segs=%zu\n", seg_idx, segs.size());
            fflush(stderr);
        }
        seg_idx++;
    }
    if (g_reuse_progress) {
        fprintf(stderr, "R1P create done segments=%zu\n", segs.size());
        fflush(stderr);
    }
    return 0;
}

// R2 stream mode: rebuild one graph per plan segment inside every frame and run the
// R0-faithful instantiate -> launch -> stream_sync -> device_sync -> destroy sequence.
// Only parsed plan / buffers / modules / side tables stay resident across frames; per-node
// exec buffers live for one segment only, so the ~32k driver handle limit is never reached.
struct StreamTotals {
    uint64_t inst = 0;
    uint64_t nodes = 0;
    uint64_t deps = 0;
};

static int stream_reuse_frame(Rt &rt, std::vector<NodeDef> &nodes,
                              const std::vector<std::pair<std::string, std::string>> &edges,
                              const GraphOpts &o, const std::vector<ReuseSeg> &segs, int frame,
                              uint64_t &launch_total, StreamTotals &tot) {
    std::map<std::string, size_t> id2idx;
    for (size_t i = 0; i < nodes.size(); i++) id2idx[nodes[i].id] = i;
    for (size_t si = 0; si < segs.size(); si++) {
        const size_t seg_start = segs[si].start;
        const size_t seg_len = segs[si].len;
        const size_t seg_end = seg_start + seg_len;
        double tseg = g_timing_on ? now_ms() : 0.0;
        if (g_reuse_progress) {
            fprintf(stderr, "R2P frame=%d seg=%zu start=%zu len=%zu build start\n", frame, si,
                    seg_start, seg_len);
            fflush(stderr);
        }
        void *graph = nullptr;
        int rc = A->g_create(&graph, rt.dev);
        if (!g_quiet || rc || !graph)
            printf("midaGraphCreate -> %d graph=%p (frame %d segment %zu..%zu)\n", rc, graph,
                   frame, seg_start, seg_end - 1);
        if (rc || !graph) return 7;
        if (g_reuse_progress) {
            fprintf(stderr, "R2P frame=%d seg=%zu graph_created\n", frame, si);
            fflush(stderr);
        }
        std::map<std::string, size_t> local_idx;
        for (size_t i = 0; i < seg_len; i++) local_idx[nodes[seg_start + i].id] = i;
        std::vector<void *> handles(seg_len, nullptr);
        for (size_t i = 0; i < seg_len; i++) {
            NodeDef &nd = nodes[seg_start + i];
            std::vector<void *> dh;
            for (auto &d : nd.deps) {
                auto it = local_idx.find(d);
                if (it == local_idx.end()) continue;
                if (it->second >= i || !handles[it->second])
                    die("dep must refer to an earlier node", nd.id + ":" + d);
                dh.push_back(handles[it->second]);
            }
            void *h = nullptr;
            rc = A->g_add(&h, graph, dh.empty() ? nullptr : dh.data(), (uint32_t)dh.size(),
                          &nd.xn);
            if (g_timing_on) {
                g_timing.graph_nodes++;
                tot.nodes++;
            }
            if (!g_quiet || rc || !h)
                printf("midaGraphAddKernelNode[%s] -> %d node=%p deps=%zu (frame %d segment "
                       "%zu)\n",
                       nd.id.c_str(), rc, h, dh.size(), frame, si);
            if (rc || !h) {
                if (A->g_destroy) A->g_destroy(graph);
                return 7;
            }
            handles[i] = h;
            nd.handle = h;
        }
        if (g_reuse_progress) {
            fprintf(stderr, "R2P frame=%d seg=%zu nodes_added=%zu\n", frame, si, seg_len);
            fflush(stderr);
        }
        for (auto &e : edges) {
            size_t fi = id2idx[e.first], ti = id2idx[e.second];
            if (fi < seg_start || fi >= seg_end || ti < seg_start || ti >= seg_end) continue;
            rc = A->g_add_deps(graph, &handles[fi - seg_start], &handles[ti - seg_start], 1);
            if (g_timing_on) {
                g_timing.graph_deps++;
                tot.deps++;
            }
            if (!g_quiet || rc)
                printf("midaGraphAddDependencies(%s->%s) -> %d (frame %d segment %zu)\n",
                       e.first.c_str(), e.second.c_str(), rc, frame, si);
            if (rc) {
                if (A->g_destroy) A->g_destroy(graph);
                return 7;
            }
        }
        if (o.chain) {
            for (size_t i = 1; i < seg_len; i++) {
                rc = A->g_add_deps(graph, &handles[i - 1], &handles[i], 1);
                if (g_timing_on) {
                    g_timing.graph_deps++;
                    tot.deps++;
                }
                if (!g_quiet || rc)
                    printf("midaGraphAddDependencies(chain %s->%s) -> %d (frame %d segment "
                           "%zu)\n",
                           nodes[seg_start + i - 1].id.c_str(),
                           nodes[seg_start + i].id.c_str(), rc, frame, si);
                if (rc) {
                    if (A->g_destroy) A->g_destroy(graph);
                    return 7;
                }
            }
        }
        if (!g_quiet && !o.no_inspect)
            printf("graph inspection skipped (R2 stream; --no-inspect path)\n");
        if (g_timing_on) add_phase(g_timing.build, tseg);
        rc = reuse_handle_preflight(o, si, seg_len);
        if (rc) {
            if (A->g_destroy) A->g_destroy(graph);
            return rc;
        }
        void *exec = nullptr;
        double t0 = now_ms();
        if (g_reuse_progress) {
            fprintf(stderr, "R2P frame=%d seg=%zu instantiate start\n", frame, si);
            fflush(stderr);
        }
        if (!g_quiet) {
            printf("instantiate: graph nodes=%zu (frame %d segment %zu..%zu)\n", seg_len, frame,
                   seg_start, seg_end - 1);
            fflush(stdout);
        }
        rc = A->g_inst(&exec, graph);
        double tinst = now_ms() - t0;
        if (g_timing_on) {
            g_timing.instantiate.ms += tinst;
            g_timing.instantiate.calls++;
            g_timing.inst_calls++;
        }
        if (!g_quiet || rc || !exec)
            printf("midaGraphInstantiate -> %d exec=%p (%.3f ms)\n", rc, exec, tinst);
        if (rc || !exec) {
            if (A->g_exec_destroy && exec) A->g_exec_destroy(exec);
            if (A->g_destroy) A->g_destroy(graph);
            return 7;
        }
        tot.inst++;
        if (g_reuse_progress) {
            fprintf(stderr, "R2P frame=%d seg=%zu instantiated rc=%d exec=%p ms=%.1f\n", frame,
                    si, rc, exec, tinst);
            fflush(stderr);
        }
        if (g_reuse_progress) {
            fprintf(stderr, "R2P frame=%d seg=%zu launch start\n", frame, si);
            fflush(stderr);
        }
        double l0 = now_ms();
        double tl0 = l0;
        int lrc = A->g_launch(exec, nullptr, rt.stream);
        double tlaunch = g_timing_on ? now_ms() : 0.0;
        int src = lrc == 0 ? A->stream_sync(rt.stream) : lrc;
        double tstream = g_timing_on ? now_ms() : 0.0;
        int drc = (lrc == 0 && src == 0) ? A->dev_sync(rt.dev) : (src ? src : lrc);
        double dt = now_ms() - l0;
        if (g_timing_on) {
            double lend = l0 + dt;
            g_timing.launch.ms += tlaunch - tl0;
            g_timing.launch.calls++;
            if (lrc == 0) {
                g_timing.stream_sync.ms += tstream - tlaunch;
                g_timing.stream_sync.calls++;
            }
            if (lrc == 0 && src == 0) {
                g_timing.device_sync.ms += lend - tstream;
                g_timing.device_sync.calls++;
            }
            g_timing.launch_calls++;
        }
        launch_total++;
        if (!g_quiet || lrc || src || drc)
            printf("LaunchGraphAsync=%d StreamSync=%d DeviceSync=%d (%.3f ms) (frame %d "
                   "segment %zu)\n",
                   lrc, src, drc, dt, frame, si);
        double td = g_timing_on ? now_ms() : 0.0;
        if (A->g_exec_destroy) A->g_exec_destroy(exec);
        if (A->g_destroy) A->g_destroy(graph);
        if (g_timing_on) add_phase(g_timing.graph_destroy, td);
        if (g_reuse_progress) {
            fprintf(stderr, "R2P frame=%d seg=%zu done launch_rc=%d sync_rc=%d dev_rc=%d\n",
                    frame, si, lrc, src, drc);
            fflush(stderr);
        }
        if (lrc || src || drc) return 8;
    }
    return 0;
}

static void destroy_reuse_segs(std::vector<ReuseSeg> &segs) {
    for (auto &s : segs) {
        if (!s.graph && !s.sub && !s.exec) continue;  // R2 stream range placeholder
        double td = g_timing_on ? now_ms() : 0.0;
        if (s.sub) {
            if (s.exec && A->sub_exec_destroy) A->sub_exec_destroy(s.exec);
            if (A->sub_destroy) A->sub_destroy(s.sub);
        } else {
            if (s.exec && A->g_exec_destroy) A->g_exec_destroy(s.exec);
            if (s.graph && A->g_destroy) A->g_destroy(s.graph);
        }
        if (g_timing_on) add_phase(g_timing.graph_destroy, td);
        s.exec = s.graph = s.sub = nullptr;
    }
    segs.clear();
}

static void cleanup_reuse_all(std::vector<ReuseSeg> &segs) {
    destroy_reuse_segs(segs);
    double tf = g_timing_on ? now_ms() : 0.0;
    free_all_bufs();
    if (g_timing_on) add_phase(g_timing.buffer_free, tf);
    double tu = g_timing_on ? now_ms() : 0.0;
    unload_all_mods();
    if (g_timing_on) add_phase(g_timing.mod_unload, tu);
}

static std::string frame_out_path(const std::string &path, int frame) {
    const std::string tok = "{frame}";
    std::string out = path;
    size_t pos = 0;
    bool replaced = false;
    while ((pos = out.find(tok, pos)) != std::string::npos) {
        out.replace(pos, tok.size(), std::to_string(frame));
        pos += std::to_string(frame).size();
        replaced = true;
    }
    if (!replaced && frame > 0) out += ".frame" + std::to_string(frame);
    return out;
}

static void reset_all_bufs_for_reuse() {
    for (auto &b : g_bufs) {
        if (b.alias) continue;
        reset_buf(b.name, b.init);
    }
}

static uint64_t splitmix64_next(uint64_t &state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Deterministic replacement for in-file contents: same length, bytes derived from
// (base_seed + frame, file path).  Shared files therefore give identical content to
// every buffer that maps them, matching file-mode load semantics.
static void load_in_files_frame_seeded(uint64_t seed) {
    double ti = g_timing_on ? now_ms() : 0.0;
    std::map<std::string, uint64_t> sizes;
    for (auto &inf : g_in_files) {
        auto it = sizes.find(inf.second);
        if (it == sizes.end()) {
            std::ifstream fi(inf.second, std::ios::binary | std::ios::ate);
            if (!fi) die("cannot open in-file", inf.second);
            std::streamoff end = fi.tellg();
            if (end < 0) die("cannot size in-file", inf.second);
            it = sizes.emplace(inf.second, (uint64_t)end).first;
            if (g_timing_on) {
                g_timing.input_unique_files++;
                g_timing.input_read_bytes += it->second;
            }
        }
        Buffer *b = find_buf(inf.first);
        if (!b) die("write_buf: no buffer", inf.first);
        uint64_t n = std::min<uint64_t>(b->size, it->second);
        uint64_t state = seed * 0x9E3779B97F4A7C15ULL ^
                         fnv64((const uint8_t *)inf.second.data(), inf.second.size()) ^
                         0xD1B54A32D192ED03ULL;
        A->mem_cache_start(b->mem);
        uint8_t *dst = (uint8_t *)b->cpu;
        uint64_t pos = 0;
        while (pos < n) {
            uint64_t v = splitmix64_next(state);
            for (int j = 0; j < 8 && pos < n; j++) dst[pos++] = (uint8_t)(v >> (8 * j));
        }
        A->mem_cache_end(b->mem);
        if (g_timing_on) {
            g_timing.input_files++;
            g_timing.input_write_bytes += n;
        }
    }
    if (g_timing_on) add_phase(g_timing.input_load, ti);
}

static void load_in_files_frame() {
    double ti = g_timing_on ? now_ms() : 0.0;
    std::map<std::string, std::vector<uint8_t>> cache;
    for (auto &inf : g_in_files) {
        auto it = cache.find(inf.second);
        if (it == cache.end()) {
            std::ifstream fi(inf.second, std::ios::binary);
            if (!fi) die("cannot open in-file", inf.second);
            std::vector<uint8_t> data((std::istreambuf_iterator<char>(fi)),
                                      std::istreambuf_iterator<char>());
            it = cache.emplace(inf.second, std::move(data)).first;
            if (g_timing_on) {
                g_timing.input_unique_files++;
                g_timing.input_read_bytes += it->second.size();
            }
        }
        if (g_timing_on) {
            g_timing.input_files++;
            g_timing.input_write_bytes += it->second.size();
        }
        write_buf(inf.first, 0, it->second);
    }
    if (g_timing_on) add_phase(g_timing.input_load, ti);
}

static bool ensure_parent_dirs(const std::string &path) {
    for (size_t pos = 1; pos < path.size(); pos++) {
        if (path[pos] != '/') continue;
        std::string dir = path.substr(0, pos);
        if (dir.empty()) continue;
        if (mkdir(dir.c_str(), 0777) != 0 && errno != EEXIST) return false;
    }
    return true;
}

static int launch_reuse_frame(Rt &rt, const std::vector<ReuseSeg> &segs,
                              uint64_t &launch_total) {
    for (auto &s : segs) {
        double l0 = now_ms();
        double tl0 = l0;
        int lrc = 0;
        const char *kind = "LaunchGraphAsync";
        if (s.sub) {
            // Fixed xnnl/runner launch config (notes: cu_num=1, performance_level=0,
            // ddr_ratio=1.0, fw_timeout=10000 ms) on the async stream.
            midaLaunchConfig lc;
            memset(&lc, 0, sizeof lc);
            lc.cu_num = 1;
            lc.performance_level = 0;
            lc.ddr_ratio = 1.0f;
            lc.fw_timeout = 10000;
            lc.name = "xmnpu_kgraph_run";
            lrc = A->sub_launch(s.exec, &lc, rt.stream);
            kind = "LaunchSubgraphAsync";
        } else {
            lrc = A->g_launch(s.exec, nullptr, rt.stream);
        }
        double tlaunch = g_timing_on ? now_ms() : 0.0;
        int src = lrc == 0 ? A->stream_sync(rt.stream) : lrc;
        double tstream = g_timing_on ? now_ms() : 0.0;
        int drc = (lrc == 0 && src == 0) ? A->dev_sync(rt.dev) : (src ? src : lrc);
        double dt = now_ms() - l0;
        if (g_timing_on) {
            double lend = l0 + dt;
            g_timing.launch.ms += tlaunch - tl0;
            g_timing.launch.calls++;
            if (lrc == 0) {
                g_timing.stream_sync.ms += tstream - tlaunch;
                g_timing.stream_sync.calls++;
            }
            if (lrc == 0 && src == 0) {
                g_timing.device_sync.ms += lend - tstream;
                g_timing.device_sync.calls++;
            }
            g_timing.launch_calls++;
        }
        launch_total++;
        if (!g_quiet || lrc || src || drc)
            printf("%s=%d StreamSync=%d DeviceSync=%d (%.3f ms)\n", kind, lrc, src, drc,
                   dt);
        if (lrc || src || drc) return 8;
    }
    return 0;
}

static void post_frame_summaries() {
    if (g_quiet) {
        if (g_timing_on) g_timing.fnv_skipped = 1;
        size_t nb = 0;
        for (auto &b : g_bufs)
            if (!b.alias) nb++;
        printf("buf-summary skipped (--quiet): %zu non-alias buffers; fnv64/changed_vs_0x55 "
               "not computed\n",
               nb);
        return;
    }
    double tf = g_timing_on ? now_ms() : 0.0;
    for (auto &b : g_bufs) {
        if (b.alias) continue;
        auto v = read_buf(b.name, 0, b.size);
        uint64_t diff = 0;
        for (uint8_t x : v)
            if (x != 0x55) diff++;
        printf("buf %-10s va=0x%llx size=%llu fnv64=%016llx changed_vs_0x55=%llu\n",
               b.name.c_str(), (unsigned long long)b.va, (unsigned long long)b.size,
               (unsigned long long)fnv64(v.data(), v.size()), (unsigned long long)diff);
        if (g_timing_on) {
            g_timing.post_fnv.calls++;
            g_timing.post_fnv.bytes += b.size;
            g_timing.fnv_buffers++;
            g_timing.fnv_bytes += b.size;
        }
    }
    if (g_timing_on) g_timing.post_fnv.ms += now_ms() - tf;
}

static void run_dumps_frame(const std::vector<DumpReq> &dumps, int frame) {
    double tdump = g_timing_on ? now_ms() : 0.0;
    for (auto &d : dumps) {
        Buffer *b = find_buf(d.name);
        if (!b) {
            fprintf(stderr, "dump: no buffer %s\n", d.name.c_str());
            continue;
        }
        uint64_t n = d.n < b->size ? d.n : b->size;
        auto v = read_buf(d.name, 0, n);
        if (g_timing_on) {
            g_timing.dump.calls++;
            g_timing.dump.bytes += n;
            g_timing.dump_calls++;
            g_timing.dump_bytes += n;
        }
        printf("dump frame=%d %s (%llu bytes):\n", frame, d.name.c_str(),
               (unsigned long long)n);
        for (uint64_t i = 0; i < n; i += 16) {
            printf("  %04llx:", (unsigned long long)i);
            for (uint64_t j = i; j < n && j < i + 16; j++) printf(" %02x", v[j]);
            printf("\n");
        }
    }
    if (g_timing_on) g_timing.dump.ms += now_ms() - tdump;
}

static void write_frame_outputs(const std::vector<OutFileReq> &out_files, int frame) {
    double twrite = g_timing_on ? now_ms() : 0.0;
    for (auto &o : out_files) {
        Buffer *b = find_buf(o.name);
        if (!b) {
            fprintf(stderr, "out-file: no buffer %s\n", o.name.c_str());
            continue;
        }
        auto v = read_buf(o.name, 0, b->size);
        std::string path = frame_out_path(o.path, frame);
        if (!ensure_parent_dirs(path)) {
            fprintf(stderr, "cannot create parent dir for %s: %s\n", path.c_str(),
                    strerror(errno));
            continue;
        }
        FILE *of = fopen(path.c_str(), "wb");
        if (!of) {
            fprintf(stderr, "cannot write %s\n", path.c_str());
            continue;
        }
        fwrite(v.data(), 1, v.size(), of);
        fclose(of);
        if (g_timing_on) {
            g_timing.write.calls++;
            g_timing.write.bytes += v.size();
            g_timing.out_files++;
            g_timing.out_bytes += v.size();
        }
        printf("wrote %s <- buf %s (%zu bytes)\n", path.c_str(), o.name.c_str(), v.size());
    }
    if (g_timing_on) g_timing.write.ms += now_ms() - twrite;
}

static void emit_frame_timing(int frame, int rc) {
    if (!g_timing_on) return;
    double total = now_ms() - g_timing.start_ms;
    double sync_ms = g_timing.stream_sync.ms + g_timing.device_sync.ms;
    printf("FRAME_TIMING {\"schema\":\"xmnpu.runner.frame_timing.v1\",\"label\":\"%s\","
           "\"frame\":%d,\"rc\":%d,\"quiet\":%s,\"fnv_skipped\":%s,\"total_ms\":%.3f,"
           "\"launch_sync_ms\":%.3f,\"sync_ms\":%.3f,\"phases\":{",
           json_escape(g_timing.label).c_str(), frame, rc, g_quiet ? "true" : "false",
           g_quiet ? "true" : "false", total, g_timing.launch.ms + sync_ms, sync_ms);
    bool first = true;
    auto ph = [&](const char *name, const PhaseStat &p) {
        printf("%s\"%s\":{\"ms\":%.3f,\"calls\":%llu,\"bytes\":%llu}", first ? "" : ",",
               name, p.ms, (unsigned long long)p.calls, (unsigned long long)p.bytes);
        first = false;
    };
    ph("plan_parse", g_timing.plan_parse);
    ph("reset", g_timing.reset);
    ph("alloc", g_timing.alloc);
    ph("alloc_init", g_timing.alloc_init);
    ph("input_load", g_timing.input_load);
    ph("module_load", g_timing.module_load);
    ph("build", g_timing.build);
    ph("inspect", g_timing.inspect);
    ph("instantiate", g_timing.instantiate);
    ph("launch", g_timing.launch);
    ph("stream_sync", g_timing.stream_sync);
    ph("device_sync", g_timing.device_sync);
    ph("graph_destroy", g_timing.graph_destroy);
    ph("post_fnv", g_timing.post_fnv);
    ph("dump", g_timing.dump);
    ph("write", g_timing.write);
    printf("},\"counters\":{\"plan_lines\":%llu,\"plan_bytes\":%llu,\"nodes\":%llu,"
           "\"edges\":%llu,\"bufs\":%llu,\"segments\":%llu,\"inst_calls\":%llu,"
           "\"launch_calls\":%llu,\"graph_nodes\":%llu,\"graph_deps\":%llu,"
           "\"mod_loads\":%llu,\"elf_bytes\":%llu,\"alloc_calls\":%llu,"
           "\"alloc_req_bytes\":%llu,\"alloc_bytes\":%llu,\"input_files\":%llu,"
           "\"input_unique_files\":%llu,\"input_read_bytes\":%llu,"
           "\"input_write_bytes\":%llu,\"fnv_buffers\":%llu,\"fnv_bytes\":%llu,"
           "\"fnv_skipped\":%llu,\"out_files\":%llu,\"out_bytes\":%llu,"
           "\"dump_calls\":%llu,\"dump_bytes\":%llu}}\n",
           (unsigned long long)g_timing.plan_lines, (unsigned long long)g_timing.plan_bytes,
           (unsigned long long)g_timing.nodes, (unsigned long long)g_timing.edges,
           (unsigned long long)g_timing.bufs, (unsigned long long)g_timing.segments,
           (unsigned long long)g_timing.inst_calls, (unsigned long long)g_timing.launch_calls,
           (unsigned long long)g_timing.graph_nodes, (unsigned long long)g_timing.graph_deps,
           (unsigned long long)g_timing.mod_loads, (unsigned long long)g_timing.elf_bytes,
           (unsigned long long)g_timing.alloc_calls, (unsigned long long)g_timing.alloc_req_bytes,
           (unsigned long long)g_timing.alloc_bytes, (unsigned long long)g_timing.input_files,
           (unsigned long long)g_timing.input_unique_files,
           (unsigned long long)g_timing.input_read_bytes,
           (unsigned long long)g_timing.input_write_bytes,
           (unsigned long long)g_timing.fnv_buffers, (unsigned long long)g_timing.fnv_bytes,
           (unsigned long long)g_timing.fnv_skipped, (unsigned long long)g_timing.out_files,
           (unsigned long long)g_timing.out_bytes, (unsigned long long)g_timing.dump_calls,
           (unsigned long long)g_timing.dump_bytes);
    fflush(stdout);
}

static void emit_reuse_timing(const std::string &label, int frames, size_t segments,
                              uint64_t inst_total, int rc, double total_ms,
                              double setup_ms, double teardown_ms,
                              const std::vector<double> &frame_totals, uint64_t launch_total,
                              uint64_t mod_loads, uint64_t alloc_calls, uint64_t graph_nodes,
                              uint64_t graph_deps) {
    if (!g_timing_on) return;
    printf("REUSE_TIMING {\"schema\":\"xmnpu.runner.reuse_timing.v1\",\"label\":\"%s\","
           "\"frames\":%d,\"segments\":%zu,\"rc\":%d,\"quiet\":%s,\"total_ms\":%.3f,"
           "\"setup_ms\":%.3f,\"teardown_ms\":%.3f,\"frame_total_ms\":[",
           json_escape(label).c_str(), frames, segments, rc,
           g_quiet ? "true" : "false", total_ms, setup_ms, teardown_ms);
    for (size_t i = 0; i < frame_totals.size(); i++)
        printf("%s%.3f", i ? "," : "", frame_totals[i]);
    printf("],\"phases\":{\"graph_destroy\":{\"ms\":%.3f,\"calls\":%llu},"
           "\"buffer_free\":{\"ms\":%.3f,\"calls\":%llu},"
           "\"mod_unload\":{\"ms\":%.3f,\"calls\":%llu}},"
           "\"counters\":{\"inst_calls\":%llu,\"launch_calls\":%llu,\"mod_loads\":%llu,"
           "\"alloc_calls\":%llu,\"graph_nodes\":%llu,\"graph_deps\":%llu}}\n",
           g_timing.graph_destroy.ms, (unsigned long long)g_timing.graph_destroy.calls,
           g_timing.buffer_free.ms, (unsigned long long)g_timing.buffer_free.calls,
           g_timing.mod_unload.ms, (unsigned long long)g_timing.mod_unload.calls,
           (unsigned long long)inst_total,
           (unsigned long long)launch_total, (unsigned long long)mod_loads,
           (unsigned long long)alloc_calls, (unsigned long long)graph_nodes,
           (unsigned long long)graph_deps);
    fflush(stdout);
}

static int run_reuse(const std::string &plan_path, const GraphOpts &gopts,
                     const std::vector<OutFileReq> &out_files,
                     const std::vector<DumpReq> &dumps, int frames) {
    Rt rt;
    if (rt_init(rt)) return 3;
    double run_start = g_timing_on ? now_ms() : 0.0;
    g_reuse_progress = gopts.reuse_progress;
    g_reuse_subgraph = gopts.reuse_subgraph;
    g_reuse_stream = gopts.reuse_stream;
    timing_begin(plan_path);
    if (g_quiet)
        printf("QUIET mode: per-node/alloc/elf/deps/graph logs suppressed; post-run "
               "fnv64/changed buffer scan skipped (explicit --quiet; outputs unchanged)\n");
    double tp = g_timing_on ? now_ms() : 0.0;
    std::vector<NodeDef> nodes;
    std::vector<std::pair<std::string, std::string>> edges;
    uint64_t plan_lines = 0, plan_bytes = 0;
    int rc = parse_plan_reuse(rt, plan_path, nodes, edges, plan_lines, plan_bytes);
    if (rc) {
        std::vector<ReuseSeg> empty;
        cleanup_reuse_all(empty);
        return rc;
    }
    if (g_timing_on) {
        g_timing.plan_lines = plan_lines;
        g_timing.plan_bytes = plan_bytes;
        add_phase(g_timing.plan_parse, tp);
    }
    printf("plan: %s nodes=%zu edges=%zu bufs=%zu\n", plan_path.c_str(), nodes.size(),
           edges.size(), g_bufs.size());
    bool preloaded = false;
    if (gopts.reuse_preload) {
        if (g_reuse_progress) {
            fprintf(stderr, "%s preload in-files start\n", reuse_progress_prefix());
            fflush(stderr);
        }
        if (gopts.frame_seed_given)
            load_in_files_frame_seeded(gopts.frame_seed);
        else
            load_in_files_frame();
        preloaded = true;
        if (g_reuse_progress) {
            fprintf(stderr, "%s preload in-files done\n", reuse_progress_prefix());
            fflush(stderr);
        }
    }
    if (g_reuse_progress) {
        fprintf(stderr, "%s prepare call\n", reuse_progress_prefix());
        fflush(stderr);
    }
    rc = prepare_reuse_nodes(rt, nodes, edges);
    std::vector<ReuseSeg> segs;
    if (rc) {
        cleanup_reuse_all(segs);
        return rc;
    }
    if (g_reuse_progress) {
        fprintf(stderr, "%s create call\n", reuse_progress_prefix());
        fflush(stderr);
    }
    StreamTotals stream_tot;
    if (gopts.reuse_stream) {
        const size_t split = gopts.split_nodes > 0 ? (size_t)gopts.split_nodes : nodes.size();
        if (g_reuse_progress) {
            fprintf(stderr, "R2P stream setup start nodes=%zu split=%zu\n", nodes.size(), split);
            fflush(stderr);
        }
        for (size_t seg_start = 0; seg_start < nodes.size(); seg_start += split) {
            size_t seg_end = std::min(nodes.size(), seg_start + split);
            segs.push_back({nullptr, nullptr, nullptr, seg_start, seg_end - seg_start});
        }
        if (g_reuse_progress) {
            fprintf(stderr, "R2P stream setup done segments=%zu\n", segs.size());
            fflush(stderr);
        }
    } else {
        rc = g_reuse_subgraph ? create_reuse_subgraphs(rt, nodes, gopts, segs)
                              : create_reuse_graphs(rt, nodes, edges, gopts, segs);
        if (rc) {
            cleanup_reuse_all(segs);
            return rc;
        }
    }
    size_t nsegments = segs.size();
    double setup_ms = g_timing_on ? now_ms() - run_start : 0.0;
    uint64_t mod_loads = g_timing_on ? g_timing.mod_loads : 0;
    uint64_t alloc_calls = g_timing_on ? g_timing.alloc_calls : 0;
    uint64_t graph_nodes = g_timing_on ? g_timing.graph_nodes : 0;
    uint64_t graph_deps = g_timing_on ? g_timing.graph_deps : 0;
    if (g_reuse_progress) {
        fprintf(stderr, "%s setup done segments=%zu ms=%.1f\n", reuse_progress_prefix(),
                segs.size(), setup_ms);
        fflush(stderr);
    }
    printf("REUSE mode: frames=%d segments=%zu (%s; buffers reset + in-files reloaded each "
           "frame)\n",
           frames, segs.size(),
           gopts.reuse_stream
               ? "R2 stream: buffers/modules/parsed plan kept, segment graphs+execs rebuilt "
                 "per frame"
               : (gopts.reuse_subgraph ? "subgraphs/execs/buffers/modules reused"
                                       : "graphs/execs/buffers/modules reused"));
    std::vector<double> frame_totals;
    uint64_t launch_total = 0;
    int frames_ok = 0;
    for (int k = 0; k < frames; k++) {
        if (k > 0) {
            timing_begin(plan_path + "#frame" + std::to_string(k));
            if (g_timing_on) {
                g_timing.nodes = nodes.size();
                g_timing.edges = edges.size();
                g_timing.bufs = g_bufs.size();
                g_timing.segments = segs.size();
            }
        } else if (g_timing_on) {
            g_timing.label = plan_path + "#frame0";
        }
        if (g_timing_on) g_timing.segments = segs.size();
        double tf0 = g_timing_on ? now_ms() : 0.0;
        printf("REUSE_FRAME %d\n", k);
        bool skip_load = (k == 0 && preloaded);
        if (g_reuse_progress) {
            fprintf(stderr, "%s frame=%d start preloaded=%d\n", reuse_progress_prefix(), k,
                    skip_load ? 1 : 0);
            fflush(stderr);
        }
        double tr = g_timing_on ? now_ms() : 0.0;
        if (!skip_load) {
            reset_all_bufs_for_reuse();
            if (g_timing_on) add_phase(g_timing.reset, tr);
            if (gopts.frame_seed_given)
                load_in_files_frame_seeded(gopts.frame_seed + (uint64_t)k);
            else
                load_in_files_frame();
        }
        if (gopts.frames_explicit && g_reuse_progress) {
            if (gopts.frame_seed_given)
                fprintf(stderr, "%s frame=%d input seed=%llu mode=seeded preloaded=%d\n",
                        reuse_progress_prefix(), k,
                        (unsigned long long)(gopts.frame_seed + (uint64_t)k),
                        skip_load ? 1 : 0);
            else
                fprintf(stderr, "%s frame=%d input files=%zu mode=files preloaded=%d\n",
                        reuse_progress_prefix(), k, g_in_files.size(), skip_load ? 1 : 0);
            fflush(stderr);
        }
        if (g_reuse_progress) {
            fprintf(stderr, "%s frame=%d launch start\n", reuse_progress_prefix(), k);
            fflush(stderr);
        }
        if (gopts.reuse_stream)
            rc = stream_reuse_frame(rt, nodes, edges, gopts, segs, k, launch_total, stream_tot);
        else
            rc = launch_reuse_frame(rt, segs, launch_total);
        if (g_reuse_progress) {
            fprintf(stderr, "%s frame=%d launch done rc=%d\n", reuse_progress_prefix(), k, rc);
            fflush(stderr);
        }
        if (rc == 0) {
            post_frame_summaries();
            run_dumps_frame(dumps, k);
            write_frame_outputs(out_files, k);
        }
        if (g_timing_on) {
            double ft = now_ms() - tf0;
            frame_totals.push_back(ft);
            emit_frame_timing(k, rc);
        }
        if (gopts.frames_explicit && g_reuse_progress) {
            fprintf(stderr, "%s frame=%d done rc=%d\n", reuse_progress_prefix(), k, rc);
            fflush(stderr);
        }
        if (rc == 0) frames_ok++;
        if (rc) break;
    }
    if (gopts.frames_explicit && g_reuse_progress) {
        fprintf(stderr, "%s frames done ok=%d requested=%d rc=%d\n", reuse_progress_prefix(),
                frames_ok, frames, rc);
        fflush(stderr);
    }
    uint64_t inst_total = gopts.reuse_stream ? stream_tot.inst : (uint64_t)nsegments;
    if (gopts.reuse_stream && g_timing_on) {
        graph_nodes += stream_tot.nodes;
        graph_deps += stream_tot.deps;
    }
    double td0 = g_timing_on ? now_ms() : 0.0;
    timing_begin(plan_path + "#teardown");
    cleanup_reuse_all(segs);
    double teardown_ms = g_timing_on ? now_ms() - td0 : 0.0;
    double total_ms = g_timing_on ? now_ms() - run_start : 0.0;
    if (g_timing_on)
        emit_reuse_timing(plan_path, frames, nsegments, inst_total, rc, total_ms, setup_ms,
                          teardown_ms, frame_totals, launch_total, mod_loads, alloc_calls,
                          graph_nodes, graph_deps);
    if (gopts.frames_explicit && g_reuse_progress) {
        fprintf(stderr, "%s end frames_ok=%d requested=%d rc=%d\n", reuse_progress_prefix(),
                frames_ok, frames, rc);
        fflush(stderr);
    }
    return rc;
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
        g_timing_job = job;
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
    double tu = g_timing_on ? now_ms() : 0.0;
    unload_all_mods();
    if (g_timing_on) {
        printf("BATCH_TIMING {\"schema\":\"xmnpu.runner.batch_timing.v1\",\"jobs\":%d,"
               "\"mod_unload_ms\":%.3f}\n",
               job, now_ms() - tu);
        fflush(stdout);
    }
    printf("BATCH_DONE jobs=%d\n", job);
    return 0;
}

static void usage() {
    printf("usage: xmnpu_kgraph_run --plan FILE [options] | --batch FILE | --selftest [--elf-dir DIR]\n"
           "  --iters N --split-nodes N --mem-flag N --chain --clobber-after-add --lib PATH\n"
           "  --out-file NAME:PATH --dump NAME[:N] --elf-dir DIR --verbose --no-inspect\n"
           "  --timing  (emit TIMING JSON line; opt-in, default output unchanged)\n"
           "  --quiet   (suppress per-node/alloc/elf/deps/graph logs + post-run fnv; explicit opt-in)\n"
           "  --reuse N | --serve N  (R1: N frames in one process; reuse modules/buffers/aliases/\n"
           "                 segment graphs+execs; reset buffers + reload in-files per frame;\n"
           "                 out paths with {frame} expand, else frame>=1 gets .frame<k>)\n"
           "  --reuse-progress  (R1 diagnostics: stderr progress markers, unbuffered)\n"
           "  --reuse-preload   (R1: load in-files before graph creation; frame 0 skips reset/load)\n"
           "  --reuse-subgraph  (R1c: one midaSubgraph per segment, add-order execution, O(1)\n"
           "                 driver buffers per segment; requires --reuse/--serve)\n"
           "  --reuse-subgraph-no-barrier  (debug: omit per-node subgraph barriers; reproduces\n"
           "                 the pre-fix R1c TMA RAW mismatch; requires --reuse-subgraph)\n"
           "  --reuse-subgraph-no-cache-flush  (debug/ablation: keep per-node barriers but\n"
           "                 omit the global cache flush node; reproduces the R1c p13 stale\n"
           "                 TMA read; requires --reuse-subgraph)\n"
           "  --reuse-stream   (R2: buffers/modules/parsed plan resident; inside every frame\n"
           "                 rebuild each segment graph, instantiate, launch+sync, destroy;\n"
           "                 peak driver buffers ~4*split_nodes; requires --reuse/--serve)\n"
           "  --frames N       reuse-path frame count (default 1; same as --reuse N; if both\n"
           "                 are given they must agree; combine with --reuse-stream or\n"
           "                 --reuse-subgraph for the R2/R1c modes)\n"
           "  --frame-seed BASE  deterministic per-frame input rewrite: frame k replaces every\n"
           "                 in-file buffer with splitmix64 bytes from (BASE+k, file path),\n"
           "                 preserving file length; default reloads the same in-files\n"
           "  --reuse-fd-budget N  (R1c: override auto handle-budget preflight; default\n"
           "                 min(RLIMIT_NOFILE,32768)-64; graph mode refuses cleanly with exit 12)\n"
           "  --batch FILE  (one job per line: plan=... in_list=... out_list=... elf_dir=...\n"
           "                 [split_nodes=N] [no_inspect=0|1] [iters=N]; single Rt, modules resident)\n");
}

int main(int argc, char **argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    std::string plan, lib, batch;
    bool selftest_mode = false;
    int reuse_frames = 0;
    int frames_opt = 0;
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
        else if (a == "--timing")
            g_timing_on = true;
        else if (a == "--quiet")
            g_quiet = true;
        else if (a == "--reuse" || a == "--serve") {
            std::string v = next();
            reuse_frames = (int)parse_u64(v);
            if (reuse_frames < 1) die("--reuse/--serve must be >= 1", v);
        }
        else if (a == "--reuse-progress")
            gopts.reuse_progress = true;
        else if (a == "--reuse-preload")
            gopts.reuse_preload = true;
        else if (a == "--reuse-subgraph")
            gopts.reuse_subgraph = true;
        else if (a == "--reuse-subgraph-no-barrier")
            gopts.reuse_subgraph_no_barrier = true;
        else if (a == "--reuse-subgraph-no-cache-flush")
            gopts.reuse_subgraph_no_cache_flush = true;
        else if (a == "--reuse-stream")
            gopts.reuse_stream = true;
        else if (a == "--reuse-fd-budget")
            gopts.reuse_fd_budget = parse_u64(next());
        else if (a == "--frames") {
            uint64_t v = parse_u64(next());
            if (v < 1 || v > 1000000) die("--frames must be 1..1000000", std::to_string(v));
            frames_opt = (int)v;
        } else if (a == "--frame-seed") {
            gopts.frame_seed = parse_u64(next());
            gopts.frame_seed_given = true;
        }
        else if (a == "--help" || a == "-h") {
            usage();
            return 0;
        } else {
            die("unknown option", a);
        }
    }
    if (frames_opt > 0) {
        if (reuse_frames > 0 && reuse_frames != frames_opt) {
            fprintf(stderr, "error: --frames %d disagrees with --reuse/--serve %d\n",
                    frames_opt, reuse_frames);
            return 2;
        }
        reuse_frames = frames_opt;
        gopts.frames_explicit = true;
    }
    if (gopts.frame_seed_given && reuse_frames <= 0) {
        fprintf(stderr, "error: --frame-seed requires --frames N or --reuse/--serve N\n");
        return 2;
    }
    if (gopts.reuse_subgraph && reuse_frames <= 0) {
        fprintf(stderr, "error: --reuse-subgraph requires --reuse/--serve N\n");
        return 2;
    }
    if (gopts.reuse_stream && reuse_frames <= 0) {
        fprintf(stderr, "error: --reuse-stream requires --reuse/--serve N\n");
        return 2;
    }
    if (gopts.reuse_subgraph && gopts.reuse_stream) {
        fprintf(stderr, "error: --reuse-subgraph and --reuse-stream are mutually exclusive\n");
        return 2;
    }
    if (gopts.reuse_subgraph_no_barrier && !gopts.reuse_subgraph) {
        fprintf(stderr, "error: --reuse-subgraph-no-barrier requires --reuse-subgraph\n");
        return 2;
    }
    if (gopts.reuse_subgraph_no_cache_flush && !gopts.reuse_subgraph) {
        fprintf(stderr, "error: --reuse-subgraph-no-cache-flush requires --reuse-subgraph\n");
        return 2;
    }
    if (gopts.reuse_stream && gopts.clobber) {
        fprintf(stderr, "error: --reuse-stream and --clobber-after-add are mutually exclusive\n");
        return 2;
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
        if (reuse_frames > 0) {
            fprintf(stderr, "error: --batch and --reuse/--serve are mutually exclusive\n");
            return 2;
        }
        return run_batch(batch);
    }
    if (plan.empty()) {
        usage();
        return 2;
    }
    g_timing_job = 0;
    if (reuse_frames > 0) {
        if (gopts.iters != 1) {
            fprintf(stderr, "error: --reuse/--serve requires --iters 1 (default)\n");
            return 2;
        }
        if (gopts.reuse_subgraph &&
            (!A->sub_create || !A->sub_add || !A->sub_inst || !A->sub_destroy ||
             !A->sub_exec_destroy || !A->sub_launch ||
             (!gopts.reuse_subgraph_no_barrier &&
              (!A->sub_barrier ||
               (!gopts.reuse_subgraph_no_cache_flush && !A->sub_cache_flush))))) {
            fprintf(stderr,
                    "error: --reuse-subgraph requires midaSubgraphCreate/"
                    "AddKernelNode/Instantiate/Destroy, midaSubgraphExecDestroy and "
                    "midaStreamLaunchSubgraphAsync (and midaSubgraphAddBarrierNode "
                    "unless --reuse-subgraph-no-barrier, and "
                    "midaSubgraphAddCacheFlushNode unless "
                    "--reuse-subgraph-no-cache-flush)\n");
            return 2;
        }
        return run_reuse(plan, gopts, out_files, dumps, reuse_frames);
    }
    return run_plan(plan, gopts, out_files, dumps);
}
