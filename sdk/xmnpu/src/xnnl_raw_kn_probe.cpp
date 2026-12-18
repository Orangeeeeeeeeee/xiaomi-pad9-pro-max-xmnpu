// xnnl_raw_kn_probe.cpp - raw mida kernel-node probes for Gather on O3 NPU.
//
// Modes:
//   gather_ref : xnnlGatherCreateGraph reference path (rank-2 flat input [D,row],
//                rank-1 INT32 indices [K], rank-2 output [K,row], axis=0).
//   gather_raw : single raw mida kernel node for gatherInt8TmaSt / gatherInt8
//                (and any other loaded gather kernel name via XNAME).
//   gather_info: print ELF metadata + kernel lookup rc for a list of names.
//
// All GPU memory allocations are bracketed with midaMemoryCacheStart/End.
// Env:
//   XD      input rows D               (default 261120)
//   XRD     bytes/elements per row     (default 16)
//   XK      number of indices K        (default 64)
//   XDT     xnnl dtype                 (default 4 = INT8)
//   XLAYOUT flat rank2 layout          (default 2 = NHWC)
//   XCHUNK  ref chunk size (0=single)  (default 65536)
//   XNAME   raw kernel name            (default gatherInt8TmaSt)
//   XIDX    gather ELF index           (default 30)
//   XTMAID  TMA id field (5..20)       (default 0)
//   XW0X    extra word0 bits           (default 0)
//   XSMEM   sharedMemBytes             (default 0x20000)
//   XB0,XB1,XTB0,XTB1,XG0,XG1,XP0,XP1  tiling overrides (-1 = auto formula)
//   XINTER, XTRV                       xnode tail (default 1,0)
//   XITERS  timing iterations          (default 1)
//   XCHECK  CPU compare                (default 1)
#include <dlfcn.h>
#include <time.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
    DT_FLOAT = 0, DT_HALF = 1, DT_INT8 = 4, DT_UINT8 = 5, DT_INT16 = 6,
    DT_UINT16 = 7, DT_INT32 = 8,
    LAYOUT_LINEAR = 0, LAYOUT_NHWC = 2,
};

struct api_t {
    int (*device_get)(void **, int, midaDeviceConfig *);
    int (*mem_alloc)(void **, void *, uint64_t, uint32_t, uint32_t, const char *);
    int (*mem_free)(void *);
    void *(*mem_ptr)(void *);
    uint64_t (*mem_va)(void *);
    int (*mem_cache_start)(void *);
    int (*mem_cache_end)(void *);
    int (*sub_create)(void **, void *, void *);
    int (*sub_instantiate)(void **, void *, midaSubgraphExecParams *);
    int (*stream_create)(void **, void *, midaStreamConfig *);
    int (*stream_launch)(void *, midaLaunchConfig *, void *);
    int (*stream_sync)(void *);

    int (*xcreate)(void **, void *);
    int (*xdestroy)(void *);
    int (*create_desc)(void **);
    int (*destroy_desc)(void *);
    int (*set_desc)(void *, const int *, unsigned, int, int, int, std::string);
    int (*gather)(void *, void *, int, void *, void *, void *, void *, void *, void *);

    int (*get_elf_data)(uint32_t, void **);
    int (*get_elf_size)(uint32_t, uint64_t *);
    int (*mod_load)(void **, void *, const void *, uint32_t);
    int (*mod_fn)(void **, void *, const char *);
    int (*g_create)(void **, void *);
    int (*g_add)(void **, void *, void **, uint32_t, void *);
    int (*g_inst)(void **, void *);
    int (*g_launch)(void *, void *, void *);
    int (*dev_sync)(void *);
    void (*tma_ls_init)(void *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                        uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                        const uint32_t *, const uint32_t *, uint32_t, uint32_t,
                        const uint32_t *, const uint32_t *, const uint32_t *,
                        const uint32_t *, uint32_t);
};

static api_t *A;
static void *g_hnumd, *g_hxnnl;

template <typename T>
static void need(void *lib, T &fn, const char *name) {
    fn = reinterpret_cast<T>(dlsym(lib, name));
    if (!fn) {
        fprintf(stderr, "missing symbol %s\n", name);
        exit(2);
    }
}
static int env_int(const char *k, int dflt) {
    const char *s = getenv(k);
    return s && *s ? atoi(s) : dflt;
}
static double now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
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
    need(g_hnumd, A->mem_alloc, "midaMemoryAlloc");
    need(g_hnumd, A->mem_free, "midaMemoryFree");
    need(g_hnumd, A->mem_ptr, "midaMemoryGetPtr");
    need(g_hnumd, A->mem_va, "midaMemoryGetDeviceVa");
    need(g_hnumd, A->mem_cache_start, "midaMemoryCacheStart");
    need(g_hnumd, A->mem_cache_end, "midaMemoryCacheEnd");
    need(g_hnumd, A->sub_create, "midaSubgraphCreate");
    need(g_hnumd, A->sub_instantiate, "midaSubgraphInstantiate");
    need(g_hnumd, A->stream_create, "midaStreamCreate");
    need(g_hnumd, A->stream_launch, "midaStreamLaunchSubgraphAsync");
    need(g_hnumd, A->stream_sync, "midaStreamSynchronize");

    need(g_hxnnl, A->xcreate, "xnnlCreate");
    need(g_hxnnl, A->xdestroy, "xnnlDestroy");
    need(g_hxnnl, A->create_desc, "xnnlCreateTensorDescriptor");
    need(g_hxnnl, A->destroy_desc, "xnnlDestroyTensorDescriptor");
    need(g_hxnnl, A->set_desc, "xnnlSetTensorDescriptor");
    need(g_hxnnl, A->gather, "xnnlGatherCreateGraph");
    need(g_hxnnl, A->get_elf_data, "xnnlGetDiscreteElfData");
    need(g_hxnnl, A->get_elf_size, "xnnlGetDiscreteElfSize");

    need(g_hnumd, A->mod_load, "midaModuleLoadData");
    need(g_hnumd, A->mod_fn, "midaModuleGetFunction");
    need(g_hnumd, A->g_create, "midaGraphCreate");
    need(g_hnumd, A->g_add, "midaGraphAddKernelNode");
    need(g_hnumd, A->g_inst, "midaGraphInstantiate");
    need(g_hnumd, A->g_launch, "midaStreamLaunchGraphAsync");
    need(g_hnumd, A->dev_sync, "midaDeviceSynchronize");
    A->tma_ls_init = reinterpret_cast<decltype(A->tma_ls_init)>(
        dlsym(g_hnumd, "MIBoxTmaLsArgsInit"));
}

struct buf_t {
    void *mem = nullptr, *cpu = nullptr;
    uint64_t va = 0, bytes = 0;
};
static void buf_begin(buf_t &b) { if (A->mem_cache_start) A->mem_cache_start(b.mem); }
static void buf_end(buf_t &b) { if (A->mem_cache_end) A->mem_cache_end(b.mem); }

static int buf_alloc(void *dev, buf_t *b, uint64_t bytes, const char *name) {
    uint64_t want = (bytes + 0xfff) & ~0xfffull;
    if (!want) want = 0x1000;
    int flag = env_int("O3NPU_MEM_FLAG", env_int("KN_MEM_FLAG", 5));
    int rc = A->mem_alloc(&b->mem, dev, want, (uint32_t)flag, 0, name);
    if (rc || !b->mem) {
        fprintf(stderr, "midaMemoryAlloc(%s,%llu) -> %d\n", name,
                (unsigned long long)want, rc);
        return -1;
    }
    // Clean dirty cache lines left by the dmabuf allocator.
    buf_begin(*b);
    buf_end(*b);
    b->cpu = A->mem_ptr(b->mem);
    b->va = A->mem_va(b->mem);
    b->bytes = bytes;
    printf("alloc %-8s bytes=%llu cpu=%p va=0x%llx\n", name,
           (unsigned long long)bytes, b->cpu, (unsigned long long)b->va);
    return (b->cpu && b->va) ? 0 : -1;
}
static void buf_write(buf_t &b, const void *src, size_t n) {
    buf_begin(b);
    if (src) memcpy(b.cpu, src, n);
    else memset(b.cpu, 0, n);
    buf_end(b);
}
static void buf_fill(buf_t &b, uint8_t v, size_t n) {
    buf_begin(b);
    memset(b.cpu, v, n);
    buf_end(b);
}
static void buf_read_begin(buf_t &b) { buf_begin(b); }
static void buf_read_end(buf_t &b) { buf_end(b); }

struct rt_t {
    void *dev = nullptr, *xh = nullptr, *stream = nullptr, *sub = nullptr;
};
static int rt_init(rt_t *r, bool need_xh) {
    midaDeviceConfig dcfg;
    memset(&dcfg, 0, sizeof dcfg);
    int rc = A->device_get(&r->dev, 0, &dcfg);
    printf("midaDeviceGet -> %d dev=%p\n", rc, r->dev);
    if (rc || !r->dev) return 3;
    if (need_xh) {
        rc = A->xcreate(&r->xh, r->dev);
        printf("xnnlCreate -> %d handle=%p\n", rc, r->xh);
        if (rc || !r->xh) return 3;
    }
    midaStreamConfig scfg;
    memset(&scfg, 0, sizeof scfg);
    scfg.type = 1;
    rc = A->stream_create(&r->stream, r->dev, &scfg);
    printf("midaStreamCreate -> %d stream=%p\n", rc, r->stream);
    if (rc || !r->stream) return 3;
    rc = A->sub_create(&r->sub, r->dev, nullptr);
    printf("midaSubgraphCreate -> %d sub=%p\n", rc, r->sub);
    if (rc || !r->sub) return 3;
    return 0;
}

static int launch_sub(rt_t &r, void *exec, const char *nm, double *ms_out) {
    midaLaunchConfig lc;
    memset(&lc, 0, sizeof lc);
    lc.cu_num = (uint32_t)env_int("O3NPU_CU", 2);
    lc.performance_level = (uint32_t)env_int("O3NPU_PERF", 2);
    lc.ddr_ratio = 1.0f;
    lc.fw_timeout = (uint32_t)env_int("XNNLFG_TIMEOUT", 10000);
    lc.name = nm;
    double t0 = now_ms();
    int lr = A->stream_launch(exec, &lc, r.stream);
    int sr = lr == 0 ? A->stream_sync(r.stream) : lr;
    double dt = now_ms() - t0;
    if (ms_out) *ms_out = dt;
    if (lr || sr) printf("launch=%d sync=%d\n", lr, sr);
    return lr || sr ? -1 : 0;
}

// ---- deterministic test data / CPU reference -------------------------------
static uint8_t g_in_pat(size_t i) { return (uint8_t)((i * 37u + 11u) & 0xffu); }
static uint32_t g_idx_val(uint32_t k, uint32_t D) {
    if (k == 0) return D ? D - 1 : 0;
    return (uint32_t)(((uint64_t)k * 104729u + 17u) % (uint64_t)D);
}
static void fill_input(buf_t &b, size_t elems, int esz) {
    uint8_t tmp[8];
    buf_begin(b);
    uint8_t *p = (uint8_t *)b.cpu;
    for (size_t i = 0; i < elems; i++) {
        for (int j = 0; j < esz; j++) tmp[j] = g_in_pat(i * (size_t)esz + (size_t)j);
        if (esz == 1) p[i] = tmp[0];
        else if (esz == 2) { uint16_t h = (uint16_t)((g_in_pat(i) & 0xff) | ((g_in_pat(i + 7) & 0xff) << 8)); memcpy(p + i * 2, &h, 2); }
        else { uint32_t w = (uint32_t)((g_in_pat(i) & 0xff) | ((g_in_pat(i + 1) & 0xff) << 8) | ((g_in_pat(i + 2) & 0xff) << 16) | ((g_in_pat(i + 3) & 0xff) << 24)); memcpy(p + i * 4, &w, 4); }
    }
    buf_end(b);
}
static void fill_indices(buf_t &b, uint32_t K, uint32_t D) {
    buf_begin(b);
    int32_t *p = (int32_t *)b.cpu;
    for (uint32_t k = 0; k < K; k++) p[k] = (int32_t)g_idx_val(k, D);
    buf_end(b);
}
static int esz_of(int dt) { return dt == DT_HALF || dt == DT_INT16 || dt == DT_UINT16 ? 2 : (dt == DT_FLOAT || dt == DT_INT32 ? 4 : 1); }

// ---- mode: gather_ref -------------------------------------------------------
static int mode_gather_ref() {
    rt_t r;
    if (rt_init(&r, true)) return 3;
    int D = env_int("XD", 261120), ROW = env_int("XRD", 16), K = env_int("XK", 64);
    int dt = env_int("XDT", DT_INT8);
    int layout = env_int("XLAYOUT", LAYOUT_NHWC);
    int chunk = env_int("XCHUNK", 65536);
    int iters = env_int("XITERS", 1);
    if (chunk <= 0) chunk = K;
    int esz = esz_of(dt);
    int row_bytes = ROW * esz;
    size_t in_bytes = (size_t)D * row_bytes;
    size_t out_bytes = (size_t)K * row_bytes;
    printf("gather_ref: D=%d ROW=%d(esz=%d,row_bytes=%d) K=%d dt=%d layout=%d chunk=%d\n",
           D, ROW, esz, row_bytes, K, dt, layout, chunk);
    buf_t bin{}, bidx{}, bout{};
    if (buf_alloc(r.dev, &bin, in_bytes, "ga_in")) return 6;
    if (buf_alloc(r.dev, &bidx, (uint64_t)K * 4, "ga_idx")) return 6;
    if (buf_alloc(r.dev, &bout, out_bytes, "ga_out")) return 6;
    fill_input(bin, (size_t)D * ROW, esz);
    fill_indices(bidx, (uint32_t)K, (uint32_t)D);
    buf_fill(bout, 0xA5, out_bytes);

    std::vector<void *> keep;
    std::vector<void *> descs;
    auto mkdesc = [&](const int *dims, int rank, int lay, int dtype, const char *nm) -> void * {
        void *d = nullptr;
        int rc = A->create_desc(&d);
        if (rc || !d) { fprintf(stderr, "create_desc(%s) -> %d\n", nm, rc); return nullptr; }
        rc = A->set_desc(d, dims, (unsigned)rank, lay, dtype, 0, std::string(nm));
        if (rc) { fprintf(stderr, "set_desc(%s) -> %d\n", nm, rc); return nullptr; }
        keep.push_back(d);
        return d;
    };
    int ret = 0;
    uint64_t idx_va = bidx.va, out_va = bout.va;
    for (int k0 = 0; k0 < K; k0 += chunk) {
        int kc = K - k0 < chunk ? K - k0 : chunk;
        int ddims[2] = {D, ROW};
        int idims[1] = {kc};
        int odims[2] = {kc, ROW};
        void *dd = mkdesc(ddims, 2, layout, dt, "ga_data");
        void *id = mkdesc(idims, 1, LAYOUT_LINEAR, DT_INT32, "ga_ind");
        void *od = mkdesc(odims, 2, layout, dt, "ga_out");
        if (!dd || !id || !od) { ret = 4; break; }
        int rc = A->gather(r.xh, r.sub, 0, dd, (void *)bin.va, id,
                           (void *)(idx_va + (uint64_t)k0 * 4),
                           od, (void *)(out_va + (uint64_t)k0 * row_bytes));
        printf("gather(k0=%d kc=%d) -> %d\n", k0, kc, rc);
        if (rc) { ret = 5; break; }
    }
    if (ret) return ret;
    void *exec = nullptr;
    midaSubgraphExecParams ep;
    memset(&ep, 0, sizeof ep);
    ep.l2bSize = (uint32_t)env_int("XNNLFG_L2B", 0);
    int rc = A->sub_instantiate(&exec, r.sub, &ep);
    printf("sub_instantiate -> %d exec=%p\n", rc, exec);
    if (rc || !exec) return 7;
    int lr = 0;
    double ms = 0;
    for (int it = 0; it < iters && !lr; it++) {
        double dt_ms = 0;
        if (launch_sub(r, exec, "raw_kn_gather_ref", &dt_ms)) lr = -1;
        else ms = dt_ms;
        if (iters > 1) printf("  iter %d: %.3f ms\n", it, dt_ms);
    }
    if (lr) return 8;
    printf("ref sync %.3f ms\n", ms);

    // CPU compare
    if (env_int("XCHECK", 1)) {
        buf_begin(bout);
        buf_begin(bidx);
        buf_begin(bin);
        uint8_t *o = (uint8_t *)bout.cpu;
        const uint8_t *in = (const uint8_t *)bin.cpu;
        const int32_t *ix = (const int32_t *)bidx.cpu;
        size_t mism = 0, first = (size_t)-1;
        for (int k = 0; k < K; k++) {
            int32_t row = ix[k];
            if (row < 0 || row >= D) { if (mism < 12) printf("  BAD IDX k=%d row=%d\n", k, row); mism++; continue; }
            for (int r = 0; r < row_bytes; r++) {
                uint8_t exp = in[(size_t)row * row_bytes + r];
                uint8_t got = o[(size_t)k * row_bytes + r];
                if (exp != got) {
                    if (first == (size_t)-1) first = (size_t)k * row_bytes + r;
                    if (mism < 12) printf("  MIS k=%d r=%d row=%d exp=%02x got=%02x\n", k, r, row, exp, got);
                    mism++;
                }
            }
        }
        printf("gather_ref CPU check: total=%zu mismatches=%zu first=%zd %s\n",
               (size_t)K * row_bytes, mism, (ssize_t)first, mism ? "FAIL" : "PASS");
        buf_end(bout);
        buf_end(bidx);
        buf_end(bin);
        if (mism) return 9;
    }
    return 0;
}

// ---- mode: gather_info ------------------------------------------------------
static int mode_gather_info() {
    rt_t r;
    if (rt_init(&r, false)) return 3;
    int idx = env_int("XIDX", 30);
    void *elf = nullptr;
    uint64_t esz = 0;
    int rd1 = A->get_elf_data((uint32_t)idx, &elf), rd2 = A->get_elf_size((uint32_t)idx, &esz);
    printf("elf[%d]: data_rc=%d size_rc=%d size=%llu ptr=%p\n", idx, rd1, rd2, (unsigned long long)esz, elf);
    if (!elf || !esz) return 5;
    void *mod = nullptr;
    int rc = A->mod_load(&mod, r.dev, elf, (uint32_t)esz);
    printf("midaModuleLoadData -> %d mod=%p\n", rc, mod);
    if (rc || !mod) return 5;
    const char *names[] = {"gatherFloat", "gatherHalf", "gatherInt8", "gatherUint8",
                           "gatherInt16", "gatherUint16", "gatherInt32", "gatherUint32",
                           "gatherFloatTmaSt", "gatherHalfTmaSt", "gatherInt8TmaSt",
                           "gatherUint8TmaSt", "gatherInt16TmaSt", "gatherUint16TmaSt",
                           "gatherInt32TmaSt", "gatherUint32TmaSt"};
    for (const char *n : names) {
        void *fn = nullptr;
        int x = A->mod_fn(&fn, mod, n);
        printf("  fn %-20s rc=%d ptr=%p\n", n, x, fn);
    }
    return 0;
}

// ---- raw kernel node helpers ------------------------------------------------
struct xparam { void *data; uint32_t size; uint32_t type; };
struct xnode {
    uint32_t dispatchDim[3], thdblkDim[3], baseThdblkId[3], gridDim[3];
    uint32_t sharedMemBytes, reserved34;
    void *func;
    xparam *params;
    uint32_t subGridId, gridId, interleave, traversal;
};

static int mode_gather_raw() {
    rt_t r;
    if (rt_init(&r, false)) return 3;
    int D = env_int("XD", 261120), ROW = env_int("XRD", 16), K = env_int("XK", 64);
    int dt = env_int("XDT", DT_INT8);
    int idx = env_int("XIDX", 30);
    const char *kname = getenv("XNAME");
    if (!kname || !*kname) kname = "gatherInt8TmaSt";
    bool is_tma = strstr(kname, "TmaSt") != nullptr;
    int esz = esz_of(dt);
    int row_bytes = ROW * esz;
    size_t in_bytes = (size_t)D * row_bytes;
    size_t out_bytes = (size_t)K * row_bytes;
    printf("gather_raw: name=%s tma=%d D=%d ROW=%d K=%d dt=%d idx=%d\n",
           kname, (int)is_tma, D, ROW, K, dt, idx);

    void *elf = nullptr;
    uint64_t esz_elf = 0;
    int rd1 = A->get_elf_data((uint32_t)idx, &elf), rd2 = A->get_elf_size((uint32_t)idx, &esz_elf);
    printf("elf[%d]: data_rc=%d size_rc=%d size=%llu ptr=%p\n", idx, rd1, rd2,
           (unsigned long long)esz_elf, elf);
    if (!elf || !esz_elf) return 5;
    const unsigned char *ep = (const unsigned char *)elf;
    printf("elf head: %02x %02x %02x %02x\n", ep[0], ep[1], ep[2], ep[3]);
    void *mod = nullptr;
    int rc = A->mod_load(&mod, r.dev, elf, (uint32_t)esz_elf);
    printf("midaModuleLoadData -> %d mod=%p\n", rc, mod);
    if (rc || !mod) return 5;
    void *fn = nullptr;
    rc = A->mod_fn(&fn, mod, kname);
    printf("midaModuleGetFunction(%s) -> %d fn=%p\n", kname, rc, fn);
    if (rc || !fn) return 5;

    buf_t bin{}, bidx{}, bout{};
    if (buf_alloc(r.dev, &bin, in_bytes, "raw_in")) return 6;
    if (buf_alloc(r.dev, &bidx, (uint64_t)K * 4, "raw_idx")) return 6;
    if (buf_alloc(r.dev, &bout, out_bytes, "raw_out")) return 6;
    fill_input(bin, (size_t)D * ROW, esz);
    fill_indices(bidx, (uint32_t)K, (uint32_t)D);
    buf_fill(bout, 0xA5, out_bytes);

    // Tiling per xnnlGatherCreateGraph (axis=0, rank2 input) disassembly.
    uint32_t smem = (uint32_t)env_int("XSMEM", 0x20000);
    uint32_t inner = (uint32_t)ROW, outer = 1, Ksz = (uint32_t)K;
    int esz_mul = (int)esz;
    uint32_t box0, box1, tb0, tb1, g0, g1;
    if (inner * esz_mul < smem) {
        box0 = inner;
        uint32_t b1 = smem / (inner * esz_mul);
        box1 = b1 < Ksz ? b1 : Ksz;
        uint32_t t = (uint32_t)(inner + 31) / 32u;
        if (t > 16) t = 16;
        tb0 = 32u * t;
        uint32_t tb = 512u / tb0;
        tb1 = box1 < tb ? box1 : tb;
        g0 = 1;
        g1 = (Ksz + box1 - 1) / box1;
    } else {
        box0 = smem / (uint32_t)esz_mul;
        box1 = 1;
        tb0 = 512;
        tb1 = 1;
        g0 = (inner + box0 - 1) / box0;
        g1 = 1;
    }
    if (env_int("XB0", -1) >= 0) box0 = (uint32_t)env_int("XB0", -1);
    if (env_int("XB1", -1) >= 0) box1 = (uint32_t)env_int("XB1", -1);
    if (env_int("XTB0", -1) >= 0) tb0 = (uint32_t)env_int("XTB0", -1);
    if (env_int("XTB1", -1) >= 0) tb1 = (uint32_t)env_int("XTB1", -1);
    if (env_int("XG0", -1) >= 0) g0 = (uint32_t)env_int("XG0", -1);
    if (env_int("XG1", -1) >= 0) g1 = (uint32_t)env_int("XG1", -1);
    uint32_t pay0 = (box0 + tb0 - 1) / tb0, pay1 = (box1 + tb1 - 1) / tb1;
    if (env_int("XP0", -1) >= 0) pay0 = (uint32_t)env_int("XP0", -1);
    if (env_int("XP1", -1) >= 0) pay1 = (uint32_t)env_int("XP1", -1);
    printf("tiling: outer=%u inner=%u K=%u box={%u,%u,1} tb={%u,%u,1} grid={%u,%u,1} pay={%u,%u} smem=%u\n",
           outer, inner, Ksz, box0, box1, tb0, tb1, g0, g1, pay0, pay1, smem);

    // TMA descriptor for output store (builder-exact layout via MIBoxTmaLsArgsInit).
    uint8_t tma64[64];
    memset(tma64, 0, sizeof tma64);
    uint32_t dims3[3] = {inner, Ksz, outer};
    uint32_t dims4[4] = {inner, Ksz, outer, 1};
    uint32_t boxa[4] = {box0, box1, 1, 1};
    uint32_t boxb[4] = {box0, box1, 1, 1};
    uint32_t z16[4] = {0, 0, 0, 0};
    uint32_t fmt = (dt == DT_HALF) ? 2u : (dt == DT_FLOAT ? 3u : (dt == DT_INT8 || dt == DT_UINT8 ? 1u : 2u));
    uint32_t w0x = (uint32_t)env_int("XW0X", 0);
    uint32_t tmaid = (uint32_t)env_int("XTMAID", 0);
    if (w0x == 0) {
        // default builder word0: fmt | (3<<3) | (tmaid<<5); low 64B descriptor built by helper
        if (A->tma_ls_init) {
            A->tma_ls_init(tma64, fmt, 3, tmaid, 0, 0, 0, 0, 0, 0, 0, 0,
                           dims3, dims4, (uint32_t)(bout.va & 0xffffffffULL),
                           (uint32_t)(bout.va >> 24), boxa, boxb, z16, z16, 0);
        } else {
            fprintf(stderr, "MIBoxTmaLsArgsInit missing\n");
            return 4;
        }
    } else {
        uint32_t w0 = (fmt & 7u) | (3u << 3) | ((tmaid & 0xffffu) << 5) | w0x;
        tma64[0] = (uint8_t)w0; tma64[1] = (uint8_t)(w0 >> 8);
        tma64[2] = (uint8_t)(w0 >> 16); tma64[3] = (uint8_t)(w0 >> 24);
        for (int i = 0; i < 3; i++) {
            tma64[8 + i * 2] = (uint8_t)dims3[i]; tma64[9 + i * 2] = (uint8_t)(dims3[i] >> 8);
            tma64[14 + i * 2] = (uint8_t)(dims4[i] & 0xff); tma64[15 + i * 2] = (uint8_t)(dims4[i] >> 8);
        }
        tma64[20] = (uint8_t)(dims4[3] & 0xff);
        uint64_t va = bout.va & 0xffffffffffULL;
        tma64[21] = (uint8_t)va; tma64[22] = (uint8_t)(va >> 8); tma64[23] = (uint8_t)(va >> 16);
        tma64[24] = (uint8_t)(va >> 24); tma64[25] = (uint8_t)(va >> 32);
        for (int i = 0; i < 3; i++) {
            tma64[26 + i * 2] = (uint8_t)boxa[i]; tma64[27 + i * 2] = (uint8_t)(boxa[i] >> 8);
            tma64[34 + i * 2] = (uint8_t)boxb[i]; tma64[35 + i * 2] = (uint8_t)(boxb[i] >> 8);
        }
        tma64[32] = 1; tma64[33] = 1;
    }
    printf("tma64:");
    for (int i = 0; i < 40; i++) printf(" %02x", tma64[i]);
    printf("\n");

    uint64_t in_va = bin.va, idx_va = bidx.va, out_va = bout.va;
    uint32_t p_outer = outer, p_inner = inner, p_k = Ksz;
    uint32_t p_axis = (uint32_t)D;
    uint32_t p_box0 = box0, p_box1 = box1, p_pay0 = pay0, p_pay1 = pay1;
    xparam kp[11];
    memset(kp, 0, sizeof kp);
    if (is_tma) {
        kp[0] = {tma64, 64, 1};
    } else {
        kp[0] = {&out_va, 8, 0};
    }
    kp[1] = {&in_va, 8, 0};
    kp[2] = {&idx_va, 8, 0};
    kp[3] = {&p_outer, 4, 0};
    kp[4] = {&p_inner, 4, 0};
    kp[5] = {&p_k, 4, 0};
    kp[6] = {&p_axis, 4, 0};
    kp[7] = {&p_box0, 4, 0};
    kp[8] = {&p_box1, 4, 0};
    kp[9] = {&p_pay0, 4, 0};
    kp[10] = {&p_pay1, 4, 0};

    xnode np;
    memset(&np, 0, sizeof np);
    np.dispatchDim[0] = g0; np.dispatchDim[1] = g1; np.dispatchDim[2] = 1;
    np.thdblkDim[0] = tb0; np.thdblkDim[1] = tb1; np.thdblkDim[2] = 1;
    np.gridDim[0] = g0; np.gridDim[1] = g1; np.gridDim[2] = 1;
    np.sharedMemBytes = smem;
    np.func = fn;
    np.params = kp;
    np.interleave = (uint32_t)env_int("XINTER", 1);
    np.traversal = (uint32_t)env_int("XTRV", 0);

    void *graph = nullptr, *node = nullptr, *exec = nullptr;
    rc = A->g_create(&graph, r.dev);
    printf("midaGraphCreate -> %d graph=%p\n", rc, graph);
    int rc2 = rc ? rc : A->g_add(&node, graph, nullptr, 0, &np);
    printf("midaGraphAddKernelNode -> %d node=%p\n", rc2, node);
    int rc3 = rc2 ? rc2 : A->g_inst(&exec, graph);
    printf("midaGraphInstantiate -> %d exec=%p\n", rc3, exec);
    if (rc3) return 7;
    int iters = env_int("XITERS", 1);
    int lr = 0;
    double ms = 0;
    for (int it = 0; it < iters && !lr; it++) {
        double t0 = now_ms();
        int lrc = A->g_launch(exec, nullptr, r.stream);
        int src = lrc == 0 ? A->stream_sync(r.stream) : lrc;
        int drc = A->dev_sync(r.dev);
        ms = now_ms() - t0;
        printf("LaunchGraphAsync=%d StreamSync=%d DeviceSync=%d (%.3f ms)\n", lrc, src, drc, ms);
        if (lrc || src || drc) lr = 1;
    }
    if (env_int("XCHECK", 1)) {
        buf_begin(bout);
        buf_begin(bidx);
        buf_begin(bin);
        uint8_t *o = (uint8_t *)bout.cpu;
        const uint8_t *in = (const uint8_t *)bin.cpu;
        const int32_t *ix = (const int32_t *)bidx.cpu;
        size_t mism = 0, first = (size_t)-1;
        for (int k = 0; k < K; k++) {
            int32_t row = ix[k];
            if (row < 0 || row >= D) { if (mism < 12) printf("  BAD IDX k=%d row=%d\n", k, row); mism++; continue; }
            for (int rr = 0; rr < row_bytes; rr++) {
                uint8_t exp = in[(size_t)row * row_bytes + rr];
                uint8_t got = o[(size_t)k * row_bytes + rr];
                if (exp != got) {
                    if (first == (size_t)-1) first = (size_t)k * row_bytes + rr;
                    if (mism < 12) printf("  MIS k=%d r=%d row=%d exp=%02x got=%02x\n", k, rr, row, exp, got);
                    mism++;
                }
            }
        }
        printf("gather_raw CPU check: total=%zu mismatches=%zu first=%zd %s\n",
               (size_t)K * row_bytes, mism, (ssize_t)first, mism ? "FAIL" : "PASS");
        buf_end(bout);
        buf_end(bidx);
        buf_end(bin);
        if (mism) return 9;
    }
    if (lr) return 8;
    return 0;
}

int main(int argc, char **argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    setvbuf(stderr, nullptr, _IONBF, 0);
    load_libs();
    bind_api();
    const char *mode = argc > 1 ? argv[1] : "gather_ref";
    int rc = 2;
    if (!strcmp(mode, "gather_ref")) rc = mode_gather_ref();
    else if (!strcmp(mode, "gather_raw")) rc = mode_gather_raw();
    else if (!strcmp(mode, "gather_info")) rc = mode_gather_info();
    else fprintf(stderr, "unknown mode %s\n", mode);
    printf("mode=%s rc=%d\n", mode, rc);
    return rc;
}
