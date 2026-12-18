// xnnl_kn_add_probe.cpp - kernel-node ADD primitives on O3 NPU (bellv100).
// Modes:
//   info    : xnnlCreateKernelInfo/xnnlGetKernelInfo/xnnlDestroyKernelInfo + xnnlGetDemoAddKernelInfo
//   demo    : xnnlDemoAddCreateKernel (float32 DemoAddKernel: C = A + B)
//   dequant : xnnlAddDequantAddKernelNode (int8/f16 DequantAdd path)
#include <dlfcn.h>

#include <cmath>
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
    XNNL_DATA_FLOAT = 0,
    XNNL_DATA_HALF = 1,
    XNNL_DATA_INT8 = 4,
    XNNL_TENSOR_NHWC = 2,
    XNNL_MEM_DDR = 0,
    XNNL_MEM_L2B = 1,
};

struct api_t {
    int (*device_get)(void **, int, midaDeviceConfig *);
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
    int (*set_box)(void *, const int *, const int *);
    int (*create_kernel_info)(void **);
    int (*destroy_kernel_info)(void *);
    int (*get_kernel_info)(void *, uint32_t *, uint64_t *, uint64_t *, void *, void *,
                           uint64_t *, uint32_t *);
    int (*get_demo_add_info)(void *, void *, void *, void *);
    int (*demo_add_create)(void *, void *, uint32_t, uint32_t, uint32_t, uint64_t, uint64_t,
                           uint64_t, uint64_t, uint64_t, void *, uint64_t, void *, uint64_t,
                           void *, uint64_t);
    int (*add_dequant_add)(void *, void *, uint32_t, void *, void *, void *, void *, void *,
                           void **, void *);
    int (*update_dequant_add)(void *, void *, void *, void *, void *);
    int (*add_quant)(void *, void *, uint32_t, void *, void *, void *, void *);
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

static float env_float(const char *k, float dflt) {
    const char *s = getenv(k);
    if (!s || !*s) return dflt;
    return (float)atof(s);
}
static int env_int(const char *k, int dflt) {
    const char *s = getenv(k);
    return s && *s ? atoi(s) : dflt;
}

static void load_libs() {
    const char *pnumd = getenv("XNUMD_LIB");
    if (!pnumd) pnumd = "/vendor/lib64/libxnumd.so";
    const char *pxnnl = getenv("XNNL_LIB");
    if (!pxnnl) pxnnl = "/vendor/lib64/libxnnl.so";
    g_hnumd = dlopen(pnumd, RTLD_NOW | RTLD_GLOBAL);
    if (!g_hnumd) {
        fprintf(stderr, "dlopen %s: %s\n", pnumd, dlerror());
        exit(2);
    }
    g_hxnnl = dlopen(pxnnl, RTLD_NOW | RTLD_GLOBAL);
    if (!g_hxnnl) {
        fprintf(stderr, "dlopen %s: %s\n", pxnnl, dlerror());
        exit(2);
    }
}

static void bind_api() {
    A = (api_t *)calloc(1, sizeof(api_t));
    need(g_hnumd, A->device_get, "midaDeviceGet");
    need(g_hnumd, A->device_release, "midaDeviceRelease");
    need(g_hnumd, A->mem_alloc, "midaMemoryAlloc");
    need(g_hnumd, A->mem_free, "midaMemoryFree");
    need(g_hnumd, A->mem_ptr, "midaMemoryGetPtr");
    A->mem_fd = reinterpret_cast<int (*)(void *)>(dlsym(g_hnumd, "midaMemoryGetFd"));
    A->mem_va = reinterpret_cast<uint64_t (*)(void *)>(dlsym(g_hnumd, "midaMemoryGetDeviceVa"));
    A->mem_cache_start =
        reinterpret_cast<int (*)(void *)>(dlsym(g_hnumd, "midaMemoryCacheStart"));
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
    need(g_hxnnl, A->set_box, "xnnlSetTensorDescriptorBoxInfo");
    need(g_hxnnl, A->create_kernel_info, "xnnlCreateKernelInfo");
    need(g_hxnnl, A->destroy_kernel_info, "xnnlDestroyKernelInfo");
    need(g_hxnnl, A->get_kernel_info, "xnnlGetKernelInfo");
    need(g_hxnnl, A->get_demo_add_info, "xnnlGetDemoAddKernelInfo");
    need(g_hxnnl, A->demo_add_create, "xnnlDemoAddCreateKernel");
    A->add_dequant_add = reinterpret_cast<decltype(A->add_dequant_add)>(
        dlsym(g_hxnnl, "xnnlAddDequantAddKernelNode"));
    A->add_quant = reinterpret_cast<decltype(A->add_quant)>(
        dlsym(g_hxnnl, "xnnlAddQuantKernelNode"));
    A->update_dequant_add = reinterpret_cast<decltype(A->update_dequant_add)>(
        dlsym(g_hxnnl, "xnnlUpdateDequantAddKernelNode"));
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
    int flag = env_int("KN_MEM_FLAG", 5);
    int rc = A->mem_alloc(&b->mem, dev, want, (uint32_t)flag, 0, name);
    if (rc != 0 || !b->mem) {
        fprintf(stderr, "midaMemoryAlloc(%s,%llu) -> %d\n", name, (unsigned long long)want, rc);
        return -1;
    }
    // Clean dirty cache lines left by the dmabuf allocator (lead fix).
    if (A->mem_cache_start) A->mem_cache_start(b->mem);
    if (A->mem_cache_end) A->mem_cache_end(b->mem);
    b->cpu = A->mem_ptr(b->mem);
    b->va = A->mem_va ? A->mem_va(b->mem) : 0;
    b->bytes = bytes;
    printf("alloc %-8s bytes=%llu cpu=%p va=0x%llx fd=%d\n", name, (unsigned long long)bytes,
           b->cpu, (unsigned long long)b->va, A->mem_fd ? A->mem_fd(b->mem) : -1);
    if (!b->cpu || b->va == 0) {
        fprintf(stderr, "alloc %s: bad cpu/va\n", name);
        return -1;
    }
    return 0;
}

struct rt_t {
    void *dev = nullptr;
    void *xh = nullptr;
    void *stream = nullptr;
    void *sub = nullptr;
};

static int rt_init(rt_t *r) {
    midaDeviceConfig dcfg;
    memset(&dcfg, 0, sizeof dcfg);
    int rc = A->device_get(&r->dev, 0, &dcfg);
    printf("midaDeviceGet -> %d dev=%p\n", rc, r->dev);
    if (rc || !r->dev) return 3;
    rc = A->xcreate(&r->xh, r->dev);
    printf("xnnlCreate -> %d handle=%p\n", rc, r->xh);
    if (rc || !r->xh) return 3;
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

static int rt_launch(rt_t *r, void **exec_out) {
    midaSubgraphExecParams ep;
    memset(&ep, 0, sizeof ep);
    void *exec = nullptr;
    int rc = A->sub_instantiate(&exec, r->sub, &ep);
    printf("midaSubgraphInstantiate -> %d exec=%p\n", rc, exec);
    if (rc || !exec) return 7;
    midaLaunchConfig lc;
    memset(&lc, 0, sizeof lc);
    lc.cu_num = 1;
    lc.performance_level = 0;
    lc.ddr_ratio = 1.0f;
    lc.fw_timeout = 10000;
    lc.name = "xnnl_kn_add_probe";
    rc = A->stream_launch(exec, &lc, r->stream);
    int rc2 = rc == 0 ? A->stream_sync(r->stream) : rc;
    printf("launch=%d sync=%d\n", rc, rc2);
    if (exec_out) *exec_out = exec;
    return (rc == 0 && rc2 == 0) ? 0 : 8;
}

static void set_log() {
    const char *le = getenv("KN_LOG");
    if (!le) return;
    int lv = atoi(le);
    int (*getll)() = (int (*)())dlsym(g_hxnnl, "_ZN10XNNLLogger13get_log_levelEv");
    void (*setll)(int) =
        (void (*)(int))dlsym(g_hxnnl, "_ZN10XNNLLogger13set_log_levelE12XNNLLogLevel");
    int before = getll ? getll() : -1;
    if (setll) setll(lv);
    printf("xnnl log level: before=%d set=%d after=%d\n", before, lv, getll ? getll() : -1);
}

// ---- mode: info -------------------------------------------------------------
static int mode_info() {
    rt_t r;
    if (rt_init(&r)) return 3;
    int R = env_int("KN_ROWS", 1);
    int memloc = env_int("KN_MEMLOC", 0);
    int usebox = env_int("KN_BOX", 0);
    void *a = nullptr, *b = nullptr, *c = nullptr;
    A->create_desc(&a);
    A->create_desc(&b);
    A->create_desc(&c);
    int dims[4] = {1, 1, R, 512};
    A->set_desc(a, dims, 4, XNNL_TENSOR_NHWC, XNNL_DATA_FLOAT, memloc, std::string("a"));
    A->set_desc(b, dims, 4, XNNL_TENSOR_NHWC, XNNL_DATA_FLOAT, memloc, std::string("b"));
    A->set_desc(c, dims, 4, XNNL_TENSOR_NHWC, XNNL_DATA_FLOAT, memloc, std::string("c"));
    if (usebox) {
        int bd[4] = {1, 1, R, 512}, bs[4] = {0, 0, 0, 0};
        printf("set_box a -> %d\n", A->set_box(a, bd, bs));
        printf("set_box b -> %d\n", A->set_box(b, bd, bs));
        printf("set_box c -> %d\n", A->set_box(c, bd, bs));
    }

    void *ki = nullptr;
    int rc = A->create_kernel_info(&ki);
    printf("xnnlCreateKernelInfo -> %d ki=%p\n", rc, ki);
    void *dummy = nullptr;
    rc = A->create_kernel_info(&dummy);
    int rc_second = A->create_kernel_info(&dummy);
    printf("xnnlCreateKernelInfo(2nd on same out) -> %d dummy=%p\n", rc_second, dummy);
    if (!ki) return 4;

    rc = A->get_demo_add_info(ki, a, b, c);
    printf("xnnlGetDemoAddKernelInfo(ki,a,b,c) -> %d\n", rc);
    uint32_t dimNb = 0, traversal = 0;
    uint64_t tile = 0, bind = 0, smem = 0;
    struct { uint64_t a; uint32_t b; uint32_t pad; } g = {0, 0, 0}, t = {0, 0, 0};
    rc = A->get_kernel_info(ki, &dimNb, &tile, &bind, &g, &t, &smem, &traversal);
    printf("xnnlGetKernelInfo -> %d dimNb=%u tile=%p bind=%p grid={%llu,%u} tb={%llu,%u} "
           "smem=%llu traversal=%u\n",
           rc, dimNb, (void *)tile, (void *)bind, (unsigned long long)g.a, g.b,
           (unsigned long long)t.a, t.b, (unsigned long long)smem, traversal);
    if (tile) {
        uint32_t v[4];
        memcpy(v, (void *)tile, 16);
        printf("  tileSize={%u,%u,%u,%u}\n", v[0], v[1], v[2], v[3]);
    }
    if (bind) {
        int32_t v[4];
        memcpy(v, (void *)bind, 16);
        printf("  bindDim={%d,%d,%d,%d}\n", v[0], v[1], v[2], v[3]);
    }
    rc = A->destroy_kernel_info(ki);
    printf("xnnlDestroyKernelInfo -> %d\n", rc);
    return 0;
}

// ---- mode: demo (DemoAddKernel float32) -------------------------------------
static int mode_demo() {
    rt_t r;
    if (rt_init(&r)) return 3;
    int R = env_int("KN_ROWS", 1);
    int W = env_int("KN_COLS", 512);
    int memloc = env_int("KN_MEMLOC", 0);
    int usebox = env_int("KN_BOX", 0);
    int layout = env_int("KN_LAYOUT", XNNL_TENSOR_NHWC);
    size_t n = (size_t)R * W;
    size_t bytes = n * 4;
    std::vector<float> av(n), bv(n), ref(n), got(n);
    for (size_t i = 0; i < n; i++) {
        av[i] = (float)((int)(i % 97) - 48) * 0.25f;
        bv[i] = (float)((int)(i % 53) - 26) * 0.5f + 0.125f;
        ref[i] = av[i] + bv[i];
    }
    buf_t ba, bb, bc;
    if (buf_alloc(r.dev, &ba, bytes, "a")) return 4;
    if (buf_alloc(r.dev, &bb, bytes, "b")) return 4;
    if (buf_alloc(r.dev, &bc, bytes, "c")) return 4;
    auto upload = [&](buf_t &b, const void *src) {
        if (A->mem_cache_start) A->mem_cache_start(b.mem);
        memcpy(b.cpu, src, bytes);
        if (A->mem_cache_end) A->mem_cache_end(b.mem);
    };
    upload(ba, av.data());
    upload(bb, bv.data());
    std::vector<uint8_t> zero(bytes, 0);
    upload(bc, zero.data());

    void *da = nullptr, *db = nullptr, *dc = nullptr;
    A->create_desc(&da);
    A->create_desc(&db);
    A->create_desc(&dc);
    int dims[4] = {1, 1, R, W};
    A->set_desc(da, dims, 4, layout, XNNL_DATA_FLOAT, memloc, std::string("a"));
    A->set_desc(db, dims, 4, layout, XNNL_DATA_FLOAT, memloc, std::string("b"));
    A->set_desc(dc, dims, 4, layout, XNNL_DATA_FLOAT, memloc, std::string("c"));
    if (usebox) {
        int bd[4] = {1, 1, R, W}, bs[4] = {0, 0, 0, 0};
        printf("set_box a/b/c -> %d/%d/%d\n", A->set_box(da, bd, bs), A->set_box(db, bd, bs),
               A->set_box(dc, bd, bs));
    }
    int dimNb = env_int("KN_DIMNB", 4);
    uint64_t x5 = env_int("KN_DISP0", R) | ((uint64_t)env_int("KN_DISP1", 1) << 32);
    uint64_t x6 = (uint64_t)env_int("KN_DISP2", 1);
    uint64_t s0 = env_int("KN_BASE0", 0) | ((uint64_t)env_int("KN_BASE1", 0) << 32);
    uint64_t s1 = (uint64_t)env_int("KN_BASE2", 0);
    uint64_t x7 = env_int("KN_X7", 0);
    int w2 = env_int("KN_W2", 0), w3 = env_int("KN_W3", 0), w4 = env_int("KN_W4", 0);
    printf("demo: R=%d W=%d memloc=%d box=%d layout=%d dimNb=%d w2/3/4=%d/%d/%d "
           "disp={%llu,%llu,%llu} base={%llu,%llu,%llu}\n",
           R, W, memloc, usebox, layout, dimNb, w2, w3, w4, (unsigned long long)(uint32_t)x5,
           (unsigned long long)(uint32_t)(x5 >> 32), (unsigned long long)(uint32_t)x6,
           (unsigned long long)(uint32_t)s0, (unsigned long long)(uint32_t)(s0 >> 32),
           (unsigned long long)(uint32_t)s1);
    (void)dimNb;
    int rc = A->demo_add_create(r.xh, r.sub, (uint32_t)w2, (uint32_t)w3, (uint32_t)w4, x5, x6,
                                x7, s0, s1, da, (uint64_t)ba.va, db, (uint64_t)bb.va, dc,
                                (uint64_t)bc.va);
    printf("xnnlDemoAddCreateKernel -> %d\n", rc);
    if (rc != 0) return 6;
    void *exec = nullptr;
    rc = rt_launch(&r, &exec);
    if (rc != 0) return rc;

    if (A->mem_cache_start) A->mem_cache_start(bc.mem);
    memcpy(got.data(), bc.cpu, bytes);
    if (A->mem_cache_end) A->mem_cache_end(bc.mem);
    int bad = 0, maxulp = 0;
    double maxd = 0;
    for (size_t i = 0; i < n; i++) {
        float g = got[i], e = ref[i];
        uint32_t ug, ue;
        memcpy(&ug, &g, 4);
        memcpy(&ue, &e, 4);
        int ulp = (int)((ug > ue) ? (ug - ue) : (ue - ug));
        if (g != e) {
            bad++;
            if (ulp > maxulp) maxulp = ulp;
            double d = fabs((double)g - (double)e);
            if (d > maxd) maxd = d;
        }
    }
    printf("compare vs cpu a+b: mismatches=%d/%zu maxulp=%d maxabs=%.6g\n", bad, n, maxulp, maxd);
    printf("got[0..5]:"); for (size_t i = 0; i < 6 && i < n; i++) printf(" %.4f", got[i]);
    printf("\nref[0..5]:"); for (size_t i = 0; i < 6 && i < n; i++) printf(" %.4f", ref[i]);
    printf("\n");
    return bad ? 9 : 0;
}

// ---- mode: dequant (xnnlAddDequantAddKernelNode) ----------------------------
// KnTensor: internal xnnl kernel-node tensor box (+0 shape[6], +0x18 box_start[6],
// +0x30 box_dim[6], +0x48 rank, +0x50 data VA, +0x58 layout, +0x5c dtype,
// +0x60 location, +0x64 hasQuant/flags, +0x70 scale, +0x78 scaleDtype,
// +0x80 zp, +0x88 zpDtype; matches dequant_add planner + o3_tensor_box).
struct KnTensor {
    int32_t shape[6];        // +0x00
    int32_t box_start[6];    // +0x18
    int32_t box_dim[6];      // +0x30
    int32_t rank;            // +0x48
    int32_t pad0;            // +0x4c
    uint64_t data;           // +0x50
    int32_t layout;          // +0x58
    int32_t dtype;           // +0x5c
    int32_t location;        // +0x60
    uint8_t hasQuant;        // +0x64
    uint8_t pad1[3];         // +0x65
    int32_t pad2;            // +0x68
    int32_t pad3;            // +0x6c
    void *scale;             // +0x70
    int32_t scaleDtype;      // +0x78
    int32_t pad4;            // +0x7c
    void *zp;                // +0x80
    int32_t zpDtype;         // +0x88
    int32_t pad5;            // +0x8c
    int32_t groupwise_cnt;   // +0x90
    int32_t pad6;            // +0x94
};
static_assert(sizeof(KnTensor) == 0x98, "KnTensor size");

static void dump_t(const char *tag, const KnTensor &t) {
    printf("%s: shape={%d,%d,%d,%d} box={%d,%d,%d,%d} rank=%d dim=%d data=%p layout=%d "
           "dtype=%d loc=%d hasQuant=%u scale=%p sd=%d zp=%p zd=%d\n",
           tag, t.shape[0], t.shape[1], t.shape[2], t.shape[3],
           t.box_dim[0], t.box_dim[1], t.box_dim[2], t.box_dim[3], t.rank, t.pad0,
           (void *)t.data, t.layout, t.dtype, t.location, t.hasQuant, t.scale,
           t.scaleDtype, t.zp, t.zpDtype);
}

static int mode_dequant() {
    rt_t r;
    if (rt_init(&r)) return 3;
    int R = env_int("KN_ROWS", 1);
    int W = env_int("KN_COLS", 512);
    int in_kind = env_int("KN_IN_KIND", 1);    // 0=i8, 1=f16, 2=f32
    int aux_kind = env_int("KN_AUX_KIND", 1);  // scale/bias: 0=f32, 1=f16, 2=i8
    int res_kind = env_int("KN_RES_KIND", 1);  // -1=none, 0=f32, 1=f16, 2=i8
    int out_dtype = env_int("KN_OUT_DTYPE", 0); // 0=FLOAT, 1=HALF, 4=INT8
    int out_q = env_int("KN_OUT_Q", 0);
    int sd = env_int("KN_OUT_SD", 0);
    int zd = env_int("KN_OUT_ZD", 4);
    size_t n = (size_t)R * W;

    buf_t bin, bscale, bbias, bres, bout;
    if (buf_alloc(r.dev, &bin, n * 4 + 64, "in")) return 4;
    if (buf_alloc(r.dev, &bscale, W * 4 + 64, "scale")) return 4;
    if (buf_alloc(r.dev, &bbias, W * 4 + 64, "bias")) return 4;
    if (res_kind >= 0 && buf_alloc(r.dev, &bres, n * 4 + 64, "res")) return 4;
    if (buf_alloc(r.dev, &bout, n * 4 + 64, "out")) return 4;

    std::vector<int> iv(n);
    std::vector<float> fv(n), rv(n);
    for (size_t i = 0; i < n; i++) {
        iv[i] = (int)(i % 41) - 20;
        fv[i] = (float)iv[i];
        rv[i] = (float)((int)(i % 17) - 8) * 0.125f;
    }
    auto up = [&](buf_t &b, const void *src, size_t sz) {
        if (A->mem_cache_start) A->mem_cache_start(b.mem);
        memcpy(b.cpu, src, sz);
        if (A->mem_cache_end) A->mem_cache_end(b.mem);
    };
    auto fill_vec = [&](buf_t &b, const std::vector<float> &src, int kind, size_t cnt) {
        std::vector<uint8_t> buf(b.bytes, 0);
        if (kind == 0) {
            for (size_t i = 0; i < cnt; i++) { float f = src[i]; memcpy(&buf[i*4], &f, 4); }
        } else if (kind == 1) {
            for (size_t i = 0; i < cnt; i++) {
                uint16_t h; __fp16 hv = (__fp16)src[i]; memcpy(&h, &hv, 2); memcpy(&buf[i*2], &h, 2);
            }
        } else {
            for (size_t i = 0; i < cnt; i++) { int8_t v = (int8_t)src[i]; buf[i] = (uint8_t)v; }
        }
        up(b, buf.data(), buf.size());
    };
    if (in_kind == 0) {
        std::vector<uint8_t> buf(bin.bytes, 0);
        for (size_t i = 0; i < n; i++) buf[i] = (uint8_t)(int8_t)iv[i];
        up(bin, buf.data(), buf.size());
    } else if (in_kind == 1) {
        fill_vec(bin, fv, 1, n);
    } else {
        fill_vec(bin, fv, 0, n);
    }
    std::vector<float> sv(W, 0.5f), bv(W, 0.25f);
    fill_vec(bscale, sv, aux_kind, W);
    fill_vec(bbias, bv, aux_kind, W);
    if (res_kind >= 0) fill_vec(bres, rv, res_kind, n);
    {
        std::vector<uint8_t> buf(bout.bytes, 0x55);
        up(bout, buf.data(), buf.size());
    }

    KnTensor tin{}, tsc{}, tbi{}, tre{}, tout{};
    auto init4 = [&](KnTensor &t, void *va, int rows, int cols, int dtype) {
        memset(&t, 0, sizeof t);
        int d[4] = {1, 1, rows, cols};
        for (int i = 0; i < 4; i++) { t.shape[i] = d[i]; t.box_dim[i] = d[i]; t.box_start[i] = 0; }
        t.rank = 4;
        t.data = (uint64_t)va;
        t.layout = XNNL_TENSOR_NHWC;
        t.dtype = dtype;
        t.location = XNNL_MEM_DDR;
    };
    init4(tin, (void *)bin.va, R, W, in_kind == 0 ? XNNL_DATA_INT8 : (in_kind == 1 ? XNNL_DATA_HALF : XNNL_DATA_FLOAT));
    init4(tsc, (void *)bscale.va, 1, W, aux_kind == 0 ? XNNL_DATA_FLOAT : XNNL_DATA_HALF);
    init4(tbi, (void *)bbias.va, 1, W, aux_kind == 0 ? XNNL_DATA_FLOAT : XNNL_DATA_HALF);
    init4(tre, (void *)bres.va, R, W, res_kind == 0 ? XNNL_DATA_FLOAT : (res_kind == 1 ? XNNL_DATA_HALF : XNNL_DATA_INT8));
    init4(tout, (void *)bout.va, R, W, out_dtype);
    tout.hasQuant = (uint8_t)out_q;
    tout.scale = out_q ? (void *)bscale.va : nullptr;
    tout.scaleDtype = sd;
    tout.zp = out_q ? (void *)bbias.va : nullptr;
    tout.zpDtype = zd;
    dump_t("in ", tin); dump_t("scl", tsc); dump_t("bia", tbi); dump_t("res", tre);
    dump_t("out", tout);

    void *node = nullptr;
    int w2 = env_int("KN_W2", 0);
    std::vector<uint8_t> para(0x400, 0);
    void *para_ptr = env_int("KN_PARA", 0) ? (void *)para.data() : nullptr;
    int rc = A->add_dequant_add(r.sub, r.xh, (uint32_t)w2, &tin, &tsc, &tbi,
                                res_kind < 0 ? nullptr : &tre, &tout,
                                env_int("KN_NONULL", 0) ? &node : nullptr, para_ptr);
    printf("xnnlAddDequantAddKernelNode(in=%d aux=%d res=%d out_dtype=%d out_q=%d para=%p) -> %d node=%p\n",
           in_kind, aux_kind, res_kind, out_dtype, out_q, para_ptr, rc, node);
    if (para_ptr) {
        uint64_t *q = (uint64_t *)para.data();
        for (int o = 0x170; o <= 0x200; o += 8)
            printf("  para+%03x = %016llx\n", o, (unsigned long long)q[o / 8]);
        void **v0 = (void **)(para.data() + 0x178);
        for (int o = 0x38; o < 0x178; o += 0x40) {
            printf("  tma@%02x:", o);
            for (int k = 0; k < 0x40; k++) printf(" %02x", para[o + k]);
            printf("\n");
        }
        printf("  vec: begin=%p end=%p cap=%p\n", v0[0], v0[1], v0[2]);
        if (v0[0] && v0[1] > v0[0] && ((uint8_t *)v0[1] - (uint8_t *)v0[0]) <= 0x200) {
            uint64_t *a = (uint64_t *)v0[0];
            size_t nq = ((uint8_t *)v0[1] - (uint8_t *)v0[0]) / 8;
            printf("  args(%zu qwords):", nq);
            for (size_t i = 0; i < nq && i < 48; i++) printf(" %llx", (unsigned long long)a[i]);
            printf("\n");
        }
    }
    if (rc != 0) return 6;
    if (env_int("KN_UPDATE", 0)) {
        if (!A->update_dequant_add) {
            printf("xnnlUpdateDequantAddKernelNode: missing symbol\n");
        } else if (!para_ptr || !node) {
            printf("xnnlUpdateDequantAddKernelNode: need KN_PARA=1 and KN_NONULL=1\n");
        } else {
            int urc = A->update_dequant_add(node, para_ptr, r.xh, (void *)bscale.va,
                                            (void *)bbias.va);
            printf("xnnlUpdateDequantAddKernelNode(%p,%p,handle,scale=%p,zp=%p) -> %d\n",
                   node, para_ptr, (void *)bscale.va, (void *)bbias.va, urc);
        }
    }
    void *exec = nullptr;
    rc = rt_launch(&r, &exec);
    if (rc != 0) return rc;
    if (A->mem_cache_start) A->mem_cache_start(bout.mem);
    std::vector<uint8_t> ob(n * 4 + 64);
    memcpy(ob.data(), bout.cpu, ob.size());
    if (A->mem_cache_end) A->mem_cache_end(bout.mem);
    if (A->mem_cache_start) A->mem_cache_start(bin.mem);
    uint8_t *ib=(uint8_t*)bin.cpu; printf("post-run in[0..7]: %02x %02x %02x %02x %02x %02x %02x %02x\n", ib[0],ib[1],ib[2],ib[3],ib[4],ib[5],ib[6],ib[7]);
    if (A->mem_cache_end) A->mem_cache_end(bin.mem);
    printf("raw out bytes[0..31]:");
    for (int i = 0; i < 32; i++) printf(" %02x", ob[i]);
    printf("\n");
    {
        size_t chg = 0, first = (size_t)-1;
        for (size_t i = 0; i < ob.size(); i++) if (ob[i] != 0x55) { chg++; if (first == (size_t)-1) first = i; }
        printf("out changed bytes=%zu first=%zd\n", chg, (ssize_t)first);
    }
    printf("as f32:"); for (int i = 0; i < 6; i++) { float f; memcpy(&f, &ob[i*4], 4); printf(" %.5g", f); }
    printf("\nas f16:"); for (int i = 0; i < 8; i++) { uint16_t h; memcpy(&h, &ob[i*2], 2); __fp16 v; memcpy(&v, &h, 2); printf(" %.5g", (double)(float)v); }
    printf("\nas i8 :"); for (int i = 0; i < 16; i++) printf(" %d", (int)(int8_t)ob[i]);
    printf("\n");
    return (ob[0] == 0x55 && ob[1] == 0x55) ? 9 : 0;
}



// ---- mode: quant (xnnlAddQuantKernelNode) -----------------------------------
static int mode_quant() {
    rt_t r;
    if (rt_init(&r)) return 3;
    int R = env_int("KN_ROWS", 1);
    int W = env_int("KN_COLS", 1024);
    int in_dt = env_int("KN_IN_DT", 1);   // 0=FLOAT,1=HALF
    int out_dt = env_int("KN_OUT_DT", 4); // 4=INT8
    int sd = env_int("KN_OUT_SD", 1);     // scaleDtype: 0=FLOAT,1=HALF
    int zd = env_int("KN_OUT_ZD", 4);     // zpDtype
    int has_scale = env_int("KN_SCALE", 1);
    int has_zp = env_int("KN_ZP", 1);
    size_t n = (size_t)R * W;
    buf_t bin, bscale, bzp, bout;
    if (buf_alloc(r.dev, &bin, n * 4 + 128, "in")) return 4;
    if (buf_alloc(r.dev, &bscale, W * 4 + 128, "scale")) return 4;
    if (buf_alloc(r.dev, &bzp, W * 4 + 128, "zp")) return 4;
    if (buf_alloc(r.dev, &bout, n * 4 + 128, "out")) return 4;
    std::vector<uint8_t> tmp;
    tmp.assign(bin.bytes, 0);
    if (in_dt == 1) {
        __fp16 *h = (__fp16 *)tmp.data();
        for (size_t i = 0; i < n; i++) h[i] = (__fp16)(0.5f * ((float)((int)(i % 17) - 8)));
    } else {
        float *f = (float *)tmp.data();
        for (size_t i = 0; i < n; i++) f[i] = 0.5f * ((float)((int)(i % 17) - 8));
    }
    auto up = [&](buf_t &b, const void *src, size_t sz) {
        if (A->mem_cache_start) A->mem_cache_start(b.mem);
        memcpy(b.cpu, src, sz);
        if (A->mem_cache_end) A->mem_cache_end(b.mem);
    };
    up(bin, tmp.data(), tmp.size());
    std::vector<uint8_t> sc(bscale.bytes, 0), zp(bzp.bytes, 0);
    if (sd == 1) { __fp16 *h = (__fp16 *)sc.data(); for (int i = 0; i < W; i++) h[i] = (__fp16)0.5f; }
    else { float *f = (float *)sc.data(); for (int i = 0; i < W; i++) f[i] = 0.5f; }
    for (int i = 0; i < W; i++) ((int8_t *)zp.data())[i] = 0;
    up(bscale, sc.data(), sc.size());
    up(bzp, zp.data(), zp.size());
    std::vector<uint8_t> ob(bout.bytes, 0x55);
    up(bout, ob.data(), ob.size());

    KnTensor tin{}, tout{};
    auto init4 = [&](KnTensor &t, void *va, int rows, int cols, int dtype) {
        memset(&t, 0, sizeof t);
        int d[4] = {1, 1, rows, cols};
        for (int i = 0; i < 4; i++) { t.shape[i] = d[i]; t.box_dim[i] = d[i]; t.box_start[i] = 0; }
        t.rank = 4;
        t.data = (uint64_t)va;
        t.layout = XNNL_TENSOR_NHWC;
        t.dtype = dtype;
        t.location = env_int("KN_LOC", 1);
    };
    init4(tin, (void *)bin.va, R, W, in_dt == 1 ? XNNL_DATA_HALF : XNNL_DATA_FLOAT);
    init4(tout, (void *)bout.va, R, W, out_dt);
    tout.hasQuant = 1;
    tout.scale = has_scale ? (void *)bscale.va : nullptr;
    tout.scaleDtype = sd;
    tout.zp = has_zp ? (void *)bzp.va : nullptr;
    tout.zpDtype = zd;
    dump_t("in ", tin);
    dump_t("out", tout);

    std::vector<uint8_t> para(0x400, 0);
    void *para_ptr = env_int("KN_PARA", 0) ? (void *)para.data() : nullptr;
    void *node = nullptr;
    int w2 = env_int("KN_W2", 0);
    int rc = A->add_quant(r.sub, r.xh, (uint32_t)w2, &tin, &tout, nullptr, para_ptr);
    printf("xnnlAddQuantKernelNode(in_dt=%d out_dt=%d sd=%d zd=%d w2=%d para=%p) -> %d node=%p\n",
           in_dt, out_dt, sd, zd, w2, para_ptr, rc, node);
    if (para_ptr) {
        uint64_t *q = (uint64_t *)para.data();
        for (int off = 0; off < 0x1e0; off += 8)
            printf("  para+%03x = %016llx\n", off, (unsigned long long)q[off / 8]);
    }
    if (rc != 0) return 6;
    void *exec = nullptr;
    rc = rt_launch(&r, &exec);
    if (rc != 0) return rc;
    if (A->mem_cache_start) A->mem_cache_start(bout.mem);
    memcpy(ob.data(), bout.cpu, ob.size());
    if (A->mem_cache_end) A->mem_cache_end(bout.mem);
    size_t chg = 0;
    for (size_t i = 0; i < ob.size(); i++) if (ob[i] != 0x55) chg++;
    printf("out changed bytes=%zu\n", chg);
    printf("out bytes[0..31]:");
    for (int i = 0; i < 32; i++) printf(" %02x", ob[i]);
    printf("\n");
    return (chg == 0) ? 9 : 0;
}

struct xparam { void *data; uint32_t size; uint32_t type; };
struct xnode {
    uint32_t dispatchDim[3], thdblkDim[3], baseThdblkId[3], gridDim[3];
    uint32_t sharedMemBytes, reserved34;
    void *func;
    xparam *params;
    uint32_t subGridId, gridId, interleave, traversal;
};

static void raw_p16(uint8_t *p, uint32_t v) { p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); }
static void raw_p24(uint8_t *p, uint32_t v) { p[0]=(uint8_t)v; p[1]=(uint8_t)(v>>8); p[2]=(uint8_t)(v>>16); }
static void raw_tma(uint64_t va, uint32_t fmt, const uint32_t p1[3], const uint32_t p2[4],
                    const uint32_t p3[4], uint16_t gid, int tflags, uint8_t out64[64]) {
    memset(out64, 0, 64);
    uint32_t w0 = (fmt & 7u) | (3u << 3) | (((uint32_t)gid & 0xffffu) << 5) | (1u << 26);
    if (tflags & 1) w0 |= 0x00400000u;
    out64[0] = (uint8_t)w0; out64[1] = (uint8_t)(w0 >> 8);
    out64[2] = (uint8_t)(w0 >> 16); out64[3] = (uint8_t)(w0 >> 24);
    raw_p16(out64 + 8, p1[0]); raw_p16(out64 + 10, p1[1]); raw_p16(out64 + 12, p1[2]);
    raw_p16(out64 + 14, p2[0]); raw_p16(out64 + 16, p2[1]); raw_p16(out64 + 18, p2[2]);
    out64[20] = (uint8_t)(p2[3] & 0xff);
    uint64_t v = va & 0xffffffffffULL;
    raw_p24(out64 + 21, (uint32_t)(v & 0xffffffu));
    raw_p16(out64 + 24, (uint32_t)((v >> 24) & 0xffffu));
    raw_p16(out64 + 26, p3[0]); raw_p16(out64 + 28, p3[1]); raw_p16(out64 + 30, p3[2]);
    out64[32] = (uint8_t)(p3[3] & 0xff); out64[33] = (uint8_t)(p3[3] & 0xff);
    raw_p16(out64 + 34, p3[0]); raw_p16(out64 + 36, p3[1]); raw_p16(out64 + 38, p3[2]);
}

static float raw_pat_val(int kind, size_t i, int cols) {
    // deterministic, varied but exactly representable pattern
    if (kind == 0) return 0.25f * (float)((int)(i % 33) - 16);
    if (kind == 1) return 1.0f + 0.25f * (float)((int)(i % 5));
    if (kind == 2) return -0.5f + 0.125f * (float)((int)(i % 7));
    return 0.5f * (float)((int)(i % 19) - 9);
}
static void raw_fill(buf_t &b, uint32_t fmt, int kind, size_t n_elems, int cols, int pat) {
    if (fmt == 3) {
        float *f = (float *)b.cpu;
        size_t n = b.bytes / 4;
        for (size_t i = 0; i < n; i++) {
            float v;
            if (pat) v = (i < n_elems) ? raw_pat_val(kind, i, cols) : 0.0f;
            else v = kind == 0 ? (float)(i + 1) : kind == 1 ? 2.0f : kind == 2 ? 0.5f : -3.0f;
            f[i] = v;
        }
    } else if (fmt == 2) {
        __fp16 *h = (__fp16 *)b.cpu;
        size_t n = b.bytes / 2;
        for (size_t i = 0; i < n; i++) {
            float v;
            if (pat) v = (i < n_elems) ? raw_pat_val(kind, i, cols) : 0.0f;
            else v = kind == 0 ? (float)((int)(i % 16) + 1) : kind == 1 ? 2.0f : kind == 2 ? 0.5f : -3.0f;
            h[i] = (__fp16)v;
        }
    } else {
        uint8_t *u = (uint8_t *)b.cpu;
        for (size_t i = 0; i < b.bytes; i++)
            u[i] = (uint8_t)(kind == 0 ? (i & 0x7f) : kind == 1 ? 2 : kind == 2 ? 1 : 0xfd);
    }
}

// ---- mode: rawq (raw Quant_*_Gen kernel-node) ------------------------------
static int mode_rawq() {
    rt_t r;
    if (rt_init(&r)) return 3;
    auto get_data = (int (*)(uint32_t, void **))dlsym(g_hxnnl, "xnnlGetDiscreteElfData");
    auto get_size = (int (*)(uint32_t, uint32_t *))dlsym(g_hxnnl, "xnnlGetDiscreteElfSize");
    auto mod_load = (int (*)(void **, void *, const void *, uint32_t))dlsym(g_hnumd, "midaModuleLoadData");
    auto mod_fn = (int (*)(void **, void *, const char *))dlsym(g_hnumd, "midaModuleGetFunction");
    auto g_create = (int (*)(void **, void *))dlsym(g_hnumd, "midaGraphCreate");
    auto g_add = (int (*)(void **, void *, void **, uint32_t, void *))dlsym(g_hnumd, "midaGraphAddKernelNode");
    auto g_inst = (int (*)(void **, void *))dlsym(g_hnumd, "midaGraphInstantiate");
    auto g_exec_destroy = (int (*)(void *))dlsym(g_hnumd, "midaGraphExecDestroy");
    auto g_destroy = (int (*)(void *))dlsym(g_hnumd, "midaGraphDestroy");
    auto l_async = (int (*)(void *, void *, void *))dlsym(g_hnumd, "midaStreamLaunchGraphAsync");
    auto dsync = (int (*)(void *))dlsym(g_hnumd, "midaDeviceSynchronize");
    if (!get_data || !get_size || !mod_load || !mod_fn || !g_create || !g_add || !g_inst || !l_async) {
        printf("missing raw mida symbols\n"); return 4;
    }
    uint32_t idx = (uint32_t)env_int("RAW_IDX", 43);
    const char *kname = getenv("RAW_NAME");
    if (!kname || !*kname) kname = "Quant_In__half_Scale__half_Outint8_t_Gen";
    void *elf = nullptr; uint32_t esz = 0; uint64_t esz64 = 0;
    int rd1 = get_data(idx, &elf), rd2 = get_size(idx, (uint32_t *)&esz64);
    esz = (uint32_t)esz64;
    printf("elf[%u]: data_rc=%d size_rc=%d size=%u ptr=%p name=%s\n", idx, rd1, rd2, esz, elf, kname);
    if (!elf || !esz) return 5;
    void *elf_copy = aligned_alloc(0x1000, (esz + 0xfff) & ~0xfffu);
    if (!elf_copy) return 5;
    const char *elf_path = getenv("RAW_ELF");
    if (elf_path && *elf_path) {
        FILE *f = fopen(elf_path, "rb");
        if (!f) { printf("open %s failed\n", elf_path); return 5; }
        size_t got = fread(elf_copy, 1, esz, f); fclose(f);
        printf("read ELF file %s -> %zu bytes\n", elf_path, got);
        if (got != esz) return 5;
    } else {
        memcpy(elf_copy, elf, esz);
    }
    printf("elf copy=%p magic=%02x%02x%02x%02x size=%u\n", elf_copy,
           ((uint8_t*)elf_copy)[0], ((uint8_t*)elf_copy)[1], ((uint8_t*)elf_copy)[2], ((uint8_t*)elf_copy)[3], esz);
    void *mod = nullptr;
    int rc = mod_load(&mod, r.dev, elf_copy, esz);
    printf("midaModuleLoadData -> %d mod=%p\n", rc, mod);
    if (rc || !mod) return 5;
    void *fn = nullptr;
    rc = mod_fn(&fn, mod, kname);
    printf("midaModuleGetFunction(%s) -> %d fn=%p\n", kname, rc, fn);
    if (rc || !fn) return 5;

    int W = env_int("RAW_W", 1024), R = env_int("RAW_R", 1);
    int TB = env_int("RAW_TB", 32), G = env_int("RAW_G", 1);
    int inter = env_int("RAW_INTER", 1), trv = env_int("RAW_TRV", 2);
    int tflags = env_int("RAW_TFLAGS", 0);
    uint32_t ifmt = (uint32_t)env_int("RAW_IFMT", 2);  // 2=f16,3=f32
    uint32_t ofmt = (uint32_t)env_int("RAW_OFMT", 1);  // 1=i8/u8,2=i16/u16/f16
    uint32_t sfmt = (uint32_t)env_int("RAW_SFMT", 2);  // 2=f16,3=f32
    int in_dt = env_int("RAW_INDT", 1);  // 0=f32,1=f16
    int sdt = env_int("RAW_SDT", 1);     // 0=f32,1=f16
    uint32_t zpd = (uint32_t)env_int("RAW_ZPD", 4);
    size_t n = (size_t)W * R;
    size_t in_bytes = n * 4 + 4096, out_bytes = n * 4 + 4096, sc_bytes = (size_t)W * 4 + 4096;
    buf_t bi{}, bs{}, bz{}, bo{};
    if (buf_alloc(r.dev, &bi, in_bytes, "raw_in")) return 6;
    if (buf_alloc(r.dev, &bs, sc_bytes, "raw_scale")) return 6;
    if (buf_alloc(r.dev, &bz, sc_bytes, "raw_zp")) return 6;
    if (buf_alloc(r.dev, &bo, out_bytes, "raw_out")) return 6;
    if (A->mem_cache_start) { A->mem_cache_start(bi.mem); A->mem_cache_start(bs.mem); A->mem_cache_start(bz.mem); A->mem_cache_start(bo.mem); }
    memset(bi.cpu, 0, bi.bytes); memset(bs.cpu, 0, bs.bytes); memset(bz.cpu, 0, bz.bytes); memset(bo.cpu, 0x55, bo.bytes);
    int pat = env_int("RAW_PAT", 0);
    // input: pattern in units of 1/8; scale: per-channel varied; zp: per-channel varied
    for (size_t i = 0; i < n; i++) {
        float v;
        if (pat == 0) v = 0.125f * (float)((int)(i % 65) - 32);          // range -4..4
        else if (pat == 1) v = 0.25f * (float)((int)(i % 33) - 16);
        else if (pat == 2) v = 0.0625f * (float)((int)(i % 129) - 64);
        else v = 0.5f * (float)((int)(i % 17) - 8);
        if (in_dt == 1) ((__fp16 *)bi.cpu)[i] = (__fp16)v; else ((float *)bi.cpu)[i] = v;
    }
    float sc0 = env_float("RAW_SCALE", 0.5f), sc1 = env_float("RAW_SCALE1", -1.0f);
    int zp0 = env_int("RAW_ZP", 0), zp1 = env_int("RAW_ZP1", 999);
    if (sc1 < 0) sc1 = sc0;
    if (zp1 == 999) zp1 = zp0;
    for (int i = 0; i < W; i++) {
        float sv = (i == 0) ? sc0 : sc1;
        int zv = (i == 0) ? zp0 : zp1;
        if (sdt == 1) ((__fp16 *)bs.cpu)[i] = (__fp16)sv; else ((float *)bs.cpu)[i] = sv;
        if (zpd == 4) ((int8_t *)bz.cpu)[i] = (int8_t)zv;
        else if (zpd == 5) ((uint8_t *)bz.cpu)[i] = (uint8_t)zv;
        else ((int16_t *)bz.cpu)[i] = (int16_t)zv;
    }
    // put distinctive scale at row>0 col0 when R>1 via RAW_SCALER
    int scale_r1 = env_int("RAW_SCALER", 0);
    if (R > 1 && scale_r1) {
        if (sdt == 1) ((__fp16 *)bs.cpu)[W] = (__fp16)scale_r1; else ((float *)bs.cpu)[W] = (float)scale_r1;
    }
    if (A->mem_cache_end) { A->mem_cache_end(bi.mem); A->mem_cache_end(bs.mem); A->mem_cache_end(bz.mem); A->mem_cache_end(bo.mem); }

    uint8_t tma_in[64], tma_out[64];
    uint32_t pin[3] = {(uint32_t)W, (uint32_t)R, 1};
    uint32_t pin2[4] = {(uint32_t)W, (uint32_t)R, 1, 1};
    raw_tma(bi.va, ifmt, pin, pin2, pin2, 1, tflags, tma_in);
    raw_tma(bo.va, ofmt, pin, pin2, pin2, 2, tflags, tma_out);

    // From shim trace of xnnlAddQuantKernelNode (W=1024,R=1):
    // p00=out desc(fmt1,gid2), p01=in desc(fmt2,gid1), p02=u32(0), p03=u32(R),
    // p04=u32(W), p05=u32(0), p06=u32(1), p07=u64(scaleVA), p08=u64(zpVA).
    uint32_t u0 = (uint32_t)env_int("RAW_U0", 0);
    uint32_t uR = (uint32_t)env_int("RAW_UR", R);
    uint32_t uW = (uint32_t)env_int("RAW_UW", W);
    uint32_t u5 = (uint32_t)env_int("RAW_U5", 0);
    uint32_t u6 = (uint32_t)env_int("RAW_U6", 1);
    uint64_t sc_va = bs.va, zp_va = bz.va;
    xparam kp[9];
    kp[0].data = tma_out; kp[0].size = 64; kp[0].type = 1;
    kp[1].data = tma_in;  kp[1].size = 64; kp[1].type = 1;
    kp[2].data = &u0; kp[2].size = 4; kp[2].type = 0;
    kp[3].data = &uR; kp[3].size = 4; kp[3].type = 0;
    kp[4].data = &uW; kp[4].size = 4; kp[4].type = 0;
    kp[5].data = &u5; kp[5].size = 4; kp[5].type = 0;
    kp[6].data = &u6; kp[6].size = 4; kp[6].type = 0;
    kp[7].data = &sc_va; kp[7].size = 8; kp[7].type = 0;
    kp[8].data = &zp_va; kp[8].size = 8; kp[8].type = 0;

    xnode np; memset(&np, 0, sizeof np);
    np.dispatchDim[0] = (uint32_t)G; np.dispatchDim[1] = 1; np.dispatchDim[2] = 1;
    np.thdblkDim[0] = (uint32_t)TB; np.thdblkDim[1] = 1; np.thdblkDim[2] = 1;
    np.gridDim[0] = (uint32_t)G; np.gridDim[1] = 1; np.gridDim[2] = 1;
    np.sharedMemBytes = (uint32_t)env_int("RAW_SHARED", 0x20000);
    np.func = fn; np.params = kp;
    np.interleave = (uint32_t)inter; np.traversal = (uint32_t)trv;
    printf("rawq cfg: W=%d R=%d TB=%d G=%d tflags=%d inter=%d trv=%d fmt(in,out,s)=%u,%u,%u in_dt=%d sdt=%d zpd=%u scale0=%.6g scale1=%.6g zp0=%d zp1=%d pat=%d\n",
           W, R, TB, G, tflags, inter, trv, ifmt, ofmt, sfmt, in_dt, sdt, zpd, sc0, sc1, zp0, zp1, pat);
    void *graph = nullptr; rc = g_create(&graph, r.dev);
    void *node = nullptr; int rc2 = rc ? rc : g_add(&node, graph, nullptr, 0, &np);
    void *exec = nullptr; int rc3 = rc2 ? rc2 : g_inst(&exec, graph);
    int lrc = -1, src = -1, drc = -1;
    if (!rc3) {
        lrc = l_async(exec, nullptr, r.stream);
        src = A->stream_sync(r.stream);
        drc = dsync ? dsync(r.dev) : 0;
    }
    printf("rc=%d/%d/%d Launch=%d StreamSync=%d DeviceSync=%d\n", rc, rc2, rc3, lrc, src, drc);
    if (A->mem_cache_start) A->mem_cache_start(bo.mem);
    uint8_t *o = (uint8_t *)bo.cpu;
    size_t chg = 0, first = (size_t)-1;
    for (size_t i = 0; i < bo.bytes; i++) if (o[i] != 0x55) { chg++; if (first == (size_t)-1) first = (size_t)i; }
    printf("rawq out changed=%zu first=%zd out32:", chg, (ssize_t)first);
    for (int i = 0; i < 32; i++) printf(" %02x", o[i]);
    printf("\nrawq in  f16[0..15]:");
    for (int i = 0; i < 16; i++) printf(" %.4g", (double)(float)((__fp16 *)bi.cpu)[i]);
    printf("\nrawq out i8[0..31]:");
    for (int i = 0; i < 32; i++) printf(" %d", (int)(int8_t)o[i]);
    printf("\nrawq out i16[0..15]:");
    for (int i = 0; i < 16; i++) printf(" %d", (int)((int16_t *)o)[i]);
    printf("\nrawq out u8[0..31]:");
    for (int i = 0; i < 32; i++) printf(" %u", (unsigned)o[i]);
    printf("\nrawq out u16[0..15]:");
    for (int i = 0; i < 16; i++) printf(" %u", (unsigned)((uint16_t *)o)[i]);
    printf("\n");
    if (g_exec_destroy) g_exec_destroy(exec);
    if (g_destroy) g_destroy(graph);
    return (chg == 0) ? 9 : 0;
}

static int mode_rawdq() {
    rt_t r;
    if (rt_init(&r)) return 3;
    auto get_data = (int (*)(uint32_t, void **))dlsym(g_hxnnl, "xnnlGetDiscreteElfData");
    auto get_size = (int (*)(uint32_t, uint32_t *))dlsym(g_hxnnl, "xnnlGetDiscreteElfSize");
    auto mod_load = (int (*)(void **, void *, const void *, uint32_t))dlsym(g_hnumd, "midaModuleLoadData");
    auto mod_fn = (int (*)(void **, void *, const char *))dlsym(g_hnumd, "midaModuleGetFunction");
    auto g_create = (int (*)(void **, void *))dlsym(g_hnumd, "midaGraphCreate");
    auto g_add = (int (*)(void **, void *, void **, uint32_t, void *))dlsym(g_hnumd, "midaGraphAddKernelNode");
    auto g_inst = (int (*)(void **, void *))dlsym(g_hnumd, "midaGraphInstantiate");
    auto g_exec_destroy = (int (*)(void *))dlsym(g_hnumd, "midaGraphExecDestroy");
    auto g_destroy = (int (*)(void *))dlsym(g_hnumd, "midaGraphDestroy");
    auto l_async = (int (*)(void *, void *, void *))dlsym(g_hnumd, "midaStreamLaunchGraphAsync");
    auto dsync = (int (*)(void *))dlsym(g_hnumd, "midaDeviceSynchronize");
    if (!get_data || !get_size || !mod_load || !mod_fn || !g_create || !g_add || !g_inst || !l_async) {
        printf("missing raw mida symbols\n");
        return 4;
    }
    uint32_t idx = (uint32_t)env_int("RAW_IDX", 23);
    const char *kname = getenv("RAW_NAME");
    if (!kname || !*kname) kname = "DequantAdd";
    void *elf = nullptr;
    uint32_t esz = 0; uint64_t esz64 = 0;
    int rd1 = get_data(idx, &elf), rd2 = get_size(idx, (uint32_t *)&esz64);
    esz = (uint32_t)esz64;
    printf("elf[%u]: data_rc=%d size_rc=%d size=%u ptr=%p\n", idx, rd1, rd2, esz, elf);
    if (!elf || !esz) return 5;
    void *mod = nullptr;
    int rc = mod_load(&mod, r.dev, elf, esz);
    printf("midaModuleLoadData -> %d mod=%p\n", rc, mod);
    if (rc || !mod) return 5;
    void *fn = nullptr;
    rc = mod_fn(&fn, mod, kname);
    printf("midaModuleGetFunction(%s) -> %d fn=%p\n", kname, rc, fn);
    if (rc || !fn) return 5;

    int W = env_int("RAW_W", 512), R = env_int("RAW_R", 1), G = env_int("RAW_G", 1);
    int TB = env_int("RAW_TB", 128), AW = env_int("RAW_AUXW", 512);
    uint32_t ifmt = (uint32_t)env_int("RAW_IFMT", 3), sfmt = (uint32_t)env_int("RAW_SFMT", 3);
    uint32_t bfmt = (uint32_t)env_int("RAW_BFMT", 3), rfmt = (uint32_t)env_int("RAW_RFMT", 2);
    uint32_t ofmt = (uint32_t)env_int("RAW_OFMT", 3);
    int tflags = env_int("RAW_TFLAGS", 1);
    int inter = env_int("RAW_INTER", 1), trv = env_int("RAW_TRV", 1);
    size_t bytes = (size_t)W * R * 4 + 4096;
    buf_t bi{}, bs{}, bb{}, br{}, bo{};
    if (buf_alloc(r.dev, &bi, bytes, "raw_in")) return 6;
    if (buf_alloc(r.dev, &bs, bytes, "raw_scl")) return 6;
    if (buf_alloc(r.dev, &bb, bytes, "raw_bia")) return 6;
    if (buf_alloc(r.dev, &br, bytes, "raw_res")) return 6;
    if (buf_alloc(r.dev, &bo, bytes, "raw_out")) return 6;
    int pat = env_int("RAW_PAT", 0);
    raw_fill(bi, ifmt, 0, (size_t)W * R, W, pat);
    raw_fill(bs, sfmt, 1, (size_t)AW, W, pat);
    raw_fill(bb, bfmt, 2, (size_t)AW, W, pat);
    raw_fill(br, rfmt, 3, (size_t)W * R, W, pat);
    memset(bo.cpu, 0x55, bo.bytes);

    uint8_t tma[5][64];
    uint32_t pin[3] = {(uint32_t)W, (uint32_t)R, 1};
    uint32_t pin2[4] = {(uint32_t)W, (uint32_t)R, 1, 1};
    uint32_t p3[4] = {(uint32_t)W, (uint32_t)R, 1, 1};
    uint32_t paux[3] = {(uint32_t)AW, 1, 1};
    uint32_t paux2[4] = {(uint32_t)AW, 1, 1, 1};
    uint32_t paux3[4] = {(uint32_t)AW, 1, 1, 1};
    raw_tma(bi.va, ifmt, pin, pin2, p3, 0, tflags, tma[0]);
    raw_tma(bs.va, sfmt, paux, paux2, paux3, 1, tflags, tma[1]);
    raw_tma(bb.va, bfmt, paux, paux2, paux3, 2, tflags, tma[2]);
    raw_tma(br.va, rfmt, pin, pin2, p3, 3, tflags, tma[3]);
    raw_tma(bo.va, ofmt, pin, pin2, p3, 4, tflags, tma[4]);

    uint32_t dims[2] = {(uint32_t)W, (uint32_t)R};
    xparam kp[7];
    for (int i = 0; i < 5; i++) { kp[i].data = tma[i]; kp[i].size = 64; kp[i].type = 1; }
    kp[5].data = &dims[0]; kp[5].size = 4; kp[5].type = 0;
    kp[6].data = &dims[1]; kp[6].size = 4; kp[6].type = 0;

    xnode np;
    memset(&np, 0, sizeof np);
    np.dispatchDim[0] = (uint32_t)G; np.dispatchDim[1] = 1; np.dispatchDim[2] = 1;
    np.thdblkDim[0] = (uint32_t)TB; np.thdblkDim[1] = 1; np.thdblkDim[2] = 1;
    np.gridDim[0] = (uint32_t)G; np.gridDim[1] = 1; np.gridDim[2] = 1;
    np.sharedMemBytes = 0x20000;
    np.func = fn;
    np.params = kp;
    np.interleave = (uint32_t)inter;
    np.traversal = (uint32_t)trv;
    printf("raw cfg: W=%d R=%d G=%d TB=%d AW=%d fmt(i,s,b,r,o)=%u,%u,%u,%u,%u tflags=%d inter=%d trv=%d\n",
           W, R, G, TB, AW, ifmt, sfmt, bfmt, rfmt, ofmt, tflags, inter, trv);

    // Flush all buffers (host writes) before launch.
    if (A->mem_cache_end) {
        A->mem_cache_end(bi.mem); A->mem_cache_end(bs.mem); A->mem_cache_end(bb.mem);
        A->mem_cache_end(br.mem); A->mem_cache_end(bo.mem);
    }
    void *graph = nullptr;
    rc = g_create(&graph, r.dev);
    printf("midaGraphCreate -> %d graph=%p\n", rc, graph);
    void *node = nullptr;
    int rc2 = rc ? rc : g_add(&node, graph, nullptr, 0, &np);
    printf("midaGraphAddKernelNode -> %d node=%p\n", rc2, node);
    void *exec = nullptr;
    int rc3 = rc2 ? rc2 : g_inst(&exec, graph);
    printf("midaGraphInstantiate -> %d exec=%p\n", rc3, exec);
    int lrc = -1, src = -1, drc = -1;
    if (!rc3) {
        lrc = l_async(exec, nullptr, r.stream);
        src = A->stream_sync(r.stream);
        drc = dsync ? dsync(r.dev) : 0;
        printf("LaunchGraphAsync=%d StreamSync=%d DeviceSync=%d\n", lrc, src, drc);
    }
    if (A->mem_cache_start) A->mem_cache_start(bo.mem);
    uint8_t *o = (uint8_t *)bo.cpu;
    size_t chg = 0, first = (size_t)-1;
    for (size_t i = 0; i < bo.bytes; i++)
        if (o[i] != 0x55) { chg++; if (first == (size_t)-1) first = i; }
    printf("raw out changed=%zu first=%zd first32:", chg, (ssize_t)first);
    for (int i = 0; i < 32; i++) printf(" %02x", o[i]);
    printf("\nraw out f32:");
    for (int i = 0; i < 8; i++) { float f; memcpy(&f, o + i * 4, 4); printf(" %.6g", f); }
    printf("\nraw in  f32:");
    for (int i = 0; i < 4; i++) { float f; memcpy(&f, (uint8_t *)bi.cpu + i * 4, 4); printf(" %.6g", f); }
    printf("\n");
    if (pat && ifmt == 3 && sfmt == 3 && bfmt == 3 && rfmt == 2 && ofmt == 2) {
        const float *in = (const float *)bi.cpu, *sc = (const float *)bs.cpu, *bi32 = (const float *)bb.cpu;
        const __fp16 *re = (const __fp16 *)br.cpu, *out16 = (const __fp16 *)o;
        size_t n = (size_t)W * R, mis = 0;
        for (size_t i = 0; i < n; i++) {
            int c = (int)(i % W);
            float a = in[i] * sc[c] + bi32[c] + (float)re[i];
            __fp16 e = (__fp16)a;
            uint16_t eb = 0, gb = 0; memcpy(&eb, &e, 2); memcpy(&gb, &out16[i], 2);
            if (eb != gb) {
                if (mis < 12) printf("  MIS[%zu] (r%zu c%d): in=%.6g sc=%.6g bi=%.6g res=%.6g calc=%.6g exp=%04x got=%04x (%.6g)\n",
                    i, i/W, c, in[i], sc[c], bi32[c], (float)re[i], a, eb, gb, (float)out16[i]);
                mis++;
            }
        }
        printf("CPU check f16: n=%zu mismatches=%zu\n", n, mis);
        for (size_t i = 0; i < n && i < 12; i++) {
            int c = (int)(i % W);
            float a = in[i] * sc[c] + bi32[c] + (float)re[i];
            printf("  i=%zu c=%d in=%.6g sc=%.6g bi=%.6g res=%.6g -> f16 %.6g (calc %.6g)\n",
                   i, c, in[i], sc[c], bi32[c], (float)re[i], (float)out16[i], a);
        }
    }
    if (g_exec_destroy) g_exec_destroy(exec);
    if (g_destroy) g_destroy(graph);
    return (chg == 0) ? 9 : 0;
}

static int mode_elfs() {
    uint32_t (*cnt)(uint32_t *) = (uint32_t (*)(uint32_t *))dlsym(g_hxnnl, "xnnlGetDiscreteElfCount");
    int (*nm)(uint32_t, const char **) = (int (*)(uint32_t, const char **))dlsym(g_hxnnl, "xnnlGetDiscreteElfName");
    int (*sz)(uint32_t, uint32_t *) = (int (*)(uint32_t, uint32_t *))dlsym(g_hxnnl, "xnnlGetDiscreteElfSize");
    uint32_t n = 0;
    int rc = cnt ? cnt(&n) : -1;
    printf("xnnlGetDiscreteElfCount -> %d n=%u\n", rc, n);
    for (uint32_t i = 0; i < n; i++) {
        const char *name = nullptr;
        uint32_t size = 0;
        int r1 = nm ? nm(i, &name) : -1;
        int r2 = sz ? sz(i, &size) : -1;
        printf("elf[%u] r=%d/%d size=%u name=%s\n", i, r1, r2, size, name ? name : "(null)");
    }
    return 0;
}

static int mode_kfind() {
    rt_t r;
    if (rt_init(&r)) return 3;
    int (*mod_getfn)(void **, void *, const char *) =
        (int (*)(void **, void *, const char *))dlsym(g_hnumd, "midaModuleGetFunction");
    if (!mod_getfn) { printf("no midaModuleGetFunction\n"); return 4; }
    uint64_t *h = (uint64_t *)r.xh;
    uint64_t beg = h[1], end = h[2];
    size_t nm = (size_t)((end - beg) / 8);
    printf("modules=%zu\n", nm);
    const char *names[] = {"DemoAddKernel", "DequantAdd", "DequantAdd_SC_432x1280",
                           "DequantQuant_f32_s8", "DequantQuant_f16_s16"};
    for (size_t i = 0; i < nm; i++) {
        void *m = *(void **)(beg + i * 8);
        for (int k = 0; k < 5; k++) {
            void *fn = nullptr;
            int rc = mod_getfn(&fn, m, names[k]);
            if (rc == 0 || fn) printf("mod[%zu]=%p name=%s -> rc=%d fn=%p\n", i, m, names[k], rc, fn);
        }
    }
    return 0;
}

static int mode_mods() {
    rt_t r;
    if (rt_init(&r)) return 3;
    uint64_t *h = (uint64_t *)r.xh;
    printf("handle %p: %016llx %016llx %016llx %016llx ...\n", r.xh,
           (unsigned long long)h[0], (unsigned long long)h[1], (unsigned long long)h[2],
           (unsigned long long)h[3]);
    uint64_t beg = h[1], end = h[2];
    printf("vec[1]=%llx vec[2]=%llx count=%lld\n", (unsigned long long)beg,
           (unsigned long long)end, (long long)((end - beg) / 8));
    if (beg > 0x1000 && end > beg && (end - beg) < 0x10000) {
        uint64_t *v = (uint64_t *)beg;
        for (size_t i = 0; i < (end - beg) / 8; i++) {
            printf(" mod[%zu]=%p: ", i, (void *)v[i]);
            unsigned char *m = (unsigned char *)v[i];
            for (int k = 0; k < 48; k++) {
                unsigned char c = m[k];
                putchar((c >= 32 && c < 127) ? c : '.');
            }
            printf("\n");
        }
    }
    return 0;
}


static int mode_rawqq() {
    rt_t r;
    if (rt_init(&r)) return 3;
    auto get_data = (int (*)(uint32_t, void **))dlsym(g_hxnnl, "xnnlGetDiscreteElfData");
    auto get_size = (int (*)(uint32_t, uint32_t *))dlsym(g_hxnnl, "xnnlGetDiscreteElfSize");
    auto mod_load = (int (*)(void **, void *, const void *, uint32_t))dlsym(g_hnumd, "midaModuleLoadData");
    auto mod_fn = (int (*)(void **, void *, const char *))dlsym(g_hnumd, "midaModuleGetFunction");
    auto g_create = (int (*)(void **, void *))dlsym(g_hnumd, "midaGraphCreate");
    auto g_add = (int (*)(void **, void *, void **, uint32_t, void *))dlsym(g_hnumd, "midaGraphAddKernelNode");
    auto g_inst = (int (*)(void **, void *))dlsym(g_hnumd, "midaGraphInstantiate");
    auto g_exec_destroy = (int (*)(void *))dlsym(g_hnumd, "midaGraphExecDestroy");
    auto g_destroy = (int (*)(void *))dlsym(g_hnumd, "midaGraphDestroy");
    auto l_async = (int (*)(void *, void *, void *))dlsym(g_hnumd, "midaStreamLaunchGraphAsync");
    auto dsync = (int (*)(void *))dlsym(g_hnumd, "midaDeviceSynchronize");
    if (!get_data || !get_size || !mod_load || !mod_fn || !g_create || !g_add || !g_inst || !l_async) {
        printf("missing raw mida symbols\n");
        return 4;
    }
    uint32_t idx = (uint32_t)env_int("RAW_IDX", 23);
    const char *kname = getenv("RAW_NAME");
    if (!kname || !*kname) kname = "DequantQuant_f32_s8";
    void *elf = nullptr;
    uint32_t esz = 0; uint64_t esz64 = 0;
    int rd1 = get_data(idx, &elf), rd2 = get_size(idx, (uint32_t *)&esz64);
    esz = (uint32_t)esz64;
    printf("elf[%u]: data_rc=%d size_rc=%d size=%u ptr=%p\n", idx, rd1, rd2, esz, elf);
    if (!elf || !esz) return 5;
    void *mod = nullptr;
    int rc = mod_load(&mod, r.dev, elf, esz);
    printf("midaModuleLoadData -> %d mod=%p\n", rc, mod);
    if (rc || !mod) return 5;
    void *fn = nullptr;
    rc = mod_fn(&fn, mod, kname);
    printf("midaModuleGetFunction(%s) -> %d fn=%p\n", kname, rc, fn);
    if (rc || !fn) return 5;

    int W = env_int("RAW_W", 8), R = env_int("RAW_R", 1);
    int TB = env_int("RAW_TB", 128), G = env_int("RAW_G", 1);
    uint32_t ifmt = (uint32_t)env_int("RAW_IFMT", 3);
    uint32_t sfmt = (uint32_t)env_int("RAW_SFMT", 3);
    uint32_t bfmt = (uint32_t)env_int("RAW_BFMT", 3);
    uint32_t ofmt = (uint32_t)env_int("RAW_OFMT", 1);
    int tflags = env_int("RAW_TFLAGS", 0);
    int inter = env_int("RAW_INTER", 1), trv = env_int("RAW_TRV", 1);
    int inpat = env_int("RAW_INPAT", 0);   // 0=pattern f32, 1=small ints 1.., 2=raw i8 bytes in low bytes
    size_t bytes = (size_t)W * R * 4 + 4096;
    buf_t bi{}, bs{}, bb{}, bq{}, bz{}, bo{};
    if (buf_alloc(r.dev, &bi, bytes, "qq_in")) return 6;
    if (buf_alloc(r.dev, &bs, bytes, "qq_scale")) return 6;
    if (buf_alloc(r.dev, &bb, bytes, "qq_bias")) return 6;
    if (buf_alloc(r.dev, &bq, bytes, "qq_oq")) return 6;
    if (buf_alloc(r.dev, &bz, bytes, "qq_ozp")) return 6;
    if (buf_alloc(r.dev, &bo, bytes, "qq_out")) return 6;
    {
        float *fi = (float *)bi.cpu;
        for (size_t i = 0; i < (size_t)W * R; i++) {
            if (inpat == 0) fi[i] = 0.25f * (float)((int)(i % 33) - 16);
            else if (inpat == 1) fi[i] = (float)((int)(i % 31) - 15);
            else fi[i] = (float)((int)(i % 256) - 128);
        }
        float *fs = (float *)bs.cpu, *fb = (float *)bb.cpu, *fq = (float *)bq.cpu, *fz = (float *)bz.cpu;
        float oq0 = env_float("RAW_OQ0", 0.5f), oz0 = env_float("RAW_OZ0", -2.0f);
        int qspread = env_int("RAW_QSPREAD", 1);
        int qkind = env_int("RAW_QKIND", 0);  // 0=f32 at bq, 1=f16 at bq
        int zkind = env_int("RAW_ZKIND", 0);  // 0=s8 at bz, 1=s16 at bz, 2=f32 at bz
        int zp0 = env_int("RAW_ZP0", 0);
        for (int c = 0; c < W; c++) {
            fs[c] = 1.0f + 0.25f * (float)(c % 5);
            fb[c] = -0.5f + 0.125f * (float)(c % 7);
            if (qspread) { fq[c] = 0.5f + 0.125f * (float)(c % 3); fz[c] = (float)((c % 5) - 2); }
            else { fq[c] = oq0; fz[c] = oz0; }
        }
        // optional raw fills for out-scale/out-zp buffers
        if (qkind == 1) {
            memset(bq.cpu, 0, bq.bytes);
            __fp16 h = (__fp16)oq0; memcpy(bq.cpu, &h, 2);
        } else if (qkind == 2) {
            uint32_t u; float f = oq0; memcpy(&u, &f, 4); memset(bq.cpu, 0, bq.bytes); memcpy(bq.cpu, &u, 4);
        }
        if (zkind == 0) { memset(bz.cpu, 0, bz.bytes); ((int8_t*)bz.cpu)[0] = (int8_t)zp0; }
        else if (zkind == 1) { memset(bz.cpu, 0, bz.bytes); ((int16_t*)bz.cpu)[0] = (int16_t)zp0; }
        else { memset(bz.cpu, 0, bz.bytes); float f=(float)zp0; memcpy(bz.cpu,&f,4); }
        memset(bo.cpu, 0x55, bo.bytes);
    }
    uint8_t tma[4][64];
    uint32_t pin[3] = {(uint32_t)W, (uint32_t)R, 1};
    uint32_t pin2[4] = {(uint32_t)W, (uint32_t)R, 1, 1};
    uint32_t p3[4] = {(uint32_t)W, (uint32_t)R, 1, 1};
    uint32_t paux[3] = {(uint32_t)W, 1, 1};
    uint32_t paux2[4] = {(uint32_t)W, 1, 1, 1};
    uint32_t paux3[4] = {(uint32_t)W, 1, 1, 1};
    raw_tma(bi.va, ifmt, pin, pin2, p3, 0, tflags, tma[0]);
    raw_tma(bs.va, sfmt, paux, paux2, paux3, 1, tflags, tma[1]);
    raw_tma(bb.va, bfmt, paux, paux2, paux3, 2, tflags, tma[2]);
    raw_tma(bo.va, ofmt, pin, pin2, p3, 3, tflags, tma[3]);
    uint32_t dims[2] = {(uint32_t)W, (uint32_t)R};
    uint64_t oq_va = bq.va, ozp_va = bz.va;
    xparam kp[8];
    for (int i = 0; i < 4; i++) { kp[i].data = tma[i]; kp[i].size = 64; kp[i].type = 1; }
    kp[4].data = &dims[0]; kp[4].size = 4; kp[4].type = 0;
    kp[5].data = &dims[1]; kp[5].size = 4; kp[5].type = 0;
    kp[6].data = &oq_va; kp[6].size = 8; kp[6].type = 0;
    kp[7].data = &ozp_va; kp[7].size = 8; kp[7].type = 0;
    xnode np;
    memset(&np, 0, sizeof np);
    np.dispatchDim[0] = (uint32_t)G; np.dispatchDim[1] = 1; np.dispatchDim[2] = 1;
    np.thdblkDim[0] = (uint32_t)TB; np.thdblkDim[1] = 1; np.thdblkDim[2] = 1;
    np.gridDim[0] = (uint32_t)G; np.gridDim[1] = 1; np.gridDim[2] = 1;
    np.sharedMemBytes = 0x20000;
    np.func = fn;
    np.params = kp;
    np.interleave = (uint32_t)inter;
    np.traversal = (uint32_t)trv;
    printf("rawqq cfg: W=%d R=%d G=%d TB=%d fmt(i,s,b,o)=%u,%u,%u,%u tflags=%d inter=%d trv=%d inpat=%d oq_va=%llx ozp_va=%llx\n",
           W, R, G, TB, ifmt, sfmt, bfmt, ofmt, tflags, inter, trv, inpat,
           (unsigned long long)oq_va, (unsigned long long)ozp_va);
    if (A->mem_cache_end) {
        A->mem_cache_end(bi.mem); A->mem_cache_end(bs.mem); A->mem_cache_end(bb.mem);
        A->mem_cache_end(bq.mem); A->mem_cache_end(bz.mem); A->mem_cache_end(bo.mem);
    }
    void *graph = nullptr;
    rc = g_create(&graph, r.dev);
    printf("midaGraphCreate -> %d graph=%p\n", rc, graph);
    void *node = nullptr;
    int rc2 = rc ? rc : g_add(&node, graph, nullptr, 0, &np);
    printf("midaGraphAddKernelNode -> %d node=%p\n", rc2, node);
    void *exec = nullptr;
    int rc3 = rc2 ? rc2 : g_inst(&exec, graph);
    printf("midaGraphInstantiate -> %d exec=%p\n", rc3, exec);
    int lrc = -1, src = -1, drc = -1;
    if (!rc3) {
        lrc = l_async(exec, nullptr, r.stream);
        src = A->stream_sync(r.stream);
        drc = dsync ? dsync(r.dev) : 0;
        printf("LaunchGraphAsync=%d StreamSync=%d DeviceSync=%d\n", lrc, src, drc);
    }
    if (A->mem_cache_start) A->mem_cache_start(bo.mem);
    uint8_t *o = (uint8_t *)bo.cpu;
    size_t chg = 0, first = (size_t)-1;
    for (size_t i = 0; i < bo.bytes; i++)
        if (o[i] != 0x55) { chg++; if (first == (size_t)-1) first = i; }
    printf("rawqq out changed=%zu first=%zd\n", chg, (ssize_t)first);
    printf("in:"); for (int i = 0; i < (W*R < 16 ? W*R : 16); i++) printf(" %.4g", ((float *)bi.cpu)[i]);
    printf("\nsc:"); for (int c = 0; c < (W < 16 ? W : 16); c++) printf(" %.4g", ((float *)bs.cpu)[c]);
    printf("\nbi:"); for (int c = 0; c < (W < 16 ? W : 16); c++) printf(" %.4g", ((float *)bb.cpu)[c]);
    printf("\noq:"); for (int c = 0; c < (W < 16 ? W : 16); c++) printf(" %.4g", ((float *)bq.cpu)[c]);
    printf("\noz:"); for (int c = 0; c < (W < 16 ? W : 16); c++) printf(" %.4g", ((float *)bz.cpu)[c]);
    size_t show = chg < 64 ? chg : 64;
    printf("\nout bytes:"); for (size_t i = 0; i < show; i++) printf(" %u", o[i]);
    printf("\nout i16:"); for (size_t i = 0; i + 1 < show; i += 2) printf(" %d", (int)(int16_t)((uint16_t)o[i] | ((uint16_t)o[i+1] << 8)));
    printf("\nout i8:"); for (size_t i = 0; i < show; i++) printf(" %d", (int)(int8_t)o[i]);
    printf("\n");
    if (g_exec_destroy) g_exec_destroy(exec);
    if (g_destroy) g_destroy(graph);
    return (chg == 0) ? 9 : 0;
}

int main(int argc, char **argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    setvbuf(stderr, nullptr, _IONBF, 0);
    const char *mode = argc > 1 ? argv[1] : "demo";
    printf("=== xnnl_kn_add_probe mode=%s ===\n", mode);
    load_libs();
    bind_api();
    set_log();
    if (!strcmp(mode, "info")) return mode_info();
    if (!strcmp(mode, "demo")) return mode_demo();
    if (!strcmp(mode, "dequant")) return mode_dequant();
    if (!strcmp(mode, "quant")) return mode_quant();
    if (!strcmp(mode, "mods")) return mode_mods();
    if (!strcmp(mode, "elfs")) return mode_elfs();
    if (!strcmp(mode, "kfind")) return mode_kfind();
    if (!strcmp(mode, "rawdq")) return mode_rawdq();
    if (!strcmp(mode, "rawqq")) return mode_rawqq();
    if (!strcmp(mode, "rawq")) return mode_rawq();
    fprintf(stderr, "unknown mode %s\n", mode);
    return 10;
}
