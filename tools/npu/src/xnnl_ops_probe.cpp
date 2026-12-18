// xnnl_ops_probe.cpp - ABI probes for xnnl concat / activation on O3 (bellv100).
// Built with NDK clang++ (xnnlSetTensorDescriptor takes std::string by value).
// Everything resolved through dlopen/dlsym.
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
};

static void *g_numd, *g_xnnl;
template <class T> static T xsym(const char *n) {
    void *p = dlsym(g_xnnl, n);
    if (!p) { fprintf(stderr, "missing %s\n", n); exit(2); }
    return (T)p;
}
template <class T> static T nsym(const char *n) {
    void *p = dlsym(g_numd, n);
    if (!p) { fprintf(stderr, "missing %s\n", n); exit(2); }
    return (T)p;
}

static int env_int(const char *k, int dflt) {
    const char *s = getenv(k);
    return s && *s ? atoi(s) : dflt;
}

struct buf_t { void *mem = nullptr; void *cpu = nullptr; uint64_t va = 0; uint64_t bytes = 0; };

static double now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

int main(int argc, char **argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    setvbuf(stderr, nullptr, _IONBF, 0);
    const char *test = "concat";
    int H = 2, W = 2, C = 16, dtype = XNNL_DATA_INT8, unary = 4, last = 1;
    int axis = 3, n = 2, arg8 = 0, sig = -1, scan = 0, l2b = 1 << 20;
    const char *pnumd = getenv("XNUMD_LIB"), *pxnnl = getenv("XNNL_LIB");
    if (!pnumd) pnumd = "/vendor/lib64/libxnumd.so";
    if (!pxnnl) pxnnl = "/vendor/lib64/libxnnl.so";
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--test")) test = argv[++i];
        else if (!strcmp(a, "--h")) H = atoi(argv[++i]);
        else if (!strcmp(a, "--w")) W = atoi(argv[++i]);
        else if (!strcmp(a, "--c")) C = atoi(argv[++i]);
        else if (!strcmp(a, "--axis")) axis = atoi(argv[++i]);
        else if (!strcmp(a, "--n")) n = atoi(argv[++i]);
        else if (!strcmp(a, "--arg8")) arg8 = atoi(argv[++i]);
        else if (!strcmp(a, "--sig")) sig = atoi(argv[++i]);
        else if (!strcmp(a, "--scan")) scan = atoi(argv[++i]);
        else if (!strcmp(a, "--l2b")) l2b = atoi(argv[++i]);
        else if (!strcmp(a, "--unary")) unary = atoi(argv[++i]);
        else if (!strcmp(a, "--last")) last = atoi(argv[++i]);
        else if (!strcmp(a, "--dtype")) {
            const char *d = argv[++i];
            dtype = !strcmp(d, "f32") ? XNNL_DATA_FLOAT : !strcmp(d, "f16") ? XNNL_DATA_HALF : XNNL_DATA_INT8;
        } else { fprintf(stderr, "bad arg %s\n", a); return 10; }
    }
    g_numd = dlopen(pnumd, RTLD_NOW | RTLD_GLOBAL);
    if (!g_numd) { fprintf(stderr, "dlopen %s: %s\n", pnumd, dlerror()); return 2; }
    g_xnnl = dlopen(pxnnl, RTLD_NOW | RTLD_GLOBAL);
    if (!g_xnnl) { fprintf(stderr, "dlopen %s: %s\n", pxnnl, dlerror()); return 249; }

    auto device_get = nsym<int (*)(void **, uint32_t, midaDeviceConfig *)>("midaDeviceGet");
    auto mem_alloc = nsym<int (*)(void **, void *, uint64_t, uint32_t, uint32_t, const char *)>("midaMemoryAlloc");
    auto mem_ptr = nsym<void *(*)(void *)>("midaMemoryGetPtr");
    auto mem_va = nsym<uint64_t (*)(void *)>("midaMemoryGetDeviceVa");
    auto mem_cache_start = nsym<int (*)(void *)>("midaMemoryCacheStart");
    auto mem_cache_end = nsym<int (*)(void *)>("midaMemoryCacheEnd");
    auto sub_create = nsym<int (*)(void **, void *, void *)>("midaSubgraphCreate");
    auto sub_destroy = nsym<int (*)(void *)>("midaSubgraphDestroy");
    auto sub_instantiate = nsym<int (*)(void **, void *, midaSubgraphExecParams *)>("midaSubgraphInstantiate");
    auto sub_exec_destroy = nsym<int (*)(void *)>("midaSubgraphExecDestroy");
    auto stream_create = nsym<int (*)(void **, void *, midaStreamConfig *)>("midaStreamCreate");
    auto stream_launch = nsym<int (*)(void *, midaLaunchConfig *, void *)>("midaStreamLaunchSubgraphAsync");
    auto stream_sync = nsym<int (*)(void *)>("midaStreamSynchronize");

    auto xcreate = xsym<int (*)(void **, void *)>("xnnlCreate");
    auto create_desc = xsym<int (*)(void **)>("xnnlCreateTensorDescriptor");
    auto destroy_desc = xsym<int (*)(void *)>("xnnlDestroyTensorDescriptor");
    auto set_desc = xsym<int (*)(void *, const int *, unsigned, int, int, int, std::string)>("xnnlSetTensorDescriptor");
    auto set_quant = xsym<int (*)(void *, bool, bool, const void *, const void *, int, int)>("xnnlSetTensorDescriptorQuantParam");
    auto create_epl_desc = xsym<int (*)(void **)>("xnnlCreateEpilogueDescriptor");
    auto destroy_epl_desc = xsym<int (*)(void *)>("xnnlDestroyEpilogueDescriptor");
    auto set_epl_desc = xsym<int (*)(void *, int, int, int, int, int, int, int, int, int, int)>("xnnlSetEpilogueDescriptor");
    auto create_epl_params = xsym<int (*)(void **)>("xnnlCreateEpilogueParams");
    auto set_epl_params = xsym<int (*)(void *, void *, void *, void *, void *, void *, void *, void *)>("xnnlSetEpilogueParams");
    auto activation = xsym<int (*)(void *, void *, int, void *, void *, void *, void *, int, int)>("xnnlActivationCreateGraph");
    auto concat_fn = xsym<int (*)(void *, void *, ...)>("xnnlConcatCreateGraph");

    void *dev = nullptr;
    midaDeviceConfig dcfg;
    memset(&dcfg, 0, sizeof dcfg);
    int rc = device_get(&dev, 0, &dcfg);
    if (rc || !dev) { fprintf(stderr, "midaDeviceGet -> %d\n", rc); return 3; }
    void *xh = nullptr;
    rc = xcreate(&xh, dev);
    if (rc || !xh) { fprintf(stderr, "xnnlCreate -> %d\n", rc); return 3; }
    void *stream = nullptr;
    midaStreamConfig scfg;
    memset(&scfg, 0, sizeof scfg);
    scfg.type = 1;
    rc = stream_create(&stream, dev, &scfg);
    if (rc || !stream) { fprintf(stderr, "midaStreamCreate -> %d\n", rc); return 3; }
    void *sub = nullptr;
    rc = sub_create(&sub, dev, nullptr);
    if (rc || !sub) { fprintf(stderr, "midaSubgraphCreate -> %d\n", rc); return 3; }

    auto do_launch = [&]() -> int {
        midaSubgraphExecParams ep;
        memset(&ep, 0, sizeof ep);
        void *exec = nullptr;
        int r = sub_instantiate(&exec, sub, &ep);
        if (r || !exec) { printf("instantiate -> %d\n", r); return -1; }
        midaLaunchConfig lc;
        memset(&lc, 0, sizeof lc);
        lc.cu_num = 1; lc.performance_level = 0; lc.ddr_ratio = 1.0f; lc.fw_timeout = 10000;
        lc.name = "xnnl_ops_probe";
        double t0 = now_ms();
        r = stream_launch(exec, &lc, stream);
        int r2 = r ? r : stream_sync(stream);
        printf("launch=%d sync=%d %.3f ms\n", r, r2, now_ms() - t0);
        sub_exec_destroy(exec);
        return r2;
    };

    auto alloc_buf = [&](buf_t *b, uint64_t bytes, const char *name) -> int {
        uint64_t want = (bytes + 0xfff) & ~0xfffull;
        void *m = nullptr;
        int r = mem_alloc(&m, dev, want, (uint32_t)env_int("O3NPU_MEM_FLAG", 5), 0, name);
        if (r || !m) { fprintf(stderr, "alloc %s -> %d\n", name, r); return -1; }
        b->mem = m; b->cpu = mem_ptr(m); b->va = mem_va(m); b->bytes = want;
        return 0;
    };

    int esz = dtype == XNNL_DATA_INT8 ? 1 : dtype == XNNL_DATA_FLOAT ? 4 : 2;
    if (!strcmp(test, "concat")) {
        // inputs: n tensors of shape {1,H,W,C} sharing the same descriptor (plus one epilogue disabled)
        int idims[4] = {1, H, W, C};
        int odims[4] = {1, H, W, C * n};
        if (axis == 2) { odims[2] = W * n; odims[3] = C; }
        if (axis == 1) { odims[1] = H * n; }
        printf("concat test: H=%d W=%d C=%d n=%d axis=%d dtype=%d sig=%d arg8=0x%x\n", H, W, C, n, axis,
               dtype, sig, (unsigned)arg8);
        void *id = nullptr, *od = nullptr, *epl = nullptr, *epp = nullptr;
        printf("create_desc in -> %d\n", create_desc(&id));
        printf("create_desc out -> %d\n", create_desc(&od));
        int r = set_desc(id, idims, 4, XNNL_TENSOR_NHWC, dtype, XNNL_MEM_DDR, std::string("cat_in"));
        r |= set_desc(od, odims, 4, XNNL_TENSOR_NHWC, dtype, XNNL_MEM_DDR, std::string("cat_out"));
        printf("set_desc -> %d\n", r);
        size_t in_n = (size_t)H * W * C;
        size_t out_n = (size_t)odims[1] * odims[2] * odims[3];
        buf_t ba, bb, bo;
        alloc_buf(&ba, in_n * esz, "cat_a");
        alloc_buf(&bb, in_n * esz, "cat_b");
        alloc_buf(&bo, out_n * esz, "cat_o");
        mem_cache_start(ba.mem);
        for (size_t i = 0; i < in_n; i++) {
            if (esz == 1) ((int8_t *)ba.cpu)[i] = (int8_t)(i & 0x7f);
            else if (esz == 2) ((uint16_t *)ba.cpu)[i] = (uint16_t)(0x3c00 + (i & 0xff));
            else ((float *)ba.cpu)[i] = (float)(i & 0xff);
        }
        mem_cache_end(ba.mem);
        mem_cache_start(bb.mem);
        for (size_t i = 0; i < in_n; i++) {
            if (esz == 1) ((int8_t *)bb.cpu)[i] = (int8_t)(-(int)(i & 0x7f) - 1);
            else if (esz == 2) ((uint16_t *)bb.cpu)[i] = (uint16_t)(0x4000 + (i & 0xff));
            else ((float *)bb.cpu)[i] = (float)(-(int)(i & 0xff));
        }
        mem_cache_end(bb.mem);
        mem_cache_start(bo.mem); memset(bo.cpu, 0, bo.bytes); mem_cache_end(bo.mem);
        // epilogue disabled attached as arg9? try arg8 as epl per general pattern
        printf("create_epl -> %d\n", create_epl_desc(&epl));
        printf("set_epl -> %d\n", set_epl_desc(epl, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0));
        printf("launching...\n");
        fflush(stdout);
        void *descs[3] = {id, id, nullptr};
        const void *ptrs[3] = {ba.va ? (void *)ba.va : nullptr, (void *)bb.va, nullptr};
        // access via device VAs (mida uses device VA)
        float s = 1e-3f;
        set_quant(id, false, false, &s, nullptr, XNNL_DATA_FLOAT, XNNL_DATA_FLOAT);
        set_quant(od, false, false, &s, nullptr, XNNL_DATA_FLOAT, XNNL_DATA_FLOAT);
        auto call_sig = [&](int sg, int a8) -> int {
            void *d = (void *)descs, *p = (void *)ptrs;
            int (*fn)(void *, void *, ...) = concat_fn;
            if (sg == 0) return fn(xh, sub, (void *)(uintptr_t)axis, od, (void *)bo.va, d, p, (void *)(uintptr_t)n, (void *)(uintptr_t)a8);
            if (sg == 1) return fn(xh, sub, (void *)(uintptr_t)n, d, p, od, (void *)bo.va, (void *)(uintptr_t)axis, (void *)(uintptr_t)a8);
            if (sg == 2) return fn(xh, sub, (void *)(uintptr_t)n, od, (void *)bo.va, (void *)(uintptr_t)axis, d, p, (void *)(uintptr_t)a8);
            return fn(xh, sub, (void *)(uintptr_t)n, d, p, od, (void *)bo.va, (void *)(uintptr_t)a8, (void *)(uintptr_t)axis);
        };
        auto check = [&]() -> int {
            mem_cache_start(bo.mem);
            const uint8_t *o = (const uint8_t *)bo.cpu, *a = (const uint8_t *)ba.cpu, *b = (const uint8_t *)bb.cpu;
            int good = 0, tot = 0;
            for (int h = 0; h < odims[1]; h++)
                for (int w = 0; w < odims[2]; w++)
                    for (int c = 0; c < odims[3]; c++) {
                        size_t idx = (((h * odims[2]) + w) * odims[3]) + c;
                        int src = (axis == 3) ? (c / C) : (axis == 2 ? (w >= W) : (h >= H));
                        size_t i = 0;
                        if (src == 0) {
                            int hh = h, ww = w, cc = c;
                            if (axis == 3) cc = c % C;
                            if (axis == 2) ww = w % W;
                            if (axis == 1) hh = h % H;
                            i = ((hh * W + ww) * C + cc);
                        } else {
                            int hh = h, ww = w, cc = c;
                            if (axis == 3) cc = c % C;
                            if (axis == 2) ww = w % W;
                            if (axis == 1) hh = h % H;
                            i = ((hh * W + ww) * C + cc);
                        }
                        const uint8_t *srcp = src ? b : a;
                        for (int k = 0; k < esz; k++) {
                            tot++;
                            if (o[idx * esz + k] == srcp[i * esz + k]) good++;
                        }
                    }
            mem_cache_end(bo.mem);
            printf("concat check: %d/%d bytes match expected layout\n", good, tot);
            return good == tot ? 0 : 1;
        };
        int best = -1;
        int sigs[4] = {0, 1, 2, 3};
        int a8s[4] = {0, 0x20000, 131072, 0};
        for (int si = 0; si < (scan ? 4 : 1); si++) {
            int sg = sig >= 0 ? sig : sigs[si];
            for (int ai = 0; ai < (scan ? 3 : 1); ai++) {
                int a8 = arg8 ? arg8 : (scan ? a8s[ai] : 0);
                double t0 = now_ms();
                int r0 = call_sig(sg, a8);
                printf("sig=%d arg8=0x%x -> concat rc=%d (%.2f ms)\n", sg, (unsigned)a8, r0, now_ms() - t0);
                if (r0 == 0) {
                    int lr = do_launch();
                    if (lr == 0) { if (check() == 0) { best = 1; goto done; } }
                }
                // after failed create the subgraph may be dirty; recreate
                sub_destroy(sub); sub = nullptr;
                if (sub_create(&sub, dev, nullptr) != 0) { printf("sub recreate failed\n"); return 5; }
            }
        }
    done:
        if (best < 0) printf("RESULT concat_not_working\n");
        return best < 0 ? 6 : 0;
    }

    // activation test: 1D vector n=C*H*W int8/f16/f32
    {
        int dims[4] = {1, 1, 1, H * W * C};
        size_t cnt = (size_t)H * W * C;
        printf("act test: count=%zu dtype=%d unary=%d last=%d l2b=%d\n", cnt, dtype, unary, last, l2b);
        void *id = nullptr, *od = nullptr;
        create_desc(&id); create_desc(&od);
        int r = set_desc(id, dims, 4, XNNL_TENSOR_NHWC, dtype, XNNL_MEM_DDR, std::string("act_in"));
        r |= set_desc(od, dims, 4, XNNL_TENSOR_NHWC, dtype, XNNL_MEM_DDR, std::string("act_out"));
        printf("set_desc -> %d\n", r);
        if (dtype == XNNL_DATA_INT8) {
            // quantization params (scale=1, zp=0) so int8 unary may accept
            float s = 1.0f;
            set_quant(id, false, false, &s, nullptr, XNNL_DATA_FLOAT, XNNL_DATA_FLOAT);
            set_quant(od, false, false, &s, nullptr, XNNL_DATA_FLOAT, XNNL_DATA_FLOAT);
        }
        buf_t bi, bo;
        alloc_buf(&bi, cnt * esz, "act_in");
        alloc_buf(&bo, cnt * esz, "act_out");
        std::vector<float> in_f(cnt);
        mem_cache_start(bi.mem);
        for (size_t i = 0; i < cnt; i++) {
            float v = (float)((int)(i % 23) - 11) * 0.25f;
            in_f[i] = v;
            if (esz == 1) ((int8_t *)bi.cpu)[i] = (int8_t)((int)(i % 23) - 11);
            else if (esz == 2) { _Float16 h = (_Float16)v; memcpy((uint16_t *)bi.cpu + i, &h, 2); }
            else ((float *)bi.cpu)[i] = v;
        }
        mem_cache_end(bi.mem);
        mem_cache_start(bo.mem); memset(bo.cpu, 0, bo.bytes); mem_cache_end(bo.mem);
        double t0 = now_ms();
        int a = activation(xh, sub, l2b, od, (void *)bo.va, id, (void *)bi.va, unary, last);
        printf("xnnlActivationCreateGraph(out-first args) -> %d (%.2f ms)\n", a, now_ms() - t0);
        if (a == 0) {
            int lr = do_launch();
            mem_cache_start(bo.mem);
            int good = 0; double maxd = 0;
            for (size_t i = 0; i < cnt; i++) {
                float got;
                if (esz == 1) got = (float)((int8_t *)bo.cpu)[i];
                else if (esz == 2) { _Float16 h; memcpy(&h, (uint16_t *)bo.cpu + i, 2); got = (float)h; }
                else got = ((float *)bo.cpu)[i];
                float expv = in_f[i] < 0 ? 0.0f : in_f[i];
                double d = fabs((double)got - (double)expv);
                if (d > maxd) maxd = d;
                if (d < 1e-3) good++;
            }
            mem_cache_end(bo.mem);
            printf("act check: relu match=%d/%zu maxdiff=%.5g launch=%d\n", good, cnt, maxd, lr);
            mem_cache_start(bo.mem);
            printf("out[0..7]:");
            for (int i = 0; i < 8; i++) {
                float got;
                if (esz == 1) got = (float)((int8_t *)bo.cpu)[i];
                else if (esz == 2) { _Float16 h; memcpy(&h, (uint16_t *)bo.cpu + i, 2); got = (float)h; }
                else got = ((float *)bo.cpu)[i];
                printf(" %.3f", got);
            }
            printf("\n");
            mem_cache_end(bo.mem);
            return good == (int)cnt ? 0 : 7;
        }
        return 7;
    }
}
