// xnnl_conv_probe.cpp - runtime ABI probe for xnnlConvCreateGraph (O3 NPU / bellv100).
//
// Built with the NDK clang++ (xnnlSetTensorDescriptor takes a std::string by
// value). Everything is resolved through dlopen/dlsym so the same binary can
// run against the vendor libraries in /vendor/lib64 on the tablet.
//
// Discovered call shape (12 args):
//   xnnlConvCreateGraph(handle, subgraph, u32 l2bMaxSize, convDesc,
//                       inDesc, inPtr, wDesc, wPtr,
//                       eplDesc(arg8), eplData(arg9), outDesc(arg10), outPtr(arg11))
// where the five ambiguous data slots are selected by --slots so the mapping
// can be confirmed at runtime without rebuilding.
//
// Descriptor layout (from disassembly, see notes/xnnl-graph-api.md):
//   convDesc (0x38 B): +0=nbDims(int), +8=kernelSize*, +0x10=stride*,
//                      +0x18=pad*, +0x20=dilation*, +0x28=group(int),
//                      +0x2c=byteFlag, +0x30=int(), +0x34=byte().
//   tensorDesc:        +0=dims*, +8=rank, +0xc=layout, +0x10=dtype,
//                      +0x14=memloc, +0x18=bytes(double), +0x20=name*,
//                      +0x38=isPerChn, +0x39=isAsym, +0x40=scale*, +0x48=scaleDtype,
//                      +0x50=zp*, +0x58=zpDtype.

#include <dlfcn.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// Small mirrored structs (mida_types.h / mida_configs.h)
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
    XNNL_DATA_FLOAT = 0,
    XNNL_DATA_HALF = 1,
    XNNL_DATA_INT4 = 2,
    XNNL_DATA_UINT4 = 3,
    XNNL_DATA_INT8 = 4,
    XNNL_DATA_UINT8 = 5,
    XNNL_DATA_INT16 = 6,
    XNNL_DATA_UINT16 = 7,
    XNNL_DATA_INT32 = 8,
    XNNL_TENSOR_LINEAR = 0,
    XNNL_TENSOR_NCHW = 1,
    XNNL_TENSOR_NHWC = 2,
    XNNL_MEM_DDR = 0,
};

struct api_t {
    // libxnumd
    int (*device_get)(void **, uint32_t, midaDeviceConfig *);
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

    // libxnnl
    int (*xcreate)(void **, void *);
    int (*xdestroy)(void *);
    int (*create_desc)(void **);
    int (*destroy_desc)(void *);
    int (*set_desc)(void *, const int *, unsigned, int, int, int, std::string);
    int (*set_quant)(void *, bool, bool, const void *, const void *, int, int);
    int (*create_conv_desc)(void **);
    int (*destroy_conv_desc)(void *);
    int (*set_conv_desc)(void *, int, const int *, const int *, const int *, const int *,
                         int, int, int, int);
    int (*create_epl_desc)(void **);
    int (*destroy_epl_desc)(void *);
    int (*set_epl_desc)(void *, int, int, int, int, int, int, int, int, int, int);
    int (*create_epl_params)(void **);
    int (*destroy_epl_params)(void *);
    int (*set_epl_params)(void *, void *, void *, void *, void *, void *, void *, void *);
    int (*conv_create)(void *, void *, uint32_t, void *, void *, void *, void *, void *,
                       void *, void *, void *, void *);
    int (*conv_reorder_size)(void *, void *, void *, void *, void *, void *,
                             uint32_t *, uint32_t *);
    int (*conv_reorder)(void *, void *, void *, void *, void *, void *, void *, void *,
                        void *, void *, void *);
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
    need(g_hnumd, A->mem_fd, "midaMemoryGetFd");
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
    need(g_hxnnl, A->set_quant, "xnnlSetTensorDescriptorQuantParam");
    need(g_hxnnl, A->create_conv_desc, "xnnlCreateConvDescriptor");
    need(g_hxnnl, A->destroy_conv_desc, "xnnlDestroyConvDescriptor");
    need(g_hxnnl, A->set_conv_desc, "xnnlSetConvDescriptor");
    need(g_hxnnl, A->create_epl_desc, "xnnlCreateEpilogueDescriptor");
    need(g_hxnnl, A->destroy_epl_desc, "xnnlDestroyEpilogueDescriptor");
    need(g_hxnnl, A->set_epl_desc, "xnnlSetEpilogueDescriptor");
    need(g_hxnnl, A->create_epl_params, "xnnlCreateEpilogueParams");
    need(g_hxnnl, A->destroy_epl_params, "xnnlDestroyEpilogueParams");
    need(g_hxnnl, A->set_epl_params, "xnnlSetEpilogueParams");
    need(g_hxnnl, A->conv_create, "xnnlConvCreateGraph");
    A->conv_reorder_size = reinterpret_cast<int (*)(void *, void *, void *, void *, void *,
        void *, uint32_t *, uint32_t *)>(dlsym(g_hxnnl, "xnnlConvGetDataReorderSize"));
    A->conv_reorder = reinterpret_cast<int (*)(void *, void *, void *, void *, void *, void *,
        void *, void *, void *, void *, void *)>(dlsym(g_hxnnl, "xnnlConvDataReorder"));
}

static int env_int(const char *k, int dflt) {
    const char *s = getenv(k);
    return s && *s ? atoi(s) : dflt;
}

static float env_float(const char *k, float dflt) {
    const char *s = getenv(k);
    return s && *s ? (float)atof(s) : dflt;
}

struct buf_t {
    void *mem = nullptr;
    void *cpu = nullptr;
    uint64_t va = 0;
    uint64_t bytes = 0;
};

static int buf_alloc(void *dev, buf_t *b, uint64_t bytes, const char *name) {
    uint64_t want = (bytes + 0xfff) & ~0xfffull;
    int flag = env_int("O3NPU_MEM_FLAG", 5);
    int rc = A->mem_alloc(&b->mem, dev, want, (uint32_t)flag, 0, name);
    if (rc != 0 || !b->mem) {
        fprintf(stderr, "midaMemoryAlloc(%s,%llu) -> %d\n", name, (unsigned long long)want, rc);
        return -1;
    }
    b->cpu = A->mem_ptr(b->mem);
    b->va = A->mem_va ? A->mem_va(b->mem) : 0;
    b->bytes = bytes;
    printf("alloc %-5s bytes=%llu cpu=%p va=0x%llx fd=%d\n", name, (unsigned long long)bytes,
           b->cpu, (unsigned long long)b->va, A->mem_fd ? A->mem_fd(b->mem) : -1);
    if (!b->cpu || b->va == 0) {
        fprintf(stderr, "alloc %s: bad cpu/va\n", name);
        return -1;
    }
    return 0;
}

static double now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

static void usage() {
    fprintf(stderr,
            "usage: xnnl_dwconv_probe [--h 64 --w 40 --c 8 --oc 8 --kh 1 --kw 1 --stride 1 "
            "--pad 0 --group 1 --dtype f32|f16|i8 --worder 0..3 --wmode rand|ident --slots 0..3 "
            "--iters 1 --out /data/local/tmp/conv_out.bin]\n");
}

int main(int argc, char **argv) {
    int H = 64, W = 40, C = 8, OC = 8;
    int KH = 1, KW = 0, stride = 1, pad = 0, group = 1, dilation = 1, padVal = 0;
    int dtype_mode = 0; // 0=f16, 1=i8, 2=f32 (default f16 to match original probe)
    const char *dtype_name = "f16";
    int worder = 0, wmode_ident = 0, slots = 0, iters = 1;
    int wonehot = -1, wblock = 0;
    int layout = getenv("PROBE_LAYOUT") ? atoi(getenv("PROBE_LAYOUT")) : 2;
    int wlayout = getenv("PROBE_WLAYOUT") ? atoi(getenv("PROBE_WLAYOUT")) : layout;
    int epl_mode = 0; // 0 disable, 1 per-tensor xscale
    const char *out_path = nullptr;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--h")) H = atoi(argv[++i]);
        else if (!strcmp(a, "--w")) W = atoi(argv[++i]);
        else if (!strcmp(a, "--c")) C = atoi(argv[++i]);
        else if (!strcmp(a, "--oc")) OC = atoi(argv[++i]);
        else if (!strcmp(a, "--kh")) KH = atoi(argv[++i]);
        else if (!strcmp(a, "--kw")) KW = atoi(argv[++i]);
        else if (!strcmp(a, "--stride")) stride = atoi(argv[++i]);
        else if (!strcmp(a, "--pad")) pad = atoi(argv[++i]);
        else if (!strcmp(a, "--group")) group = atoi(argv[++i]);
        else if (!strcmp(a, "--dilation")) dilation = atoi(argv[++i]);
        else if (!strcmp(a, "--padval")) padVal = atoi(argv[++i]);
        else if (!strcmp(a, "--dtype")) {
            const char *d = argv[++i];
            if (!strcmp(d, "i8")) dtype_mode = 1;
            else if (!strcmp(d, "f16")) dtype_mode = 0;
            else if (!strcmp(d, "f32")) dtype_mode = 2;
            else { fprintf(stderr, "bad --dtype %s\n", d); return 10; }
            dtype_name = d;
        }
        else if (!strcmp(a, "--worder")) worder = atoi(argv[++i]);
        else if (!strcmp(a, "--wonehot")) { wonehot = atoi(argv[++i]); }
        else if (!strcmp(a, "--wblock")) wblock = atoi(argv[++i]);
        else if (!strcmp(a, "--wmode")) wmode_ident = !strcmp(argv[++i], "ident");
        else if (!strcmp(a, "--slots")) slots = atoi(argv[++i]);
        else if (!strcmp(a, "--epl")) epl_mode = atoi(argv[++i]);
        else if (!strcmp(a, "--iters")) iters = atoi(argv[++i]);
        else if (!strcmp(a, "--out")) out_path = argv[++i];
        else { usage(); return 10; }
    }
    if (KW == 0) KW = KH;
    const int dtype_i8 = (dtype_mode == 1);
    const int dtype_f32 = (dtype_mode == 2);
    if (dtype_f32 && env_int("PROBE_FORCE_F16", 0)) { /* placeholder, unused */ }
    const int WIC = getenv("PROBE_WDIM3") ? atoi(getenv("PROBE_WDIM3")) : C;
    const int OH = (H + 2 * pad - dilation * (KH - 1) - 1) / stride + 1;
    const int OW = (W + 2 * pad - dilation * (KW - 1) - 1) / stride + 1;
    printf("probe: H=%d W=%d C=%d OC=%d KH=%d KW=%d stride=%d pad=%d group=%d OH=%d OW=%d "
           "dtype=%s wdim3=%d worder=%d wmode=%s slots=%d epl=%d\n",
           H, W, C, OC, KH, KW, stride, pad, group, OH, OW, dtype_name, WIC, worder,
           wmode_ident ? "ident" : "rand", slots, epl_mode);
    if (KH != KW) {
        fprintf(stderr, "note: kernelSize must be square in the kernel (kernelSize[0]==[1])\n");
    }
    if (C % group || OC % group) {
        fprintf(stderr, "C/OC must be divisible by group\n");
        return 10;
    }

    load_libs();
    bind_api();

    if (const char *le = getenv("PROBE_LOG")) {
        int lv = atoi(le);
        int (*getll)() = (int (*)())dlsym(g_hxnnl, "_ZN10XNNLLogger13get_log_levelEv");
        void (*setll)(int) = (void (*)(int))dlsym(g_hxnnl, "_ZN10XNNLLogger13set_log_levelE12XNNLLogLevel");
        int before = getll ? getll() : -1;
        if (setll) setll(lv);
        printf("xnnl log level: before=%d set=%d after=%d\n", before, lv, getll ? getll() : -1);
    }
    void *dev = nullptr;
    midaDeviceConfig dcfg;
    memset(&dcfg, 0, sizeof dcfg);
    int rc = A->device_get(&dev, 0, &dcfg);
    printf("midaDeviceGet -> %d dev=%p\n", rc, dev);
    if (rc || !dev) return 3;

    void *xh = nullptr;
    rc = A->xcreate(&xh, dev);
    printf("xnnlCreate -> %d handle=%p\n", rc, xh);
    if (rc || !xh) return 3;

    void *stream = nullptr;
    midaStreamConfig scfg;
    memset(&scfg, 0, sizeof scfg);
    scfg.type = 1;
    rc = A->stream_create(&stream, dev, &scfg);
    printf("midaStreamCreate -> %d stream=%p\n", rc, stream);
    if (rc || !stream) return 3;

    // ---- host-side buffers -------------------------------------------------
    const size_t in_n = (size_t)H * W * C;
    const size_t w_n = (size_t)OC * KH * KW * (size_t)WIC;
    const size_t out_n = (size_t)OH * OW * OC;
    if (wonehot >= 0) { if (wonehot >= (int)w_n) { fprintf(stderr, "wonehot out of range\n"); return 10; } printf("wonehot=%d\n", wonehot); }
    const size_t in_eb = dtype_f32 ? 4 : (dtype_i8 ? 1 : 2);
    const size_t in_bytes = in_n * in_eb;
    const size_t w_bytes = w_n * in_eb;
    int outdt = dtype_f32 ? XNNL_DATA_FLOAT : (dtype_i8 ? XNNL_DATA_INT8 : XNNL_DATA_HALF);
    if (getenv("PROBE_OUT_DTYPE")) outdt = env_int("PROBE_OUT_DTYPE", outdt);
    int out_i8 = (outdt == XNNL_DATA_INT8);
    int out_f32 = (outdt == XNNL_DATA_FLOAT);
    const size_t out_bytes = out_n * (out_f32 ? 4 : (out_i8 ? 1 : 2));

    std::vector<float> in_f(in_n), w_f(w_n), out_f(out_n), w_log(w_n);
    std::vector<uint16_t> in_h(in_n), w_h(w_n), out_h(out_n);
    std::vector<int8_t> in_q(in_n), w_q(w_n), out_q(out_n);
    std::vector<float> wscale(OC, 1.0f);
    float in_scale = env_float("PROBE_IN_SCALE", 1.0f / 32.0f);
    float out_scale = env_float("PROBE_OUT_SCALE", 1.0f / 32.0f);

    for (size_t i = 0; i < in_n; i++) in_f[i] = sinf((float)i * 0.7f);
    for (size_t i = 0; i < w_n; i++) w_f[i] = 0.0f;
    if (wonehot >= 0) {
        // filled after w_n computed below; defer
    } else if (wmode_ident && KH == 1 && KW == 1 && group == 1 && C == OC) {
        for (int oc = 0; oc < OC; oc++) {
            int ic = oc;
            size_t idx;
            if (worder == 0) idx = (size_t)oc * C + ic;
            else if (worder == 1) idx = (size_t)ic * OC + oc;
            else if (worder == 2) idx = (size_t)oc * C + ic;
            else idx = (size_t)ic * OC + oc;
            w_f[idx] = 1.0f;
        }
    } else {
        for (size_t i = 0; i < w_n; i++) w_f[i] = sinf((float)i * 1.3f + 0.5f) * 0.5f;
    }
    if (wonehot >= 0) { for (size_t i = 0; i < w_n; i++) w_f[i] = 0.0f; w_f[wonehot] = 1.0f; }
    if (const char *c = getenv("PROBE_IN_CONST")) { float v = (float)atof(c); for (size_t i = 0; i < in_n; i++) in_f[i] = v; }
    if (const char *c = getenv("PROBE_W_CONST")) { float v = (float)atof(c); for (size_t i = 0; i < w_n; i++) w_f[i] = v; }
    if (dtype_i8) {
        // simple per-tensor quantisation for stage-1 i8 probe
        for (size_t i = 0; i < in_n; i++) in_q[i] = (int8_t)lrintf(in_f[i] * 32.0f);
        for (size_t i = 0; i < w_n; i++) w_q[i] = (int8_t)lrintf(w_f[i] * 64.0f);
        for (int oc = 0; oc < OC; oc++) wscale[oc] = 1.0f / 64.0f;
        printf("i8 quant: in_scale=1/32, w_scale=1/64 per-chn, out_scale=1/32\n");
    } else {
        for (size_t i = 0; i < in_n; i++) in_h[i] = (uint16_t)(in_f[i] * 1.0f); // placeholder
    }
    // convert host fp32 -> fp16 for f16 data (simple round via _Float16)
    auto to_h = [](float x) -> uint16_t {
        _Float16 h = (_Float16)x;
        uint16_t u;
        memcpy(&u, &h, sizeof u);
        return u;
    };
    for (size_t i = 0; i < in_n; i++) in_h[i] = to_h(in_f[i]);
    for (size_t i = 0; i < w_n; i++) w_h[i] = to_h(w_f[i]);

    // ---- CPU reference (NHWC, fp32) ---------------------------------------
    auto ref_conv = [&](const std::vector<float> &in, const std::vector<float> &w) {
        std::vector<float> out(out_n, 0.0f);
        const int ICG = C / group, OCG = OC / group;
        for (int oy = 0; oy < OH; oy++) {
            for (int ox = 0; ox < OW; ox++) {
                for (int oc = 0; oc < OC; oc++) {
                    int g = oc / OCG;
                    float acc = 0.0f;
                    for (int ky = 0; ky < KH; ky++) {
                        int iy = oy * stride - pad + ky * dilation;
                        if (iy < 0 || iy >= H) continue;
                        for (int kx = 0; kx < KW; kx++) {
                            int ix = ox * stride - pad + kx * dilation;
                            if (ix < 0 || ix >= W) continue;
                            for (int ic = g * ICG; ic < (g + 1) * ICG; ic++) {
                                size_t wi;
                                if (worder == 0)
                                    wi = (((size_t)oc * KH + ky) * KW + kx) * (size_t)WIC +
                                         (WIC == 1 ? 0 : (size_t)ic);
                                else if (worder == 1)
                                    wi = (((size_t)ic * KH + ky) * KW + kx) * OC + oc;
                                else if (worder == 2)
                                    wi = (((size_t)ky * KW + kx) * OC + oc) * C + ic;
                                else
                                    wi = (((size_t)ky * KW + kx) * C + ic) * OC + oc;
                                acc += in[((size_t)iy * W + ix) * C + ic] * w[wi];
                            }
                        }
                    }
                    out[((size_t)oy * OW + ox) * OC + oc] = acc;
                }
            }
        }
        return out;
    };
    std::vector<float> in_ref = in_f;
    std::vector<float> w_ref = w_f;
    if (dtype_i8) {
        for (size_t i = 0; i < in_n; i++) in_ref[i] = (float)in_q[i] / 32.0f;
        for (size_t i = 0; i < w_n; i++) w_ref[i] = (float)w_q[i] / 64.0f;
    }
    std::vector<float> ref;
    if (wblock > 0) {
        // logical weights w_log[oc][ky][kx][ic]; memory filled per blocked layout hypothesis
        for (size_t i = 0; i < w_n; i++) w_log[i] = sinf((float)i * 1.3f + 0.5f) * 0.5f;
        std::vector<float> w_mem(w_n, 0.0f);
        int CB = (C + 15) / 16; (void)CB;
        for (int oc = 0; oc < OC; oc++)
            for (int ky = 0; ky < KH; ky++)
                for (int kx = 0; kx < KW; kx++)
                    for (int ic = 0; ic < C; ic++) {
                        size_t li = ((((size_t)oc * KH + ky) * KW + kx) * C + ic);
                        int iblk = ic / 16, icin = ic % 16, nb = (C + 15) / 16;
                        size_t pos;
                        if (wblock == 1) // [ic_blk][ky][kx][oc][ic_in]
                            pos = ((((size_t)iblk * KH + ky) * KW + kx) * OC + oc) * 16 + icin;
                        else if (wblock == 2) // [ky][kx][ic_blk][oc][ic_in]
                            pos = (((((size_t)ky * KW + kx) * nb + iblk) * OC + oc) * 16 + icin);
                        else // [ky][kx][oc][ic_blk][ic_in] (== linear)
                            pos = (((((size_t)ky * KW + kx) * OC + oc) * nb + iblk) * 16 + icin);
                        w_mem[pos] = w_log[li];
                    }
        w_f = w_mem;
        for (size_t i = 0; i < w_n; i++) w_h[i] = to_h(w_f[i]);
        w_ref = w_log;
        int wo_save = worder; worder = 0; // w_log is logical [oc][ky][kx][ic]
        ref = ref_conv(in_ref, w_ref);
        worder = wo_save;
    } else {
        ref = ref_conv(in_ref, w_ref);
    }

    // ---- device buffers -----------------------------------------------------
    buf_t bin, bw, bout, bsdp;
    if (buf_alloc(dev, &bin, in_bytes, "in")) return 4;
    if (buf_alloc(dev, &bw, w_bytes + (env_int("PROBE_REORDER", 0) ? (2u << 20) : 0), "w")) return 4;
    if (buf_alloc(dev, &bout, out_bytes, "out")) return 4;

    if (A->mem_cache_start) A->mem_cache_start(bin.mem);
    if (dtype_i8) memcpy(bin.cpu, in_q.data(), in_bytes);
    else if (dtype_f32) memcpy(bin.cpu, in_f.data(), in_bytes);
    else memcpy(bin.cpu, in_h.data(), in_bytes);
    if (A->mem_cache_end) A->mem_cache_end(bin.mem);
    if (A->mem_cache_start) A->mem_cache_start(bw.mem);
    if (dtype_i8) memcpy(bw.cpu, w_q.data(), w_bytes);
    else if (dtype_f32) memcpy(bw.cpu, w_f.data(), w_bytes);
    else memcpy(bw.cpu, w_h.data(), w_bytes);
    if (A->mem_cache_end) A->mem_cache_end(bw.mem);
    if (A->mem_cache_start) A->mem_cache_start(bout.mem);
    memset(bout.cpu, 0, out_bytes);
    if (A->mem_cache_end) A->mem_cache_end(bout.mem);

    // ---- descriptors --------------------------------------------------------
    void *cd = nullptr, *di = nullptr, *dw = nullptr, *dout = nullptr;
    void *epl = nullptr, *ep = nullptr;
    A->create_conv_desc(&cd);
    A->create_desc(&di);
    A->create_desc(&dw);
    A->create_desc(&dout);

    int ksize[2] = {KH, KW};
    int strv[2] = {stride, stride};
    int padv[4] = {pad, pad, pad, pad}; // dim0 uses pad[0]+pad[2], dim1 pad[1]+pad[3]
    int dilv[2] = {dilation, dilation};
    rc = A->set_conv_desc(cd, 4, ksize, padv, strv, dilv, group, env_int("PROBE_FLAG2C", 0), padVal,
                          env_int("PROBE_FLAG34", 0));
    printf("layout in/out=%d w=%d\n", layout, wlayout);
    printf("set_conv_desc -> %d (group=%d flag2c=%d padVal=%d flag34=%d)\n", rc, group,
           env_int("PROBE_FLAG2C", 0), padVal, env_int("PROBE_FLAG34", 0));

    int in_dims[4] = {1, H, W, C};
    int w_dims[4] = {OC, KH, KW, WIC}; // logical dims: weightDesc shape[0]=OC, [1..2]=kernel, [3]=IC
    int out_dims[4] = {1, OH, OW, OC};
    int indt = dtype_f32 ? XNNL_DATA_FLOAT : (dtype_i8 ? XNNL_DATA_INT8 : XNNL_DATA_HALF);
    int wdt = indt;
    rc = A->set_desc(di, in_dims, 4, layout, indt, XNNL_MEM_DDR, std::string("in"));
    printf("set_desc(in) -> %d dims={%d,%d,%d,%d}\n", rc, in_dims[0], in_dims[1], in_dims[2], in_dims[3]);
    rc = A->set_desc(dw, w_dims, 4, wlayout, wdt, XNNL_MEM_DDR, std::string("w"));
    printf("set_desc(w) -> %d dims={%d,%d,%d,%d}\n", rc, w_dims[0], w_dims[1], w_dims[2], w_dims[3]);
    rc = A->set_desc(dout, out_dims, 4, layout, outdt, XNNL_MEM_DDR, std::string("out"));
    printf("set_desc(out) -> %d dims={%d,%d,%d,%d}\n", rc, out_dims[0], out_dims[1], out_dims[2], out_dims[3]);

    if (dtype_i8) {
        rc = A->set_quant(di, false, false, &in_scale, nullptr, XNNL_DATA_FLOAT, XNNL_DATA_FLOAT);
        printf("set_quant(in, perTensor) -> %d\n", rc);
        rc = A->set_quant(dw, true, false, wscale.data(), nullptr, XNNL_DATA_FLOAT, XNNL_DATA_FLOAT);
        printf("set_quant(w, perChn) -> %d\n", rc);
        if (out_i8) {
            rc = A->set_quant(dout, false, false, &out_scale, nullptr, XNNL_DATA_FLOAT, XNNL_DATA_FLOAT);
            printf("set_quant(out, perTensor) -> %d\n", rc);
        }
    }

    int ea[10] = {0,0,0,0,0,0,0,0,0,0};
    if (const char *es = getenv("PROBE_EPL_ARGS")) {
        sscanf(es, "%d,%d,%d,%d,%d,%d,%d,%d,%d,%d", &ea[0], &ea[1], &ea[2], &ea[3], &ea[4],
               &ea[5], &ea[6], &ea[7], &ea[8], &ea[9]);
    }
    A->create_epl_desc(&epl);
    rc = A->set_epl_desc(epl, ea[0], ea[1], ea[2], ea[3], ea[4], ea[5], ea[6], ea[7], ea[8], ea[9]);
    printf("set_epl_desc(%d,%d,%d,%d,%d,%d,%d,%d,%d,%d) -> %d epl=%p\n",
           ea[0], ea[1], ea[2], ea[3], ea[4], ea[5], ea[6], ea[7], ea[8], ea[9], rc, epl);
    float ep_sc[7] = {1,0,1,0,1,1,0};
    const char *epk[7] = {"PROBE_EP_XS","PROBE_EP_XB","PROBE_EP_EWS","PROBE_EP_EWB","PROBE_EP_ACTS","PROBE_EP_CS","PROBE_EP_CB"};
    for (int i = 0; i < 7; i++) ep_sc[i] = env_float(epk[i], ep_sc[i]);
    std::vector<float> xs_arr(OC), xb_arr(OC), cs_arr(OC), cb_arr(OC);
    int xsmode = env_int("PROBE_EP_XS_MODE", 0), xbmode = env_int("PROBE_EP_XB_MODE", 0);
    int csmode = env_int("PROBE_EP_CS_MODE", 0), cbmode = env_int("PROBE_EP_CB_MODE", 0);
    float xb_step = env_float("PROBE_EP_XB_STEP", 0.0f);
    for (int oc = 0; oc < OC; oc++) {
        xs_arr[oc] = ep_sc[0]; xb_arr[oc] = ep_sc[1] + xb_step * (float)oc; cs_arr[oc] = ep_sc[5]; cb_arr[oc] = ep_sc[6];
        if (xsmode == 1) xs_arr[oc] = ep_sc[0] * in_scale;
        else if (xsmode == 2) xs_arr[oc] = ep_sc[0] * in_scale * wscale[oc];
        else if (xsmode == 4) xs_arr[oc] = in_scale * wscale[oc];
        if (csmode == 1) cs_arr[oc] = ep_sc[5] * out_scale;
        else if (csmode == 2) cs_arr[oc] = ep_sc[5] / out_scale;
        if (cbmode == 1) cb_arr[oc] = ep_sc[6] * wscale[oc];
    }
    void *xsp = (xsmode == 0) ? (void *)&ep_sc[0] : (void *)xs_arr.data();
    void *xbp = (xbmode == 0) ? (void *)&ep_sc[1] : (void *)xb_arr.data();
    void *csp = (csmode == 0) ? (void *)&ep_sc[5] : (void *)cs_arr.data();
    void *cbp = (cbmode == 0) ? (void *)&ep_sc[6] : (void *)cb_arr.data();
    if (env_int("PROBE_EPLPARAMS", 0)) {
        A->create_epl_params(&ep);
        printf("create_epl_params -> %p\n", ep);
        if (env_int("PROBE_EP_SET", 0) && A->set_epl_params) {
            int sr = A->set_epl_params(ep, xsp, xbp, &ep_sc[2], &ep_sc[3], &ep_sc[4], csp, cbp);
            printf("set_epl_params(xs_mode=%d cs_mode=%d cb_mode=%d xs=%.6g cs=%.6g cb=%.6g) -> %d\n",
                   xsmode, csmode, cbmode, ep_sc[0], ep_sc[5], ep_sc[6], sr);
        }
    }

    // ---- optional DataReorder: produce reordered weights + SDP epilogue data
    void *sdp_va = nullptr;
    if (env_int("PROBE_REORDER", 0) && A->conv_reorder_size && A->conv_reorder && ep) {
        uint32_t s1 = 0, s2 = 0;
        int rr = A->conv_reorder_size(cd, di, dw, nullptr, dout, epl, &s1, &s2);
        printf("xnnlConvGetDataReorderSize -> %d weightSize=%u sdpSize=%u\n", rr, s1, s2);
        if (rr == 0 && s1 > 0 && s1 <= (uint32_t)bw.bytes) {
            uint32_t ssize = s2 ? s2 : 4096u;
            std::vector<uint8_t> wdst_buf(s1, 0xAA), sdp_buf(ssize, 0xBB);
            void *wsrc = dtype_f32 ? (void *)w_f.data() : (void *)w_q.data();
            int rd = A->conv_reorder(cd, di, dw, wsrc, nullptr, nullptr, dout, epl,
                                     ep, wdst_buf.data(), sdp_buf.data());
            printf("xnnlConvDataReorder -> %d wdst[%zu]=%02x %02x %02x %02x sdp[%u]=%02x %02x %02x %02x\n",
                   rd, (size_t)s1, wdst_buf[0], wdst_buf[1], wdst_buf[2], wdst_buf[3],
                   ssize, sdp_buf[0], sdp_buf[1], sdp_buf[2], sdp_buf[3]);
            if (rd == 0) {
                if (getenv("PROBE_DUMP")) {
                    FILE *fs = fopen("/data/local/tmp/fsr4_npu/sdp.bin", "wb");
                    if (fs) { fwrite(sdp_buf.data(), 1, ssize, fs); fclose(fs); }
                    FILE *fw = fopen("/data/local/tmp/fsr4_npu/wdst.bin", "wb");
                    if (fw) { fwrite(wdst_buf.data(), 1, s1, fw); fclose(fw); }
                    printf("sdp floats:"); for (uint32_t i = 0; i + 3 < ssize && i < 192; i += 4) {
                        float f; memcpy(&f, &sdp_buf[i], 4); printf(" %.6g", f); } printf("\n");
                }
                if (A->mem_cache_start) A->mem_cache_start(bw.mem);
                memcpy(bw.cpu, wdst_buf.data(), s1);
                if (A->mem_cache_end) A->mem_cache_end(bw.mem);
                if (buf_alloc(dev, &bsdp, ssize, "sdp")) return 4;
                if (A->mem_cache_start) A->mem_cache_start(bsdp.mem);
                memcpy(bsdp.cpu, sdp_buf.data(), ssize);
                if (A->mem_cache_end) A->mem_cache_end(bsdp.mem);
                sdp_va = (void *)bsdp.va;
            }
        }
    }

    if (env_int("PROBE_SDP9", 0) && !sdp_va) {
        uint32_t ssize = 4096u;
        if (buf_alloc(dev, &bsdp, ssize, "sdp9")) return 4;
        if (A->mem_cache_start) A->mem_cache_start(bsdp.mem);
        memset(bsdp.cpu, 0, ssize);
        if (A->mem_cache_end) A->mem_cache_end(bsdp.mem);
        sdp_va = (void *)bsdp.va;
        printf("PROBE_SDP9: sdp_va=%p\n", sdp_va);
    }

    // ---- graph --------------------------------------------------------------
    void *sub = nullptr;
    rc = A->sub_create(&sub, dev, nullptr);
    printf("midaSubgraphCreate -> %d sub=%p\n", rc, sub);
    if (rc || !sub) return 5;

    void *in_ptr = (void *)bin.va;
    void *w_ptr = (void *)bw.va;
    void *out_ptr = (void *)bout.va;
    void *a8 = epl, *a9 = ep; // hypothesis: arg8=eplDesc, arg9=eplData/eplParams
    if (sdp_va) { a9 = sdp_va; printf("using sdp_va=%p as arg9\n", sdp_va); }
    if (slots == 1) { a9 = epl; a8 = ep; }
    else if (slots == 2) { in_ptr = (void *)bw.va; w_ptr = (void *)bin.va; }
    else if (slots == 3) { a8 = nullptr; a9 = nullptr; }

    uint32_t l2b = (uint32_t)env_int("PROBE_L2B", 0x100000);
    double t0 = now_ms();
    int st = A->conv_create(xh, sub, l2b, cd, di, in_ptr, dw, w_ptr, a8, a9, dout, out_ptr);
    printf("xnnlConvCreateGraph -> %d (%.2f ms) [x5=%s x7=%s arg8=%s arg9=%s]\n", st,
           now_ms() - t0, in_ptr == (void *)bin.va ? "inVA" : "wVA",
           w_ptr == (void *)bw.va ? "wVA" : "inVA",
           a8 == epl ? "eplDesc" : (a8 ? "other" : "null"),
           a9 == ep ? "ep" : (a9 == epl ? "eplDesc" : (a9 ? "other" : "null")));
    if (st != 0) {
        printf("RESULT conv_create_failed status=%d\n", st);
        return 6;
    }

    midaSubgraphExecParams eparams;
    memset(&eparams, 0, sizeof eparams);
    void *exec = nullptr;
    t0 = now_ms();
    rc = A->sub_instantiate(&exec, sub, &eparams);
    printf("midaSubgraphInstantiate -> %d exec=%p (%.2f ms)\n", rc, exec, now_ms() - t0);
    if (rc || !exec) return 7;

    midaLaunchConfig lc;
    memset(&lc, 0, sizeof lc);
    lc.cu_num = 1;
    lc.performance_level = 0;
    lc.ddr_ratio = 1.0f;
    lc.fw_timeout = 10000;
    lc.name = "xnnl_conv_probe";

    double best_ms = 1e9, total_ms = 0;
    (void)total_ms;
    for (int it = 0; it < iters; it++) {
        if (A->mem_cache_start) A->mem_cache_start(bin.mem);
        if (dtype_i8) memcpy(bin.cpu, in_q.data(), in_bytes);
        else if (dtype_f32) memcpy(bin.cpu, in_f.data(), in_bytes);
        else memcpy(bin.cpu, in_h.data(), in_bytes);
        if (A->mem_cache_end) A->mem_cache_end(bin.mem);
        t0 = now_ms();
        rc = A->stream_launch(exec, &lc, stream);
        int rc2 = rc == 0 ? A->stream_sync(stream) : rc;
        double dt = now_ms() - t0;
        total_ms += dt;
        if (dt < best_ms) best_ms = dt;
        printf("iter %d: launch=%d sync=%d %.3f ms\n", it, rc, rc2, dt);
        if (rc != 0 || rc2 != 0) break;
    }

    if (A->mem_cache_start) A->mem_cache_start(bout.mem);
    if (out_i8) memcpy(out_q.data(), bout.cpu, out_bytes);
    else if (out_f32) memcpy(out_f.data(), bout.cpu, out_bytes);
    else memcpy(out_h.data(), bout.cpu, out_bytes);
    if (A->mem_cache_end) A->mem_cache_end(bout.mem);

    // ---- compare ------------------------------------------------------------
    double maxdiff = 0.0, sumdiff = 0.0;
    int nonzero = 0, badcnt = 0;
    size_t firstbad = (size_t)-1;
    std::vector<float> got(out_n);
    for (size_t i = 0; i < out_n; i++) {
        if (out_i8) got[i] = (float)out_q[i] * out_scale;
        else if (out_f32) got[i] = out_f[i];
        else {
            _Float16 h;
            memcpy(&h, &out_h[i], sizeof h);
            got[i] = (float)h;
        }
        if (got[i] != 0.0f) nonzero++;
        double d = fabs((double)got[i] - (double)ref[i]);
        if (d > maxdiff) maxdiff = d;
        if (d > 1e-2) { badcnt++; if (firstbad == (size_t)-1) firstbad = i; }
        sumdiff += d;
    }
    printf("compare vs cpu-ref (worder=%d): maxdiff=%.6g meandiff=%.6g nonzero=%d/%zu\n", worder,
           maxdiff, sumdiff / (double)out_n, nonzero, out_n);
    printf("bad(>1e-2)=%d/%zu firstbad=%zu\n", badcnt, out_n, firstbad);
    if (badcnt) {
        printf("firstbad idx=%zu (n=%zu,c=%zu,h=%zu,w=%zu) got=%.4f ref=%.4f; got[bad..bad+7]:",
               firstbad, firstbad / (16 * 64 * 16), (firstbad / (64 * 16)) % 16,
               (firstbad / 16) % 64, firstbad % 16, got[firstbad], ref[firstbad]);
        for (size_t i = firstbad; i < firstbad + 8 && i < out_n; i++) printf(" %.4g", got[i]);
        printf("\n");
    }
    printf("got[0..7]:");
    for (size_t i = 0; i < 8 && i < out_n; i++) printf(" %.4f", got[i]);
    printf("\nref[0..7]:");
    for (size_t i = 0; i < 8 && i < out_n; i++) printf(" %.4f", ref[i]);
    printf("\n");
    if (out_path) {
        FILE *f = fopen(out_path, "wb");
        if (f) {
            if (out_i8) fwrite(out_q.data(), 1, out_bytes, f);
            else if (out_f32) fwrite(out_f.data(), 1, out_bytes, f);
            else fwrite(out_h.data(), 1, out_bytes, f);
            fclose(f);
            printf("wrote %s (%zu bytes)\n", out_path, out_bytes);
        } else {
            printf("cannot write %s\n", out_path);
        }
    }
    printf("RESULT ok\n");

    A->sub_exec_destroy(exec);
    A->sub_destroy(sub);
    A->mem_free(bin.mem);
    A->mem_free(bw.mem);
    A->mem_free(bout.mem);
    if (bsdp.mem) A->mem_free(bsdp.mem);
    if (ep) A->destroy_epl_params(ep);
    if (epl) A->destroy_epl_desc(epl);
    A->destroy_desc(di);
    A->destroy_desc(dw);
    A->destroy_desc(dout);
    A->destroy_conv_desc(cd);
    A->stream_destroy(stream);
    A->xdestroy(xh);
    A->device_release(dev);
    return 0;
}
