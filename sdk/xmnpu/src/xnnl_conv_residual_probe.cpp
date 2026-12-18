// xnnl_conv_residual_probe.cpp - static/ABI probe for conv epilogue fusion on O3 NPU.
//
// Purpose (task conv-residual, tree tree-7a47ad0a06ae8201):
//   1. Test whether xnnlConvCreateGraph honors user EpilogueDescriptor fields
//      act1Op / act2Op / ewOp / ewScaleMode / ewBiasMode / actScaleMode.
//      Static reverse engineering of libxnnl.so (sub_587474, conv.cpp:0xfd)
//      says the planner forces all of those to DISABLE=0 and only consumes
//      xScaleMode/xBiasMode/cScaleMode/cBiasMode:
//        int internal = xnnlSetEpilogueDescriptor(&ctx->internalEpl,
//            /*xScale*/w20, /*xBias*/w21, 0, 0, 0, 0, 0, 0, /*cScale*/w24, /*cBias*/w25);
//      (x0..x7 regs + stack: see notes/o3-npu-conv-fusion.md)
//      Test B sets act1Op=RELU(1), act2Op=SIGMOID(1), ewOp=ADD(5) with valid
//      pointers and compares bytes against Test A (all disabled).
//   2. Test whether outDesc->dtype=UINT8(5) produces clamp_u8(RNE(real))
//      (i.e. fuses ReLU into the producer int8 conv). If true, fg3's 3x
//      relu_block (identity conv HALF + Quantize UINT8 = 6 nodes) can be
//      replaced by simply setting the producer conv out dtype to UINT8.
//
// Build (see notes/o3-npu-conv-fusion.md):
//   aarch64-linux-android35-clang++ -std=c++17 -O2 -fPIE -pie \
//     -Wl,--dynamic-linker=/system/bin/linker64 -Wl,--allow-shlib-undefined \
//     -Wl,-rpath,/vendor/lib64:/system/lib64 -ldl \
//     tools/npu/src/xnnl_conv_residual_probe.cpp -o tools/npu/out/xnnl_conv_residual_probe
//
// Run (after the lead grants a device slot):
//   adb -s 192.168.233.158:5555 push tools/npu/out/xnnl_conv_residual_probe \
//       /data/local/tmp/fsr4_npu/kn_add/
//   adb -s 192.168.233.158:5555 shell 'cd /data/local/tmp/fsr4_npu/kn_add && \
//     LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu/lib:/vendor/lib64:/system/lib64 \
//     timeout 30 ./xnnl_conv_residual_probe --mode all'
//
// Uses only the public xnnl/xnumd dlopen API; no system partition writes.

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
    XNNL_DATA_UINT8 = 5,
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
    if (!g_hnumd) { fprintf(stderr, "dlopen %s: %s\n", pnumd, dlerror()); exit(2); }
    g_hxnnl = dlopen(pxnnl, RTLD_NOW | RTLD_GLOBAL);
    if (!g_hxnnl) { fprintf(stderr, "dlopen %s: %s\n", pxnnl, dlerror()); exit(2); }
}

static void bind_api() {
    A = (api_t *)calloc(1, sizeof(api_t));
    need(g_hnumd, A->device_get, "midaDeviceGet");
    need(g_hnumd, A->device_release, "midaDeviceRelease");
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
    need(g_hxnnl, A->conv_reorder_size, "xnnlConvGetDataReorderSize");
    need(g_hxnnl, A->conv_reorder, "xnnlConvDataReorder");
}

struct buf_t {
    void *mem = nullptr;
    void *cpu = nullptr;
    uint64_t va = 0;
    uint64_t bytes = 0;
};

static int buf_alloc(void *dev, buf_t *b, uint64_t bytes, const char *name) {
    uint64_t want = (bytes + 0xfffull) & ~0xfffull;
    int rc = A->mem_alloc(&b->mem, dev, want, 5, 0, name);
    if (rc != 0 || !b->mem) {
        fprintf(stderr, "midaMemoryAlloc(%s,%llu) -> %d\n", name, (unsigned long long)want, rc);
        return -1;
    }
    // Lead's determinism fix: flush the freshly allocated mapping's cache lines.
    if (A->mem_cache_start) A->mem_cache_start(b->mem);
    if (A->mem_cache_end) A->mem_cache_end(b->mem);
    b->cpu = A->mem_ptr(b->mem);
    b->va = A->mem_va(b->mem);
    b->bytes = bytes;
    if (!b->cpu || b->va == 0) { fprintf(stderr, "alloc %s: bad cpu/va\n", name); return -1; }
    return 0;
}

static void buf_write(buf_t &b, const void *src, size_t n) {
    if (A->mem_cache_start) A->mem_cache_start(b.mem);
    memcpy(b.cpu, src, n);
    if (A->mem_cache_end) A->mem_cache_end(b.mem);
}

static void buf_read(buf_t &b, void *dst, size_t n) {
    if (A->mem_cache_start) A->mem_cache_start(b.mem);
    memcpy(dst, b.cpu, n);
    if (A->mem_cache_end) A->mem_cache_end(b.mem);
}

// Run one conv case. Returns 0 on success (rc==0), nonzero otherwise.
//   out_dt: XNNL_DATA_INT8 (4) or XNNL_DATA_UINT8 (5)
//   ea[10]: xnnlSetEpilogueDescriptor args in user-visible order:
//           {xScaleMode, xBiasMode, act1Op, ewOp, ewScaleMode, ewBiasMode,
//            actScaleMode, act2Op, cScaleMode, cBiasMode}
//   tag: label for output; results vector gets signed int values (0..255 for u8).
static int run_case(void *dev, void *xh, void *stream, const char *tag, int H, int W, int C,
                    int OC, int in_dt, int out_dt, const int ea[10], int gain,
                    const std::vector<int8_t> &in_q, const std::vector<int8_t> &w_q,
                    const std::vector<float> &wscale, float in_scale,
                    std::vector<int> *out_vals) {
    const size_t in_n = (size_t)H * W * C;
    const size_t out_n = (size_t)H * W * OC;
    const size_t out_bytes = out_n; // both int8 and uint8 are 1 byte/elem
    const float out_scale = 1.0f / (32.0f * (float)gain);
    printf("\n=== case %s: in_dt=%d out_dt=%d gain=%d ea={%d,%d,%d,%d,%d,%d,%d,%d,%d,%d} ===\n",
           tag, in_dt, out_dt, gain,
           ea[0], ea[1], ea[2], ea[3], ea[4], ea[5], ea[6], ea[7], ea[8], ea[9]);

    buf_t bin, bw, bout, bsdp;
    if (buf_alloc(dev, &bin, in_n, "in")) return 1;
    if (buf_alloc(dev, &bw, (size_t)OC * C + (2u << 20), "w")) return 1;
    if (buf_alloc(dev, &bout, out_bytes, "out")) return 1;
    buf_write(bin, in_q.data(), in_n);
    buf_write(bw, w_q.data(), (size_t)OC * C);

    void *cd = nullptr, *di = nullptr, *dw = nullptr, *dout = nullptr;
    void *epl = nullptr, *ep = nullptr;
    A->create_conv_desc(&cd);
    A->create_desc(&di);
    A->create_desc(&dw);
    A->create_desc(&dout);
    A->create_epl_desc(&epl);
    A->create_epl_params(&ep);

    int ksize[2] = {1, 1};
    int strv[2] = {1, 1};
    int padv[4] = {0, 0, 0, 0};
    int dilv[2] = {1, 1};
    int rc = A->set_conv_desc(cd, 4, ksize, padv, strv, dilv, 1, 0, 0, 0);
    if (rc) { printf("set_conv_desc -> %d\n", rc); return 2; }

    int in_dims[4] = {1, H, W, C};
    int w_dims[4] = {OC, 1, 1, C};
    int out_dims[4] = {1, H, W, OC};
    rc = A->set_desc(di, in_dims, 4, XNNL_TENSOR_NHWC, in_dt, XNNL_MEM_DDR, std::string("in"));
    if (rc) printf("set_desc(in dt=%d) -> %d\n", in_dt, rc);
    rc = A->set_desc(dw, w_dims, 4, XNNL_TENSOR_NHWC, XNNL_DATA_INT8, XNNL_MEM_DDR, std::string("w"));
    if (rc) printf("set_desc(w) -> %d\n", rc);
    rc = A->set_desc(dout, out_dims, 4, XNNL_TENSOR_NHWC, out_dt, XNNL_MEM_DDR, std::string("out"));
    if (rc) printf("set_desc(out dt=%d) -> %d\n", out_dt, rc);

    rc = A->set_quant(di, false, false, &in_scale, nullptr, XNNL_DATA_FLOAT, XNNL_DATA_FLOAT);
    if (rc) printf("set_quant(in) -> %d\n", rc);
    rc = A->set_quant(dw, true, false, wscale.data(), nullptr, XNNL_DATA_FLOAT, XNNL_DATA_FLOAT);
    if (rc) printf("set_quant(w) -> %d\n", rc);
    rc = A->set_quant(dout, false, false, &out_scale, nullptr, XNNL_DATA_FLOAT, XNNL_DATA_FLOAT);
    if (rc) printf("set_quant(out) -> %d\n", rc);

    rc = A->set_epl_desc(epl, ea[0], ea[1], ea[2], ea[3], ea[4], ea[5], ea[6], ea[7], ea[8], ea[9]);
    printf("set_epl_desc -> %d epl=%p\n", rc, epl);

    // Epilogue params: xs per-chn array (effective in_scale*wscale[oc]), xb scalar 0,
    // ewS scalar 1, ewB scalar 0, actS scalar 1, cs scalar 32 (=1/out_scale),
    // cb scalar 0. Mirrors the proven working conv probe configuration.
    float ep_sc[7] = {1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f / out_scale, 0.0f};
    std::vector<float> xs_arr(OC);
    for (int oc = 0; oc < OC; oc++) xs_arr[oc] = ep_sc[0] * in_scale * wscale[oc];
    rc = A->set_epl_params(ep, xs_arr.data(), &ep_sc[1], &ep_sc[2], &ep_sc[3], &ep_sc[4],
                           &ep_sc[5], &ep_sc[6]);
    printf("set_epl_params -> %d (xs[0]=%.9g cs=%.6g)\n", rc, xs_arr[0], ep_sc[5]);

    // DataReorder: weight transform + SDP header/arrays.
    uint32_t s1 = 0, s2 = 0;
    rc = A->conv_reorder_size(cd, di, dw, nullptr, dout, epl, &s1, &s2);
    printf("conv_reorder_size -> %d weightSize=%u sdpSize=%u\n", rc, s1, s2);
    if (rc || s1 == 0) { return 3; }
    std::vector<uint8_t> wdst(s1, 0);
    std::vector<uint8_t> sdp(s2 ? s2 : 64, 0);
    rc = A->conv_reorder(cd, di, dw, (void *)w_q.data(), nullptr, nullptr, dout, epl, ep,
                         wdst.data(), sdp.data());
    printf("conv_reorder -> %d sdp[0..7]=", rc);
    for (int i = 0; i < 8 && (uint32_t)(i * 4 + 3) < sdp.size(); i++) {
        float f; memcpy(&f, &sdp[i * 4], 4); printf(" %.6g", f);
    }
    printf("\n");
    if (rc) { return 4; }
    buf_write(bw, wdst.data(), s1);
    if (buf_alloc(dev, &bsdp, sdp.size(), "sdp")) return 1;
    buf_write(bsdp, sdp.data(), sdp.size());

    // Graph: sub -> conv_create -> instantiate -> launch/sync.
    void *sub = nullptr;
    rc = A->sub_create(&sub, dev, nullptr);
    if (rc || !sub) { printf("sub_create -> %d\n", rc); return 5; }
    uint32_t l2b = 0x100000;
    rc = A->conv_create(xh, sub, l2b, cd, di, (void *)bin.va, dw, (void *)bw.va,
                        epl, (void *)bsdp.va, dout, (void *)bout.va);
    printf("xnnlConvCreateGraph -> %d\n", rc);
    if (rc) { A->sub_destroy(sub); return 6; }

    midaSubgraphExecParams eparams;
    memset(&eparams, 0, sizeof eparams);
    void *exec = nullptr;
    rc = A->sub_instantiate(&exec, sub, &eparams);
    printf("midaSubgraphInstantiate -> %d exec=%p\n", rc, exec);
    if (rc || !exec) { A->sub_destroy(sub); return 7; }

    midaLaunchConfig lc;
    memset(&lc, 0, sizeof lc);
    lc.cu_num = 1;
    lc.performance_level = 0;
    lc.ddr_ratio = 1.0f;
    lc.fw_timeout = 10000;
    lc.name = tag;
    rc = A->stream_launch(exec, &lc, stream);
    int rc2 = rc == 0 ? A->stream_sync(stream) : rc;
    printf("launch=%d sync=%d\n", rc, rc2);
    if (rc || rc2) { A->sub_exec_destroy(exec); A->sub_destroy(sub); return 8; }

    std::vector<uint8_t> got(out_bytes, 0);
    buf_read(bout, got.data(), out_bytes);
    out_vals->resize(out_n);
    for (size_t i = 0; i < out_n; i++) *reinterpret_cast<uint8_t *>(&(*out_vals)[i]) = got[i];

    printf("got[0..31] (as u8 dec):");
    for (size_t i = 0; i < 32 && i < out_n; i++) printf(" %u", (unsigned)got[i]);
    printf("\n");

    A->sub_exec_destroy(exec);
    A->sub_destroy(sub);
    A->mem_free(bin.mem); A->mem_free(bw.mem); A->mem_free(bout.mem); A->mem_free(bsdp.mem);
    A->destroy_epl_params(ep); A->destroy_epl_desc(epl);
    A->destroy_desc(di); A->destroy_desc(dw); A->destroy_desc(dout);
    A->destroy_conv_desc(cd);
    return 0;
}

static int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }
// Round-to-nearest-even of float/double into int (matches NPU RNE).
static int rne_int(double x) { return (int)std::nearbyint(x); }

int main(int argc, char **argv) {
    int H = 1, W = 8, C = 16, OC = 16;
    std::string mode = "all";
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--h") && i + 1 < argc) H = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--w") && i + 1 < argc) W = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--c") && i + 1 < argc) C = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--oc") && i + 1 < argc) OC = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--mode") && i + 1 < argc) mode = argv[++i];
        else { fprintf(stderr, "usage: %s [--mode epl|u8|all] [--h 1 --w 8 --c 16 --oc 16]\n", argv[0]); return 10; }
    }
    if (C != OC || (C % 16) != 0) {
        fprintf(stderr, "this probe uses a 1x1 identity conv with C==OC and C%%16==0\n");
        return 10;
    }
    printf("probe: H=%d W=%d C=%d OC=%d mode=%s\n", H, W, C, OC, mode.c_str());

    load_libs();
    bind_api();

    void *dev = nullptr;
    midaDeviceConfig dcfg;
    memset(&dcfg, 0, sizeof dcfg);
    int rc = A->device_get(&dev, 0, &dcfg);
    if (rc || !dev) { fprintf(stderr, "midaDeviceGet -> %d\n", rc); return 3; }
    void *xh = nullptr;
    rc = A->xcreate(&xh, dev);
    if (rc || !xh) { fprintf(stderr, "xnnlCreate -> %d\n", rc); return 3; }
    void *stream = nullptr;
    midaStreamConfig scfg;
    memset(&scfg, 0, sizeof scfg);
    scfg.type = 1;
    rc = A->stream_create(&stream, dev, &scfg);
    if (rc || !stream) { fprintf(stderr, "midaStreamCreate -> %d\n", rc); return 3; }

    // Data: quantised input covers the whole int8 range (pattern i*37+11 mod 256).
    const size_t in_n = (size_t)H * W * C;
    const size_t out_n = (size_t)H * W * OC;
    std::vector<int8_t> in_q(in_n), w_q((size_t)OC * C, 0);
    for (size_t i = 0; i < in_n; i++) in_q[i] = (int8_t)((int)((i * 37 + 11) % 256) - 128);
    // identity weights scaled by 64 so w_q=64 and w_scale=1/64.
    std::vector<float> wscale(OC, 1.0f / 64.0f);
    for (int oc = 0; oc < OC; oc++) w_q[(size_t)oc * C + oc] = 64;
    const float in_scale = 1.0f / 32.0f, out_scale = 1.0f / 32.0f;
    // Effective output quantisation: acc=in_q*64; acc * xs_eff * cs
    //   = in_q*64 * (in_scale*wscale) * (1/out_scale) = in_q.
    std::vector<int> ref_signed(out_n);
    for (size_t i = 0; i < out_n; i++) ref_signed[i] = (int)in_q[i % in_n];
    printf("input[0..31] (i8 dec):");
    for (size_t i = 0; i < 32 && i < in_n; i++) printf(" %d", (int)in_q[i]);
    printf("\n");

    // Control config (proven in notes/xnnl-conv-abi.md sec 5):
    // {xsMode=2(perChn), xbMode=1(perTensor), act1=0, ewOp=0, ewScaleMode=0,
    //  ewBiasMode=0, actScaleMode=0, act2=0, csMode=1(perTensor), cbMode=1(perTensor)}
    const int ea_ctrl[10] = {2, 1, 0, 0, 0, 0, 0, 0, 1, 1};
    // Same but with activation + EW fields active; static analysis says conv planner
    // ignores them (forces them to 0 in the internal descriptor).
    const int ea_act[10]  = {2, 1, 1, 5, 1, 1, 1, 1, 1, 1}; // act1=RELU, ewOp=ADD, act2=SIGMOID

    std::vector<int> out_ctrl, out_act, out_u8, out_u8in, out_i8in2;
    int st_ctrl = -1, st_act = -1, st_u8 = -1;
    if (mode == "all" || mode == "epl") {
        st_ctrl = run_case(dev, xh, stream, "ctrl_i8", H, W, C, OC, XNNL_DATA_INT8,
                           XNNL_DATA_INT8, ea_ctrl, 1, in_q, w_q, wscale, in_scale, &out_ctrl);
        printf("case ctrl_i8 status=%d\n", st_ctrl);
        st_act = run_case(dev, xh, stream, "act_i8", H, W, C, OC, XNNL_DATA_INT8,
                          XNNL_DATA_INT8, ea_act, 1, in_q, w_q, wscale, in_scale, &out_act);
        printf("case act_i8 status=%d\n", st_act);
        if (st_ctrl == 0 && st_act == 0) {
            int diff_vs_ref = 0, diff_act_vs_ctrl = 0;
            for (size_t i = 0; i < out_n; i++) {
                int c = (int8_t)(uint8_t)out_ctrl[i];
                int a = (int8_t)(uint8_t)out_act[i];
                if (c != ref_signed[i]) diff_vs_ref++;
                if (a != c) diff_act_vs_ctrl++;
            }
            printf("EPL-IGNORED CHECK: ctrl_vs_cpu_mismatch=%d act_vs_ctrl_mismatch=%d/%zu "
                   "=> %s\n", diff_vs_ref, diff_act_vs_ctrl, out_n,
                   diff_vs_ref == 0 ? (diff_act_vs_ctrl == 0 ?
                       "PASS: act1/act2/ewOp IGNORED (matches CPU)" : "FAIL: epilogue ACTIVE?") :
                       "ctrl mismatch (setup error)");
        }
    }
    if (mode == "all" || mode == "u8") {
        // gain=1: identity range [-128,127]; gain=2: [-256,254]; gain=3: [-384,381]
        // (gain>1 exercises both negative clamp 0 and positive saturation >127 / >255).
        const int gains[3] = {1, 2, 3};
        for (int gi = 0; gi < 3; gi++) {
            int g = gains[gi];
            char tag[32];
            snprintf(tag, sizeof tag, "u8_g%d", g);
            st_u8 = run_case(dev, xh, stream, tag, H, W, C, OC, XNNL_DATA_INT8,
                             XNNL_DATA_UINT8, ea_ctrl, g, in_q, w_q, wscale, in_scale, &out_u8);
            printf("case %s status=%d\n", tag, st_u8);
            if (st_u8 != 0) continue;
            int m_u8 = 0, m_i8 = 0, m_wrap = 0, m_off128 = 0;
            for (size_t i = 0; i < out_n; i++) {
                int q = ref_signed[i] * g;
                int got = out_u8[i] & 0xff;
                if (got != clampi(q, 0, 255)) m_u8++;       // clamp_u8(RNE(q))
                if (got != clampi(q, 0, 127)) m_i8++;       // old relu path (int8 clamp then relu)
                if (got != (int)(uint8_t)(int8_t)clampi(q, -128, 127)) m_wrap++;
                if (got != clampi(q + 128, 0, 255)) m_off128++;
            }
            printf("UINT8-OUT gain=%d: mismatch_vs_clamp_u8=%d mismatch_vs_clamp_q0_127=%d "
                   "mismatch_vs_signedwrap=%d mismatch_vs_q+128=%d / %zu\n",
                   g, m_u8, m_i8, m_wrap, m_off128, out_n);
            if (m_u8 == 0)
                printf("RESULT: UINT8 conv out = clamp_u8(RNE(q)) for gain=%d\n", g);
            else if (m_off128 == 0)
                printf("RESULT: UINT8 conv out = clamp_u8(q+128) (zp=128)\n");
            else if (m_wrap == 0)
                printf("RESULT: UINT8 conv out stores int8 wrap\n");
            else
                printf("RESULT: gain=%d matches none of candidates\n", g);
        }
    }
    if (mode == "all" || mode == "u8in") {
        // UINT8 input equivalence test: same bytes U=0..255 fed as INT8 vs UINT8 into a
        // 1x1 identity conv with INT8 weights, INT8 output (gain=1).
        std::vector<int8_t> ramp(in_n);
        for (size_t i = 0; i < in_n; i++) ramp[i] = (int8_t)(uint8_t)((i * 37 + 11) % 256);
        int st_a = run_case(dev, xh, stream, "i8in", H, W, C, OC, XNNL_DATA_INT8,
                            XNNL_DATA_INT8, ea_ctrl, 1, ramp, w_q, wscale, in_scale, &out_i8in2);
        int st_b = run_case(dev, xh, stream, "u8in", H, W, C, OC, XNNL_DATA_UINT8,
                            XNNL_DATA_INT8, ea_ctrl, 1, ramp, w_q, wscale, in_scale, &out_u8in);
        printf("u8in cases status i8in=%d u8in=%d\n", st_a, st_b);
        if (st_a == 0 && st_b == 0) {
            int m_same_as_i8 = 0, m_unsigned_clamp = 0, m_zp128 = 0, m_low_eq = 0, n_low = 0;
            for (size_t i = 0; i < out_n; i++) {
                int U = (uint8_t)ramp[i % in_n];
                int Si = (int8_t)(uint8_t)ramp[i % in_n];
                int got = (int8_t)(uint8_t)out_u8in[i];
                int exp_i8 = Si;                      // signed identity (byte-preserving)
                int exp_unsigned = clampi(U, -128, 127);
                int exp_zp128 = clampi(U - 128, -128, 127);
                if (got != exp_i8) m_same_as_i8++;
                if (got != exp_unsigned) m_unsigned_clamp++;
                if (got != exp_zp128) m_zp128++;
                if (U < 128) {
                    n_low++;
                    if ((uint8_t)out_u8in[i] != (uint8_t)out_i8in2[i]) m_low_eq++;
                }
            }
            printf("UINT8-IN CHECK (bytes 0..255): mismatch_vs_int8_identity=%d "
                   "mismatch_vs_unsigned_clamp_i8=%d mismatch_vs_(U-128)=%d ; "
                   "equivalence with INT8 input for U<128: mismatch=%d/%d\n",
                   m_same_as_i8, m_unsigned_clamp, m_zp128, m_low_eq, n_low);
            if (m_unsigned_clamp == 0)
                printf("RESULT: UINT8 input accepted, interpreted unsigned (zp=0) "
                       "and byte-equivalent to INT8 for values 0..127\n");
            else if (m_zp128 == 0)
                printf("RESULT: UINT8 input accepted with implicit zp=128 (NOT byte-equivalent)\n");
            else if (m_same_as_i8 == 0)
                printf("RESULT: UINT8 input bit-identical to INT8 (sign-extended)\n");
            else
                printf("RESULT: UINT8 input accepted but matches no simple interpretation\n");
        }
    }

    A->stream_destroy(stream);
    A->xdestroy(xh);
    A->device_release(dev);
    return 0;
}
