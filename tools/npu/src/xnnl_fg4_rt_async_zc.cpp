// xnnl_fg3_rt.cpp - on-device runtime for fused full-graph plans emitted by
// tools/npu/xnnlc_fg3.py (format XNNLFG2 with op kind 7 = FLOAT-view CONCAT).
//
// Executes the whole FSR 4.1.2 Lite graph inside ONE xnnl/mida subgraph:
//   conv (xnnlConvCreateGraph), Activation(RELU, HALF), Quantize(HALF->INT8),
//   Gather(axis=0, INT8/HALF), Pad(HALF, bottom rows, const 0, mode WRAP),
//   plus 1x1 convs that implement int8 add_shift (weights 2^ea/2^eb, shift eo)
//   and int8->HALF identity casts. No ScatterNd, no CPU glue.
// Host only stages the zero-padded input tensor and crops the valid output.
//
// Build (NDK r27c):
//   $NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android35-clang++ \
//     -std=c++17 -O3 -fPIE -pie -Wl,--dynamic-linker=/system/bin/linker64 \
//     -Wl,--allow-shlib-undefined -Wl,-rpath,/vendor/lib64:/system/lib64 \
//     tools/npu/src/xnnl_fg3_rt.cpp -o tools/npu/out/xnnl_fg3_rt
//   (add -DXNNLFG2_NO_MAIN when linking into frameloop_fg)
//
// Usage:
//   xnnl_fg2_rt --plan P.xfg2 --input in.bin --output out.bin
//   in/out: H*W*16 int8 NHWC (plan bakes H,W,Hp1,Wp1).

#include <dlfcn.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <unistd.h>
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

enum { DT_FLOAT = 0, DT_HALF = 1, DT_INT8 = 4, DT_UINT8 = 5, DT_INT16 = 6, DT_UINT16 = 7, DT_INT32 = 8 };
enum { LAYOUT_LINEAR = 0, LAYOUT_NHWC = 2 };
enum { CLS_NHWC = 0, CLS_FLAT = 1, CLS_CONST = 2 };
enum { OP_CONV = 1, OP_ACT = 2, OP_QUANT = 3, OP_GATHER = 5, OP_PAD = 6, OP_CONCAT = 7 };

struct api_t {
    int (*device_get)(void **, uint32_t, midaDeviceConfig *);
    int (*set_default_perf)(int32_t, void *);
    int (*mem_alloc)(void **, void *, uint64_t, uint32_t, uint32_t, const char *);
    int (*mem_free)(void *);
    void *(*mem_ptr)(void *);
    uint64_t (*mem_va)(void *);
    int (*mem_cache_start)(void *);
    int (*mem_cache_end)(void *);
    int (*part_cache_start)(void *, uint64_t, uint64_t);
    int (*part_cache_end)(void *, uint64_t, uint64_t);
    int (*mem_fd)(void *);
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
    int (*activation)(void *, void *, int, void *, void *, void *, void *, int, int);
    int (*quantize)(void *, void *, int, int, int, void *, void *, void *, void *,
                    void *, void *, void *, void *);
    int (*gather)(void *, void *, int, void *, void *, void *, void *, void *, void *);
    int (*concat)(void *, void *, int, void *, void *, void **, void **, int, int);
    int (*pad_create)(void *, void *, void *, void *, void *, void *, void *);
    int (*create_pad_desc)(void **);
    int (*destroy_pad_desc)(void *);
    int (*set_pad_desc)(void *, const int64_t *, int, const int64_t *, int,
                        const void *, int, int);
};

static api_t *A;
static void *g_hnumd, *g_hxnnl;

template <typename T>
static void need(void *lib, T &fn, const char *name) {
    fn = reinterpret_cast<T>(dlsym(lib, name));
    if (!fn) { fprintf(stderr, "missing symbol %s\n", name); exit(2); }
}

static void load_libs() {
    const char *pnumd = getenv("XNUMD_LIB"); if (!pnumd) pnumd = "/vendor/lib64/libxnumd.so";
    const char *pxnnl = getenv("XNNL_LIB"); if (!pxnnl) pxnnl = "/vendor/lib64/libxnnl.so";
    g_hnumd = dlopen(pnumd, RTLD_NOW | RTLD_GLOBAL);
    if (!g_hnumd) { fprintf(stderr, "dlopen %s: %s\n", pnumd, dlerror()); exit(2); }
    g_hxnnl = dlopen(pxnnl, RTLD_NOW | RTLD_GLOBAL);
    if (!g_hxnnl) { fprintf(stderr, "dlopen %s: %s\n", pxnnl, dlerror()); exit(2); }
}

static void bind_api() {
    A = (api_t *)calloc(1, sizeof(api_t));
    need(g_hnumd, A->device_get, "midaDeviceGet");
    A->set_default_perf = reinterpret_cast<int (*)(int32_t, void *)>(dlsym(g_hnumd, "midaDeviceSetDefaultPerformance"));
    need(g_hnumd, A->mem_alloc, "midaMemoryAlloc");
    need(g_hnumd, A->mem_free, "midaMemoryFree");
    need(g_hnumd, A->mem_ptr, "midaMemoryGetPtr");
    need(g_hnumd, A->mem_va, "midaMemoryGetDeviceVa");
    A->mem_cache_start = reinterpret_cast<int (*)(void *)>(dlsym(g_hnumd, "midaMemoryCacheStart"));
    A->mem_cache_end = reinterpret_cast<int (*)(void *)>(dlsym(g_hnumd, "midaMemoryCacheEnd"));
    A->part_cache_start = reinterpret_cast<int (*)(void *, uint64_t, uint64_t)>(dlsym(g_hnumd, "midaMemoryPartCacheStart"));
    A->part_cache_end = reinterpret_cast<int (*)(void *, uint64_t, uint64_t)>(dlsym(g_hnumd, "midaMemoryPartCacheEnd"));
    A->mem_fd = reinterpret_cast<int (*)(void *)>(dlsym(g_hnumd, "midaMemoryGetFd"));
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
    if (!A->conv_reorder_size || !A->conv_reorder) { fprintf(stderr, "missing reorder symbols\n"); exit(2); }
    need(g_hxnnl, A->activation, "xnnlActivationCreateGraph");
    need(g_hxnnl, A->quantize, "xnnlQuantizeCreateGraph");
    need(g_hxnnl, A->gather, "xnnlGatherCreateGraph");
    need(g_hxnnl, A->concat, "xnnlConcatCreateGraph");
    need(g_hxnnl, A->pad_create, "xnnlPadCreateGraph");
    need(g_hxnnl, A->create_pad_desc, "xnnlCreatePadDescriptor");
    need(g_hxnnl, A->set_pad_desc, "xnnlSetPadDescriptor");
    A->destroy_pad_desc = reinterpret_cast<int (*)(void *)>(dlsym(g_hxnnl, "xnnlDestroyPadDescriptor"));
}

static int env_int(const char *k, int dflt) {
    const char *s = getenv(k);
    return s && *s ? atoi(s) : dflt;
}
static double now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

struct buf_t {
    void *mem = nullptr;
    void *cpu = nullptr;
    uint64_t va = 0;
    uint64_t cap = 0;
    uint64_t bytes = 0;
    std::string name;
    bool allocated = false;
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
    b->cap = bytes;
    b->bytes = bytes;
    b->allocated = true;
    if (!b->cpu || b->va == 0) { fprintf(stderr, "alloc %s: bad cpu/va\n", name); return -1; }
    if (env_int("XNNLC_ALLOC_CLEAN", 1)) {
        if (A->mem_cache_start) A->mem_cache_start(b->mem);
        if (A->mem_cache_end) A->mem_cache_end(b->mem);
    }
    return 0;
}

static int buf_write(buf_t &b, const void *src, size_t n) {
    if (A->mem_cache_start) A->mem_cache_start(b.mem);
    if (src) memcpy(b.cpu, src, n); else memset(b.cpu, 0, n);
    if (A->mem_cache_end) A->mem_cache_end(b.mem);
    return 0;
}

static int buf_zero_range(buf_t &b, uint64_t off, uint64_t n) {
    if (off + n > b.bytes) return -1;
    if (!n) return 0;
    if (A->mem_cache_start) A->mem_cache_start(b.mem);
    memset((uint8_t *)b.cpu + off, 0, (size_t)n);
    if (A->mem_cache_end) A->mem_cache_end(b.mem);
    return 0;
}

// ---------------------------------------------------------------------------
// Plan structures
// ---------------------------------------------------------------------------
struct fg2_tensor {
    uint32_t cls = 0, dtype = 0, C = 0, H = 0, W = 0, buf_id = 0;
    uint64_t off = 0, bytes = 0;
    std::string name;
};
struct fg2_conv {
    int ic = 0, oc = 0, kh = 0, kw = 0, stride = 1, pad = 0, shift = 0, out_dtype = DT_INT8;
    uint32_t woff = 0, wlen = 0, boff = 0, blen = 0;
    int in_t = 0, out_t = 0;
    uint32_t shift_off = 0, shift_len = 0;
    std::string name;
};
struct fg2_op {
    uint32_t kind = 0, a = 0, b = 0, out = 0, p0 = 0, p1 = 0, p2 = 0, p3 = 0;
    uint32_t p4 = 0, p5 = 0, p6 = 0, p7 = 0;
};

struct fg2_plan {
    uint32_t H = 0, W = 0, Hp1 = 0, Wp1 = 0;
    uint32_t input_id = 0, output_id = 0;
    uint32_t nshift = 0, flags = 0;
    uint64_t blob_size = 0;
    uint64_t arena_bytes = 0, zero_off = 0, zero_bytes = 0;
    std::vector<uint16_t> shift_table;
    std::vector<buf_t> bufs;
    std::vector<fg2_tensor> tensors;
    std::vector<fg2_conv> convs;
    std::vector<fg2_op> ops;
    std::vector<uint8_t> blob;
};

static uint32_t rd_u32(const std::vector<uint8_t> &d, size_t &off, bool &ok) {
    if (off + 4 > d.size()) { ok = false; return 0; }
    uint32_t v; memcpy(&v, d.data() + off, 4); off += 4; return v;
}
static uint64_t rd_u64(const std::vector<uint8_t> &d, size_t &off, bool &ok) {
    if (off + 8 > d.size()) { ok = false; return 0; }
    uint64_t v; memcpy(&v, d.data() + off, 8); off += 8; return v;
}
static std::string rd_str(const std::vector<uint8_t> &d, size_t &off, bool &ok) {
    uint32_t n = rd_u32(d, off, ok);
    if (!ok || off + n > d.size()) { ok = false; return std::string(); }
    std::string s((const char *)d.data() + off, n);
    off += n;
    off = (off + 3) & ~(size_t)3;
    if (off > d.size()) ok = false;
    return s;
}

static bool load_fg2_plan(const char *path, fg2_plan &P) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return false; }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> d((size_t)sz);
    if (fread(d.data(), 1, d.size(), f) != d.size()) { fclose(f); return false; }
    fclose(f);
    if (d.size() < 96 || memcmp(d.data(), "XNNLFG4\0", 8) != 0) {
        fprintf(stderr, "bad XNNLFG4 magic/size\n"); return false;
    }
    size_t off = 8; bool ok = true;
    uint32_t ver = rd_u32(d, off, ok);
    P.H = rd_u32(d, off, ok); P.W = rd_u32(d, off, ok);
    P.Hp1 = rd_u32(d, off, ok); P.Wp1 = rd_u32(d, off, ok);
    uint32_t nb = rd_u32(d, off, ok), nt = rd_u32(d, off, ok);
    uint32_t nc = rd_u32(d, off, ok), no = rd_u32(d, off, ok);
    P.input_id = rd_u32(d, off, ok); P.output_id = rd_u32(d, off, ok);
    P.nshift = rd_u32(d, off, ok); P.flags = rd_u32(d, off, ok);
    (void)rd_u32(d, off, ok); // reserved
    P.blob_size = rd_u64(d, off, ok);
    P.arena_bytes = rd_u64(d, off, ok);
    P.zero_off = rd_u64(d, off, ok);
    P.zero_bytes = rd_u64(d, off, ok);
    if (!ok || ver != 4 || off != 96 || nb < 2) {
        fprintf(stderr, "bad XNNLFG4 header\n"); return false;
    }
    P.bufs.resize(nb);
    for (uint32_t i = 0; i < nb; i++) {
        uint32_t id = rd_u32(d, off, ok);
        uint64_t bytes = rd_u64(d, off, ok);
        std::string nm = rd_str(d, off, ok);
        if (!ok || id != i || bytes == 0) { fprintf(stderr, "bad buffer table\n"); return false; }
        P.bufs[i].bytes = bytes;
        P.bufs[i].name = nm;
    }
    P.tensors.resize(nt);
    for (uint32_t i = 0; i < nt; i++) {
        fg2_tensor t;
        uint32_t id = rd_u32(d, off, ok);
        t.cls = rd_u32(d, off, ok); t.dtype = rd_u32(d, off, ok);
        t.C = rd_u32(d, off, ok); t.H = rd_u32(d, off, ok); t.W = rd_u32(d, off, ok);
        t.buf_id = rd_u32(d, off, ok);
        t.off = rd_u64(d, off, ok); t.bytes = rd_u64(d, off, ok);
        t.name = rd_str(d, off, ok);
        if (!ok || id != i || t.buf_id >= nb || t.bytes == 0) {
            fprintf(stderr, "bad tensor table i=%u\n", i); return false;
        }
        if (t.off + t.bytes > P.bufs[t.buf_id].bytes) {
            fprintf(stderr, "tensor %u out of buffer bounds\n", i); return false;
        }
        if (t.buf_id == 0 && t.off + t.bytes > P.blob_size) {
            fprintf(stderr, "const tensor %u out of blob bounds\n", i); return false;
        }
        P.tensors[i] = t;
    }
    P.convs.resize(nc);
    for (uint32_t i = 0; i < nc; i++) {
        fg2_conv c;
        c.ic = rd_u32(d, off, ok); c.oc = rd_u32(d, off, ok);
        c.kh = rd_u32(d, off, ok); c.kw = rd_u32(d, off, ok);
        c.stride = rd_u32(d, off, ok); c.pad = rd_u32(d, off, ok); c.shift = rd_u32(d, off, ok);
        c.out_dtype = rd_u32(d, off, ok);
        c.woff = rd_u32(d, off, ok); c.wlen = rd_u32(d, off, ok);
        c.boff = rd_u32(d, off, ok); c.blen = rd_u32(d, off, ok);
        c.in_t = rd_u32(d, off, ok); c.out_t = rd_u32(d, off, ok);
        c.shift_off = rd_u32(d, off, ok); c.shift_len = rd_u32(d, off, ok);
        c.name = rd_str(d, off, ok);
        if (!ok || (uint32_t)c.in_t >= nt || (uint32_t)c.out_t >= nt ||
            (uint64_t)c.woff + c.wlen > P.blob_size || (uint64_t)c.boff + c.blen > P.blob_size) {
            fprintf(stderr, "bad conv table i=%u\n", i); return false;
        }
        if (c.shift_len && ((uint32_t)c.shift_len != (uint32_t)c.oc)) {
            fprintf(stderr, "conv %u: bad shift_len %u (oc=%d)\n", i, c.shift_len, c.oc); return false;
        }
        P.convs[i] = c;
    }
    P.ops.resize(no);
    for (uint32_t i = 0; i < no; i++) {
        fg2_op o;
        o.kind = rd_u32(d, off, ok); o.a = rd_u32(d, off, ok);
        o.b = rd_u32(d, off, ok); o.out = rd_u32(d, off, ok);
        o.p0 = rd_u32(d, off, ok); o.p1 = rd_u32(d, off, ok);
        o.p2 = rd_u32(d, off, ok); o.p3 = rd_u32(d, off, ok);
        o.p4 = rd_u32(d, off, ok); o.p5 = rd_u32(d, off, ok);
        o.p6 = rd_u32(d, off, ok); o.p7 = rd_u32(d, off, ok);
        if (!ok) { fprintf(stderr, "bad op table\n"); return false; }
        P.ops[i] = o;
    }
    P.shift_table.resize(P.nshift);
    for (uint32_t i = 0; i < P.nshift; i++) {
        if (off + 2 > d.size()) { ok = false; break; }
        uint16_t v; memcpy(&v, d.data() + off, 2); off += 2;
        P.shift_table[i] = v;
    }
    off = (off + 7) & ~(size_t)7;
    if (!ok) { fprintf(stderr, "bad shift table\n"); return false; }
    for (uint32_t i = 0; i < nc; i++) {
        const fg2_conv &c = P.convs[i];
        if (c.shift_len && ((uint64_t)c.shift_off + c.shift_len > P.nshift)) {
            fprintf(stderr, "conv %u: shift range out of table\n", i); return false;
        }
    }
    if (!ok || off + P.blob_size != d.size()) {
        fprintf(stderr, "plan size mismatch off=%zu blob=%llu file=%zu\n", off,
                (unsigned long long)P.blob_size, d.size()); return false;
    }
    if (P.bufs[0].bytes != P.blob_size) {
        fprintf(stderr, "const buffer bytes %llu != blob_size %llu\n",
                (unsigned long long)P.bufs[0].bytes, (unsigned long long)P.blob_size); return false;
    }
    if (P.bufs.size() > 1 && P.bufs[1].bytes != P.arena_bytes) {
        fprintf(stderr, "arena buffer bytes mismatch\n"); return false;
    }
    if (P.zero_bytes && (P.zero_off + P.zero_bytes > P.arena_bytes || P.bufs.size() < 2)) {
        fprintf(stderr, "bad arena zero tail\n"); return false;
    }
    P.blob.assign(d.begin() + off, d.end());
    return true;
}

// ---------------------------------------------------------------------------
// Runtime state
// ---------------------------------------------------------------------------
struct cplan {
    const fg2_conv *cp = nullptr;
    int H = 0, W = 0, IC = 0, OC = 0, KH = 0, KW = 0, S = 1, P = 0;
    int OH = 0, OW = 0;
    int ksize[2], strv[2], padv[4], dilv[2], in_dims[4], w_dims[4], out_dims[4];
    float in_scale = 1.0f, out_scale = 1.0f, ews = 1.0f, ewb = 0.0f, acts = 1.0f, cs = 1.0f, cb = 0.0f;
    int ea[10] = {2, 2, 0, 0, 1, 1, 1, 0, 1, 1};
    std::vector<float> wscale, xs, xb;
    void *cd = nullptr, *di = nullptr, *dw = nullptr, *dout = nullptr, *epl = nullptr, *ep = nullptr;
    buf_t w_buf, sdp_buf;
    int in_t = 0, out_t = 0;
};

struct fg2_rt {
    void *dev = nullptr, *xh = nullptr, *stream = nullptr, *sub = nullptr, *exec = nullptr;
    int l2b = 0x100000;
    fg2_plan P;
    std::vector<cplan> cp;
    std::vector<void *> keep_desc;
    std::vector<void *> keep_pad;
};

static void *mkdesc(fg2_rt &R, const int *dims, int rank, int layout, int dtype, const char *name) {
    void *d = nullptr;
    int rc = A->create_desc(&d);
    if (rc || !d) { fprintf(stderr, "create_desc(%s) -> %d\n", name, rc); return nullptr; }
    rc = A->set_desc(d, dims, (unsigned)rank, layout, dtype, 0, std::string(name));
    if (rc) { fprintf(stderr, "set_desc(%s) -> %d\n", name, rc); return nullptr; }
    R.keep_desc.push_back(d);
    return d;
}

static int tens_dtype_size(int dt) {
    switch (dt) {
        case DT_HALF: case DT_INT16: case DT_UINT16: return 2;
        case DT_FLOAT: case DT_INT32: return 4;
        default: return 1;
    }
}
static void *tva(const fg2_rt &R, const fg2_tensor &t) {
    return (void *)(R.P.bufs[t.buf_id].va + t.off);
}
static void *tcpu(const fg2_rt &R, const fg2_tensor &t) {
    return (uint8_t *)R.P.bufs[t.buf_id].cpu + t.off;
}

static int init_conv(fg2_rt &R, int ci) {
    const fg2_conv &cv = R.P.convs[ci];
    cplan &pl = R.cp[ci];
    pl.cp = &cv;
    const fg2_tensor &tin = R.P.tensors[cv.in_t], &tout = R.P.tensors[cv.out_t];
    int H = (int)tin.H, W = (int)tin.W;
    if (!H || !W || tin.cls != CLS_NHWC || tout.cls != CLS_NHWC) {
        fprintf(stderr, "conv %s: bad input/output tensor\n", cv.name.c_str()); return -1;
    }
    pl.in_t = cv.in_t; pl.out_t = cv.out_t;
    pl.H = H; pl.W = W; pl.IC = cv.ic; pl.OC = cv.oc; pl.KH = cv.kh; pl.KW = cv.kw;
    pl.S = cv.stride; pl.P = cv.pad;
    if ((H + 2 * pl.P - pl.KH) < 0 || (H + 2 * pl.P - pl.KH) % pl.S != 0 ||
        (W + 2 * pl.P - pl.KW) < 0 || (W + 2 * pl.P - pl.KW) % pl.S != 0) {
        fprintf(stderr, "conv %s: shape %dx%d k=%dx%d s=%d p=%d incompatible\n",
                cv.name.c_str(), H, W, pl.KH, pl.KW, pl.S, pl.P);
        return -1;
    }
    pl.OH = (H + 2 * pl.P - pl.KH) / pl.S + 1;
    pl.OW = (W + 2 * pl.P - pl.KW) / pl.S + 1;
    if ((int)tout.H != pl.OH || (int)tout.W != pl.OW || tout.C != (uint32_t)cv.oc) {
        fprintf(stderr, "conv %s: out shape %ux%u C%u != computed %dx%d C%d\n",
                cv.name.c_str(), tout.H, tout.W, tout.C, pl.OH, pl.OW, cv.oc);
        return -1;
    }
    if ((int)tin.C != cv.ic) { fprintf(stderr, "conv %s: in C mismatch\n", cv.name.c_str()); return -1; }
    pl.ksize[0] = cv.kh; pl.ksize[1] = cv.kw;
    pl.strv[0] = cv.stride; pl.strv[1] = cv.stride;
    pl.padv[0] = pl.padv[1] = pl.padv[2] = pl.padv[3] = cv.pad;
    pl.dilv[0] = pl.dilv[1] = 1;
    pl.w_dims[0] = cv.oc; pl.w_dims[1] = cv.kh; pl.w_dims[2] = cv.kw; pl.w_dims[3] = cv.ic;
    pl.wscale.resize(cv.oc);
    pl.xs.resize(cv.oc); pl.xb.resize(cv.oc);
    const int32_t *bp = (const int32_t *)(R.P.blob.data() + cv.boff);
    for (int i = 0; i < cv.oc; i++) {
        int sh = cv.shift_len ? (int)R.P.shift_table[cv.shift_off + i] : cv.shift;
        float ws = ldexpf(1.0f, -sh);
        pl.wscale[i] = ws;
        pl.xs[i] = ws;
        pl.xb[i] = (float)bp[i] * ws;
    }

    A->create_conv_desc(&pl.cd); A->create_desc(&pl.di); A->create_desc(&pl.dw);
    A->create_desc(&pl.dout);
    A->set_conv_desc(pl.cd, 4, pl.ksize, pl.padv, pl.strv, pl.dilv, 1, 0, 0, 0);
    pl.in_dims[0] = 1; pl.in_dims[1] = H; pl.in_dims[2] = W; pl.in_dims[3] = pl.IC;
    pl.out_dims[0] = 1; pl.out_dims[1] = pl.OH; pl.out_dims[2] = pl.OW; pl.out_dims[3] = pl.OC;
    A->set_desc(pl.di, pl.in_dims, 4, LAYOUT_NHWC, (int)tin.dtype, 0, std::string("in"));
    A->set_desc(pl.dw, pl.w_dims, 4, LAYOUT_NHWC, DT_INT8, 0, std::string("w"));
    A->set_desc(pl.dout, pl.out_dims, 4, LAYOUT_NHWC, cv.out_dtype, 0, std::string("out"));
    A->set_quant(pl.di, false, false, &pl.in_scale, nullptr, DT_FLOAT, DT_FLOAT);
    A->set_quant(pl.dw, true, false, pl.wscale.data(), nullptr, DT_FLOAT, DT_FLOAT);
    A->set_quant(pl.dout, false, false, &pl.out_scale, nullptr, DT_FLOAT, DT_FLOAT);
    A->create_epl_desc(&pl.epl); A->create_epl_params(&pl.ep);
    A->set_epl_desc(pl.epl, pl.ea[0], pl.ea[1], pl.ea[2], pl.ea[3], pl.ea[4],
                    pl.ea[5], pl.ea[6], pl.ea[7], pl.ea[8], pl.ea[9]);
    A->set_epl_params(pl.ep, pl.xs.data(), pl.xb.data(), &pl.ews, &pl.ewb, &pl.acts, &pl.cs, &pl.cb);
    uint32_t t1 = 0, t2 = 0;
    int rr = A->conv_reorder_size(pl.cd, pl.di, pl.dw, nullptr, pl.dout, pl.epl, &t1, &t2);
    if (rr != 0 || t1 == 0) {
        fprintf(stderr, "conv %s (out_dtype=%d): reorder_size -> %d t1=%u t2=%u (shape %dx%d)\n",
                cv.name.c_str(), cv.out_dtype, rr, t1, t2, H, W);
        return -1;
    }
    uint32_t ss = t2 ? t2 : 1024u;
    std::vector<uint8_t> wdst(t1, 0xAA), sdp(ss, 0xBB);
    const void *wptr = R.P.blob.data() + cv.woff;
    int rd = A->conv_reorder(pl.cd, pl.di, pl.dw, (void *)wptr, nullptr, nullptr, pl.dout,
                             pl.epl, pl.ep, wdst.data(), sdp.data());
    if (rd != 0) { fprintf(stderr, "conv %s: reorder -> %d\n", cv.name.c_str(), rd); return -1; }
    if (buf_alloc(R.dev, &pl.w_buf, t1, (cv.name + "_w").c_str())) return -1;
    if (buf_alloc(R.dev, &pl.sdp_buf, ss, (cv.name + "_sdp").c_str())) return -1;
    buf_write(pl.w_buf, wdst.data(), t1);
    buf_write(pl.sdp_buf, sdp.data(), ss);
    return 0;
}

static int launch_async(fg2_rt &R) {
    midaLaunchConfig lc; memset(&lc, 0, sizeof lc);
    lc.cu_num = (uint32_t)env_int("O3NPU_CU", 4);
    lc.performance_level = (uint32_t)env_int("O3NPU_PERF", 5);
    lc.ddr_ratio = 1.0f; lc.fw_timeout = (uint32_t)env_int("XNNLFG_TIMEOUT", 10000);
    lc.name = "fsr412_lite_fg4";
    return A->stream_launch(R.exec, &lc, R.stream);
}

static int launch_exec(fg2_rt &R) {
    int lr = launch_async(R);
    int sr = lr == 0 ? A->stream_sync(R.stream) : lr;
    int su = env_int("XNNLFG_SETTLE_US", 0);
    if (su > 0) usleep((useconds_t)su);
    return lr != 0 ? lr : sr;
}

static int build_ops(fg2_rt &R) {
    int flat_layout = env_int("XNNLFG_FLAT_LAYOUT", LAYOUT_NHWC);
    int l2b = env_int("XNNLFG_L2B", R.l2b);
    int max_ops = env_int("XNNLFG_PREFIX", -1);
    for (size_t oi = 0; oi < R.P.ops.size(); oi++) {
        if (max_ops >= 0 && (int)oi >= max_ops) break;
        const fg2_op &op = R.P.ops[oi];
        if (op.kind == OP_CONV) {
            if (op.a >= R.cp.size()) { fprintf(stderr, "op%zu bad conv\n", oi); return -1; }
            cplan &pl = R.cp[op.a];
            const fg2_tensor &tin = R.P.tensors[pl.in_t], &tout = R.P.tensors[pl.out_t];
            int r = A->conv_create(R.xh, R.sub, (uint32_t)l2b, pl.cd, pl.di, tva(R, tin),
                                   pl.dw, (void *)pl.w_buf.va, pl.epl, (void *)pl.sdp_buf.va,
                                   pl.dout, tva(R, tout));
            if (r) { fprintf(stderr, "op%zu conv_create %s -> %d\n", oi, pl.cp->name.c_str(), r); return -1; }
        } else if (op.kind == OP_ACT) {
            const fg2_tensor &ti = R.P.tensors[op.a], &to = R.P.tensors[op.out];
            if (ti.cls != CLS_NHWC || to.cls != CLS_NHWC || !ti.W ||
                ti.C != to.C || ti.H != to.H || ti.W != to.W ||
                ti.dtype != DT_HALF || to.dtype != DT_HALF) {
                fprintf(stderr, "op%zu act bad tensors\n", oi); return -1;
            }
            int dims[4] = {1, (int)ti.H, (int)ti.W, (int)ti.C};
            void *id = mkdesc(R, dims, 4, LAYOUT_NHWC, DT_HALF, "act_in");
            void *od = mkdesc(R, dims, 4, LAYOUT_NHWC, DT_HALF, "act_out");
            if (!id || !od) return -1;
            int r = A->activation(R.xh, R.sub, l2b, id, tva(R, ti), od, tva(R, to),
                                  (int)op.p0, 0);
            if (r) { fprintf(stderr, "op%zu activation -> %d\n", oi, r); return -1; }
        } else if (op.kind == OP_QUANT) {
            const fg2_tensor &ti = R.P.tensors[op.a], &to = R.P.tensors[op.out];
            const fg2_tensor &ts = R.P.tensors[op.p0], &tz = R.P.tensors[op.p1];
            if (ti.cls != CLS_NHWC || to.cls != CLS_NHWC || !ti.W ||
                ti.C != to.C || ti.H != to.H || ti.W != to.W ||
                ti.dtype != DT_HALF || (to.dtype != DT_INT8 && to.dtype != DT_UINT8) ||
                ts.cls != CLS_CONST || tz.cls != CLS_CONST || ts.bytes != 2 || tz.bytes != 1 ||
                tz.dtype != to.dtype) {
                fprintf(stderr, "op%zu quant bad tensors\n", oi); return -1;
            }
            int dims[4] = {1, (int)ti.H, (int)ti.W, (int)ti.C};
            int sdims[1] = {1};
            void *id = mkdesc(R, dims, 4, LAYOUT_NHWC, DT_HALF, "q_in");
            void *od = mkdesc(R, dims, 4, LAYOUT_NHWC, (int)to.dtype, "q_out");
            void *sd = mkdesc(R, sdims, 1, LAYOUT_NHWC, DT_HALF, "q_scale");
            void *zd = mkdesc(R, sdims, 1, LAYOUT_NHWC, (int)to.dtype, "q_zp");
            if (!id || !od || !sd || !zd) return -1;
            int r = A->quantize(R.xh, R.sub, (int)op.p2, (int)op.p3, (int)op.p4,
                                id, tva(R, ti), sd, tva(R, ts), zd, tva(R, tz),
                                od, tva(R, to));
            if (r) { fprintf(stderr, "op%zu quantize -> %d\n", oi, r); return -1; }
        } else if (op.kind == OP_GATHER) {
            const fg2_tensor &td = R.P.tensors[op.a], &ti = R.P.tensors[op.p0];
            const fg2_tensor &to = R.P.tensors[op.out];
            int crow = (int)op.p1, axis = (int)op.p2;
            int esz = tens_dtype_size((int)td.dtype);
            if (crow <= 0 || crow % esz || td.bytes % (uint64_t)crow ||
                ti.cls != CLS_CONST || ti.dtype != DT_INT32 || ti.bytes % 4 ||
                td.dtype != to.dtype) {
                fprintf(stderr, "op%zu gather bad sizes/dtypes\n", oi); return -1;
            }
            uint32_t D = (uint32_t)(td.bytes / crow);
            int row_elems = crow / esz;
            uint32_t K = (uint32_t)(ti.bytes / 4);
            if (to.bytes != (uint64_t)K * crow) {
                fprintf(stderr, "op%zu gather out bytes %llu != K*crow %llu\n", oi,
                        (unsigned long long)to.bytes, (unsigned long long)(uint64_t)K * crow);
                return -1;
            }
            int ddims[2] = {(int)D, row_elems};
            void *dd = mkdesc(R, ddims, 2, flat_layout, (int)td.dtype, "ga_data");
            if (!dd) return -1;
            // HW limit found by ops-graph: single Gather node only writes rows [0,65536)
            // and wraps indices mod 65536; split into K<=65536 chunks with offsets.
            const uint32_t CHUNK = 65536;
            uint64_t id_va = (uint64_t)tva(R, ti), out_va = (uint64_t)tva(R, to);
            for (uint32_t k0 = 0; k0 < K; k0 += CHUNK) {
                uint32_t kc = (K - k0 < CHUNK) ? (K - k0) : CHUNK;
                int idims[1] = {(int)kc};
                int odims[2] = {(int)kc, row_elems};
                void *id = mkdesc(R, idims, 1, LAYOUT_LINEAR, DT_INT32, "ga_ind");
                void *od = mkdesc(R, odims, 2, flat_layout, (int)to.dtype, "ga_out");
                if (!id || !od) return -1;
                int r = A->gather(R.xh, R.sub, axis, dd, (void *)tva(R, td),
                                  id, (void *)(id_va + (uint64_t)k0 * 4),
                                  od, (void *)(out_va + (uint64_t)k0 * crow));
                if (r) { fprintf(stderr, "op%zu gather(k0=%u kc=%u) -> %d\n", oi, k0, kc, r); return -1; }
            }
        } else if (op.kind == OP_CONCAT) {
            const fg2_tensor &ta = R.P.tensors[op.a], &tb = R.P.tensors[op.b];
            const fg2_tensor &to = R.P.tensors[op.out];
            const bool has_c = (op.p1 != 0xFFFFFFFFu);
            const fg2_tensor *tc = has_c ? &R.P.tensors[op.p1] : nullptr;
            int n = has_c ? 3 : 2;
            const fg2_tensor *ins[3] = {&ta, &tb, tc};
            int axis = (int)op.p0;
            if (to.cls != CLS_NHWC || to.dtype != DT_INT8 || (to.C & 3)) {
                fprintf(stderr, "op%zu concat bad output\n", oi); return -1;
            }
            int sumH = 0, sumC = 0;
            for (int i = 0; i < n; i++) {
                const fg2_tensor &ti = *ins[i];
                if (ti.cls != CLS_NHWC || ti.dtype != DT_INT8 || (ti.C & 3) ||
                    ti.W != to.W) {
                    fprintf(stderr, "op%zu concat bad input%d\n", oi, i); return -1;
                }
                sumH += (int)ti.H; sumC += (int)ti.C;
            }
            if (!(axis == 1 && sumH == (int)to.H && sumC == n * (int)to.C) &&
                !(axis == 3 && sumH == n * (int)to.H && sumC == (int)to.C)) {
                fprintf(stderr, "op%zu concat bad axis/shape\n", oi); return -1;
            }
            // int8 concat via rank-2 FLOAT raw-byte views.  Rank-4 large tensors
            // hit the xnnlConcat TMA planner (create rc=2 or FW timeout), while
            // rank-2 selects concatFloat_normal for any size (ops-graph probe).
            int cat_axis;
            int odims[2];
            void *ids[3] = {nullptr, nullptr, nullptr};
            void *iptrs[3] = {nullptr, nullptr, nullptr};
            if (axis == 3) {
                odims[0] = (int)(to.H * to.W); odims[1] = (int)(to.C / 4);
                cat_axis = 1;
            } else {
                odims[0] = (int)to.H; odims[1] = (int)(to.W * (to.C / 4));
                cat_axis = 0;
            }
            // NOTE: descriptor dims arrays must have distinct stack slots per input
            // (in-loop reuse of a single int dims[2] corrupted inputs; set_desc/desc
            // evidently does not deep-copy what it needs beyond the rank-2 values).
            int idims[3][2];
            static const char *in_names[3] = {"cat_a", "cat_b", "cat_c"};
            for (int i = 0; i < n; i++) {
                const fg2_tensor &ti = *ins[i];
                if (axis == 3) {
                    idims[i][0] = (int)(ti.H * ti.W); idims[i][1] = (int)(ti.C / 4);
                } else {
                    idims[i][0] = (int)ti.H; idims[i][1] = (int)(ti.W * (ti.C / 4));
                }
            }
            void *od = mkdesc(R, odims, 2, LAYOUT_NHWC, DT_FLOAT, "cat_out");
            if (!od) return -1;
            for (int i = 0; i < n; i++) {
                ids[i] = mkdesc(R, idims[i], 2, LAYOUT_NHWC, DT_FLOAT, in_names[i]);
                iptrs[i] = tva(R, *ins[i]);
                if (!ids[i]) return -1;
            }
            int arg8 = env_int("XNNLFG3_CONCAT_ARG8", 0);
            int r;
            if (n == 3) {
                // libxnnl 的 3 输入 concat 节点一旦之后还有节点创建，其输出会被破坏
                // （设备实测：n=3 concat 后建任何 conv 节点都会令 concat 输出错误）。
                // 用临时 scratch buffer 拆成两次 2 输入 concat（dev 验证逐字节正确）。
                static std::vector<buf_t> g_cat_scratch;
                g_cat_scratch.push_back(buf_t());
                buf_t &sb = g_cat_scratch.back();
                int sH = (int)(ta.H + tb.H), sC = (int)(ta.C + tb.C);
                uint64_t sbytes = (uint64_t)(axis == 3 ? (uint64_t)to.H * to.W : (uint64_t)sH * to.W * to.C) * (uint64_t)(axis == 3 ? sC : 1);
                char snm[48]; snprintf(snm, sizeof snm, "cat_scratch%zu", oi);
                if (buf_alloc(R.dev, &sb, sbytes, snm)) return -1;
                int s1_odims[2], s1_idims[2][2], s2_tdims[2];
                void *s1_ids[2], *s1_ptrs[2];
                for (int i = 0; i < 2; i++) {
                    const fg2_tensor &ti = (i == 0) ? ta : tb;
                    if (axis == 3) { s1_idims[i][0] = (int)(ti.H * ti.W); s1_idims[i][1] = (int)(ti.C / 4); }
                    else { s1_idims[i][0] = (int)ti.H; s1_idims[i][1] = (int)(ti.W * (ti.C / 4)); }
                    s1_ids[i] = mkdesc(R, s1_idims[i], 2, LAYOUT_NHWC, DT_FLOAT, i == 0 ? "cat_s1a" : "cat_s1b");
                    s1_ptrs[i] = tva(R, ti);
                    if (!s1_ids[i]) return -1;
                }
                if (axis == 3) {
                    s1_odims[0] = (int)(to.H * to.W); s1_odims[1] = (int)(sC / 4);
                    s2_tdims[0] = (int)(to.H * to.W); s2_tdims[1] = (int)(sC / 4);
                } else {
                    s1_odims[0] = sH; s1_odims[1] = (int)odims[1];
                    s2_tdims[0] = sH; s2_tdims[1] = (int)odims[1];
                }
                void *s1_od = mkdesc(R, s1_odims, 2, LAYOUT_NHWC, DT_FLOAT, "cat_s1o");
                void *s2_id = mkdesc(R, s2_tdims, 2, LAYOUT_NHWC, DT_FLOAT, "cat_s2t");
                if (!s1_od || !s2_id) return -1;
                r = A->concat(R.xh, R.sub, cat_axis, s1_od, (void *)sb.va, s1_ids, s1_ptrs, 2, arg8);
                if (r) { fprintf(stderr, "op%zu concat(n3 split1) -> %d\n", oi, r); return -1; }
                void *ids2[2] = {s2_id, ids[2]};
                void *ptrs2[2] = {(void *)sb.va, iptrs[2]};
                r = A->concat(R.xh, R.sub, cat_axis, od, tva(R, to), ids2, ptrs2, 2, arg8);
                if (r) { fprintf(stderr, "op%zu concat(n3 split2) -> %d\n", oi, r); return -1; }
            } else {
                r = A->concat(R.xh, R.sub, cat_axis, od, tva(R, to), ids, iptrs, n, arg8);
                if (r) { fprintf(stderr, "op%zu concat(n=%d) -> %d\n", oi, n, r); return -1; }
            }
        } else if (op.kind == OP_PAD) {
            const fg2_tensor &ti = R.P.tensors[op.a], &to = R.P.tensors[op.out];
            uint32_t padh = op.p0;
            if (ti.cls != CLS_NHWC || to.cls != CLS_NHWC || ti.dtype != DT_HALF ||
                to.dtype != DT_HALF || ti.H + padh != to.H || ti.W != to.W || ti.C != to.C) {
                fprintf(stderr, "op%zu pad bad tensors\n", oi); return -1;
            }
            int idims[4] = {1, (int)ti.H, (int)ti.W, (int)ti.C};
            int odims[4] = {1, (int)to.H, (int)to.W, (int)to.C};
            void *id = mkdesc(R, idims, 4, LAYOUT_NHWC, DT_HALF, "pad_in");
            void *od = mkdesc(R, odims, 4, LAYOUT_NHWC, DT_HALF, "pad_out");
            if (!id || !od) return -1;
            void *pd = nullptr;
            int r = A->create_pad_desc(&pd);
            if (r || !pd) { fprintf(stderr, "op%zu create_pad_desc -> %d\n", oi, r); return -1; }
            int64_t pads[2] = {0, (int64_t)padh};
            int64_t axes[1] = {1};
            uint16_t zero = 0;
            r = A->set_pad_desc(pd, pads, 2, axes, 1, &zero, 1, 3);
            if (r) { fprintf(stderr, "op%zu set_pad_desc -> %d\n", oi, r); return -1; }
            r = A->pad_create(R.xh, R.sub, pd, id, tva(R, ti), od, tva(R, to));
            if (r) { fprintf(stderr, "op%zu pad_create -> %d\n", oi, r); return -1; }
            R.keep_pad.push_back(pd);
        } else {
            fprintf(stderr, "op%zu unknown kind %u\n", oi, op.kind); return -1;
        }
    }
    return 0;
}

static void *g_perf_dev = nullptr;
static int g_perf_mode = 0;
static int apply_default_perf(void *dev, int mode) {
    if (!A || !A->set_default_perf || !dev) return -1;
    int r = A->set_default_perf((int32_t)mode, dev);
    if (r == 0) { g_perf_dev = dev; g_perf_mode = mode; }
    return r;
}

static int fg2_setup(fg2_rt &R, const char *plan_path, double *t_init,
                     double *t_alloc_out, double *t_re_out, double *t_sub_out,
                     uint64_t *total_bytes_out) {
    double t0 = now_ms();
    if (!load_fg2_plan(plan_path, R.P)) return 2;
    uint32_t H = R.P.H, W = R.P.W, Hp1 = R.P.Hp1, Wp1 = R.P.Wp1;
    uint32_t Hp0 = 2 * Hp1, Wp0 = 2 * Wp1;
    (void)H; (void)W; (void)Wp0;

    load_libs(); bind_api();
    midaDeviceConfig devcfg; memset(&devcfg, 0, sizeof devcfg);
    int rc = A->device_get(&R.dev, 0, &devcfg);
    if (rc || !R.dev) { fprintf(stderr, "midaDeviceGet -> %d\n", rc); return 3; }
    {
        int pm = env_int("O3NPU_DEFPERF", 5);
        if (pm >= 0) {
            int pr = apply_default_perf(R.dev, pm);
            if (pr != 0) fprintf(stderr, "midaDeviceSetDefaultPerformance(%d) -> %d\n", pm, pr);
        }
    }
    rc = A->xcreate(&R.xh, R.dev);
    if (rc || !R.xh) { fprintf(stderr, "xnnlCreate -> %d\n", rc); return 3; }
    midaStreamConfig scfg; memset(&scfg, 0, sizeof scfg); scfg.type = 1;
    rc = A->stream_create(&R.stream, R.dev, &scfg);
    if (rc || !R.stream) { fprintf(stderr, "midaStreamCreate -> %d\n", rc); return 3; }

    double t_alloc0 = now_ms();
    uint64_t total_bytes = 0;
    for (size_t i = 0; i < R.P.bufs.size(); i++) {
        buf_t &b = R.P.bufs[i];
        char nm[48]; snprintf(nm, sizeof nm, "b%zu_%s", i, b.name.c_str());
        if (buf_alloc(R.dev, &b, b.bytes, nm)) return 3;
        if (i > 0 && strncmp(b.name.c_str(), "zero_", 5) == 0)
            buf_write(b, nullptr, (size_t)b.bytes);
        total_bytes += b.bytes;
    }
    if (R.P.bufs.empty() || R.P.blob.size() != R.P.blob_size) {
        fprintf(stderr, "no const buffer or blob size mismatch\n"); return 2;
    }
    buf_write(R.P.bufs[0], R.P.blob.data(), R.P.blob.size());
    if (R.P.zero_bytes) {
        if (buf_zero_range(R.P.bufs[1], R.P.zero_off, R.P.zero_bytes)) {
            fprintf(stderr, "arena zero tail failed\n"); return 3;
        }
    }
    double t_alloc = now_ms() - t_alloc0;

    double t_re0 = now_ms();
    R.cp.resize(R.P.convs.size());
    for (size_t ci = 0; ci < R.P.convs.size(); ci++) {
        if (init_conv(R, (int)ci)) return 4;
    }
    double t_re = now_ms() - t_re0;

    double t_sub0 = now_ms();
    if (A->sub_create(&R.sub, R.dev, nullptr) || !R.sub) { fprintf(stderr, "sub_create failed\n"); return 5; }
    if (build_ops(R)) return 5;
    midaSubgraphExecParams eparams; memset(&eparams, 0, sizeof eparams);
    eparams.l2bSize = (uint32_t)env_int("XNNLFG_L2B", 0);
    eparams.vaSize = (uint32_t)env_int("XNNLFG_VA", 0);
    eparams.regFenceFlag = (uint32_t)env_int("XNNLFG_FENCE", 0);
    if (A->sub_instantiate(&R.exec, R.sub, &eparams) || !R.exec) {
        fprintf(stderr, "sub_instantiate failed\n"); return 5;
    }
    double t_sub = now_ms() - t_sub0;

    const fg2_tensor &tin = R.P.tensors[R.P.input_id], &tout = R.P.tensors[R.P.output_id];
    uint32_t H0 = (H + 3) & ~3u;
    (void)Hp0;
    if (tin.cls != CLS_NHWC || tin.H != H0 || tin.W != W || tin.C != 16 ||
        tin.dtype != DT_INT8 || tin.bytes != (uint64_t)H0 * W * 16 ||
        tout.cls != CLS_NHWC || tout.H != H0 || tout.W != W ||
        tout.C != 16 || tout.dtype != DT_INT8 || tout.bytes != (uint64_t)H0 * W * 16) {
        fprintf(stderr, "input/output tensor shape mismatch\n"); return 2;
    }
    if (t_init) *t_init = now_ms() - t0;
    if (t_alloc_out) *t_alloc_out = t_alloc;
    if (t_re_out) *t_re_out = t_re;
    if (t_sub_out) *t_sub_out = t_sub;
    if (total_bytes_out) *total_bytes_out = total_bytes;
    return 0;
}

static double g_init_alloc = 0, g_init_re = 0, g_init_sub = 0, g_init_total = 0;
static uint64_t g_total_bytes = 0;

/* cache maintenance for CPU access to a tensor: full-buffer ops by default;
 * XNNLFG4_PART=1/2 uses midaMemoryPartCache{Start,End}(mem, off, bytes|off+bytes). */
static int cache_begin(const fg2_tensor &t, buf_t &b, double *dt_out) {
    double t0 = now_ms();
    int pm = env_int("XNNLFG4_PART", 1);
    if (pm && A->part_cache_start && t.off + t.bytes <= b.bytes)
        A->part_cache_start(b.mem, t.off, pm == 2 ? t.off + t.bytes : t.bytes);
    else if (A->mem_cache_start) A->mem_cache_start(b.mem);
    if (dt_out) *dt_out = now_ms() - t0;
    return 0;
}
static int cache_end(const fg2_tensor &t, buf_t &b, double *dt_out) {
    double t0 = now_ms();
    int pm = env_int("XNNLFG4_PART", 1);
    if (pm && A->part_cache_end && t.off + t.bytes <= b.bytes)
        A->part_cache_end(b.mem, t.off, pm == 2 ? t.off + t.bytes : t.bytes);
    else if (A->mem_cache_end) A->mem_cache_end(b.mem);
    if (dt_out) *dt_out = now_ms() - t0;
    return 0;
}

#ifndef XNNLFG2_NO_MAIN
int main(int argc, char **argv) {
    const char *plan_path = nullptr, *in_path = nullptr, *out_path = nullptr;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--plan") && i + 1 < argc) plan_path = argv[++i];
        else if (!strcmp(argv[i], "--input") && i + 1 < argc) in_path = argv[++i];
        else if (!strcmp(argv[i], "--output") && i + 1 < argc) out_path = argv[++i];
        else if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
            fprintf(stderr, "usage: xnnl_fg4_rt --plan P.xfg4 --input in.bin --output out.bin\n");
            return 0;
        } else { fprintf(stderr, "unknown arg %s\n", argv[i]); return 2; }
    }
    if (!plan_path || !in_path || !out_path) {
        fprintf(stderr, "usage: xnnl_fg4_rt --plan P.xfg4 --input in.bin --output out.bin\n");
        return 2;
    }
    fg2_rt R;
    if (fg2_setup(R, plan_path, &g_init_total, &g_init_alloc, &g_init_re, &g_init_sub, &g_total_bytes)) return 2;
    uint32_t H = R.P.H, W = R.P.W, H0 = (H + 3) & ~3u;
    const fg2_tensor &tin = R.P.tensors[R.P.input_id], &tout = R.P.tensors[R.P.output_id];

    size_t want = (size_t)H * W * 16, got = 0;
    std::vector<uint8_t> inbuf(want);
    {
        FILE *fi = fopen(in_path, "rb");
        if (!fi) { perror(in_path); return 1; }
        got = fread(inbuf.data(), 1, want, fi);
        fclose(fi);
        if (got != want) { fprintf(stderr, "short input %zu/%zu\n", got, want); return 1; }
    }
    double t_in0 = now_ms();
    buf_t &bin = R.P.bufs[tin.buf_id];
    int nocache = env_int("XNNLFG4_NOCACHE", 0);
    double t_cs_in = 0, t_ce_in = 0;
    if (!nocache) cache_begin(tin, bin, &t_cs_in);
    uint8_t *tp = (uint8_t *)tcpu(R, tin);
    if (H0 > H) memset(tp + (size_t)H * W * 16, 0, (size_t)(H0 - H) * W * 16);
    for (uint32_t y = 0; y < H; y++)
        memcpy(tp + (size_t)y * W * 16, inbuf.data() + (size_t)y * W * 16, (size_t)W * 16);
    if (!nocache) cache_end(tin, bin, &t_ce_in);
    double t_in = now_ms() - t_in0;

    if (env_int("XNNLFG_DRY", 0)) {
        printf("xnnl_fg4_rt: DRY BUILT bufs=%zu tensors=%zu convs=%zu ops=%zu bytes=%.1f MB "
               "alloc=%.1f re=%.1f sub=%.1f\n", R.P.bufs.size(), R.P.tensors.size(),
               R.P.convs.size(), R.P.ops.size(), g_total_bytes / 1e6, g_init_alloc, g_init_re, g_init_sub);
        return 0;
    }

    double t_run0 = now_ms();
    int lr = launch_exec(R);
    double t_run = now_ms() - t_run0;

    double t_out0 = now_ms();
    std::vector<uint8_t> outbuf(want);
    buf_t &bout = R.P.bufs[tout.buf_id];
    double t_cs_out = 0;
    if (!nocache) cache_begin(tout, bout, &t_cs_out);
    const uint8_t *op = (const uint8_t *)tcpu(R, tout);
    for (uint32_t y = 0; y < H; y++)
        memcpy(outbuf.data() + (size_t)y * W * 16, op + (size_t)y * W * 16, (size_t)W * 16);
    double t_ce_out = 0;
    if (!nocache) cache_end(tout, bout, &t_ce_out);
    double t_out = now_ms() - t_out0;
    if (env_int("XNNLFG4_COPYBENCH", 0)) {
        std::vector<uint8_t> tmp(want);
        double b0 = now_ms();
        for (int r = 0; r < 3; r++) {
            for (uint32_t y = 0; y < H; y++)
                memcpy(tmp.data() + (size_t)y * W * 16, op + (size_t)y * W * 16, (size_t)W * 16);
        }
        printf("copybench: 3x out-copy (no cache op between) %.2f ms total (%.2f ms each)\n",
               now_ms() - b0, (now_ms() - b0) / 3.0);
    }
    {
        FILE *fo = fopen(out_path, "wb");
        if (!fo) { perror(out_path); return 1; }
        fwrite(outbuf.data(), 1, want, fo);
        fclose(fo);
    }
    printf("xnnl_fg4_rt: launch=%d run=%.1f ms | alloc=%.1f re=%.1f sub=%.1f in=%.2f out=%.2f | "
           "init_total=%.1f ms | bufs=%zu tensors=%zu convs=%zu ops=%zu buf=%.1f MB blob=%.2f MB | "
           "H=%u W=%u H0=%u | cs_in=%.2f ce_in=%.2f cs_out=%.2f ce_out=%.2f\n",
           lr, t_run, g_init_alloc, g_init_re, g_init_sub, t_in, t_out,
           g_init_total, R.P.bufs.size(), R.P.tensors.size(), R.P.convs.size(), R.P.ops.size(),
           g_total_bytes / 1e6, R.P.blob.size() / 1e6, H, W, H0,
           t_cs_in, t_ce_in, t_cs_out, t_ce_out);
    if (g_perf_dev) { apply_default_perf(g_perf_dev, 0); g_perf_dev = nullptr; g_perf_mode = 0; }
    return lr == 0 ? 0 : 6;
}
#endif

static fg2_rt *g_api_rt = nullptr;
/* Two independent runtime instances (double-arena zero-copy pipeline): each owns its own
 * mida device/xnnl context, stream, subgraph exec, plan buffers (incl. the dmabuf arena).
 * Only one NPU frame is in flight at any time, so a single "inflight slot" is tracked. */
static fg2_rt *g_inst[2] = {nullptr, nullptr};
static int g_inflight_slot = -1;

extern "C" int xfg2_init_slot(int slot, const char *plan_path) {
    if (slot < 0 || slot > 1) return -1;
    if (g_inst[slot]) return 0;
    fg2_rt *R = new fg2_rt();
    double t_init = 0, ta = 0, tr = 0, ts = 0; uint64_t tb = 0;
    int rc = fg2_setup(*R, plan_path, &t_init, &ta, &tr, &ts, &tb);
    if (rc) { delete R; return rc; }
    if (slot == 0) {
        g_init_total = t_init; g_init_alloc = ta; g_init_re = tr; g_init_sub = ts; g_total_bytes = tb;
        g_api_rt = R;
    }
    g_inst[slot] = R;
    return 0;
}

extern "C" int xfg2_init(const char *plan_path) { return xfg2_init_slot(0, plan_path); }

extern "C" double xfg2_init_ms(void) { return g_init_total; }
extern "C" double xfg2_init_alloc_ms(void) { return g_init_alloc; }
extern "C" uint64_t xfg2_total_bytes(void) { return g_total_bytes; }

extern "C" int xfg2_run(const void *in, void *out, double *run_ms) {
    if (!g_api_rt) return -1;
    fg2_rt &R = *g_api_rt;
    uint32_t H = R.P.H, W = R.P.W;
    const fg2_tensor &tin = R.P.tensors[R.P.input_id], &tout = R.P.tensors[R.P.output_id];
    buf_t &bin = R.P.bufs[tin.buf_id];
    cache_begin(tin, bin, nullptr);
    uint8_t *tp = (uint8_t *)tcpu(R, tin);
    uint32_t H0 = (H + 3) & ~3u;
    if (H0 > H) memset(tp + (size_t)H * W * 16, 0, (size_t)(H0 - H) * W * 16);
    const uint8_t *src = (const uint8_t *)in;
    for (uint32_t y = 0; y < H; y++)
        memcpy(tp + (size_t)y * W * 16, src + (size_t)y * W * 16, (size_t)W * 16);
    cache_end(tin, bin, nullptr);
    double t0 = now_ms();
    int lr = launch_exec(R);
    if (run_ms) *run_ms = now_ms() - t0;
    buf_t &bout = R.P.bufs[tout.buf_id];
    cache_begin(tout, bout, nullptr);
    const uint8_t *op = (const uint8_t *)tcpu(R, tout);
    uint8_t *dst = (uint8_t *)out;
    for (uint32_t y = 0; y < H; y++)
        memcpy(dst + (size_t)y * W * 16, op + (size_t)y * W * 16, (size_t)W * 16);
    cache_end(tout, bout, nullptr);
    return lr;
}

/* ---- split async API: xfg2_submit() stages the input into the arena and
 * launches the subgraph without waiting; xfg2_finish() waits for completion
 * and copies the output tensor out. Same cache/copy/launch ordering as
 * xfg2_run(), so results are bit-identical. Only one op may be in flight. */
static bool g_xfg_inflight = false;

extern "C" int xfg2_submit(const void *in, double *copy_in_ms, double *launch_ms) {
    if (!g_api_rt) return -1;
    if (g_xfg_inflight) return -2;
    fg2_rt &R = *g_api_rt;
    uint32_t H = R.P.H, W = R.P.W;
    const fg2_tensor &tin = R.P.tensors[R.P.input_id];
    buf_t &bin = R.P.bufs[tin.buf_id];
    double t0 = now_ms();
    cache_begin(tin, bin, nullptr);
    uint8_t *tp = (uint8_t *)tcpu(R, tin);
    uint32_t H0 = (H + 3) & ~3u;
    if (H0 > H) memset(tp + (size_t)H * W * 16, 0, (size_t)(H0 - H) * W * 16);
    const uint8_t *src = (const uint8_t *)in;
    for (uint32_t y = 0; y < H; y++)
        memcpy(tp + (size_t)y * W * 16, src + (size_t)y * W * 16, (size_t)W * 16);
    cache_end(tin, bin, nullptr);
    double t1 = now_ms();
    int lr = launch_async(R);
    double t2 = now_ms();
    if (lr == 0) g_xfg_inflight = true;
    if (copy_in_ms) *copy_in_ms = t1 - t0;
    if (launch_ms) *launch_ms = t2 - t1;
    return lr;
}

extern "C" int xfg2_finish(void *out, double *sync_ms, double *copy_out_ms) {
    if (!g_api_rt) return -1;
    if (!g_xfg_inflight) return -3;
    fg2_rt &R = *g_api_rt;
    double t0 = now_ms();
    int sr = A->stream_sync(R.stream);
    int su = env_int("XNNLFG_SETTLE_US", 0);
    if (su > 0) usleep((useconds_t)su);
    double t1 = now_ms();
    uint32_t H = R.P.H, W = R.P.W;
    const fg2_tensor &tout = R.P.tensors[R.P.output_id];
    buf_t &bout = R.P.bufs[tout.buf_id];
    cache_begin(tout, bout, nullptr);
    const uint8_t *op = (const uint8_t *)tcpu(R, tout);
    uint8_t *dst = (uint8_t *)out;
    for (uint32_t y = 0; y < H; y++)
        memcpy(dst + (size_t)y * W * 16, op + (size_t)y * W * 16, (size_t)W * 16);
    cache_end(tout, bout, nullptr);
    double t2 = now_ms();
    g_xfg_inflight = false;
    if (sync_ms) *sync_ms = t1 - t0;
    if (copy_out_ms) *copy_out_ms = t2 - t1;
    return sr;
}

/* Strided host variants: read/write the H x (W*16) active rows from/to a
 * padded host buffer (row y at src + src_off + y*src_stride). Lets the caller
 * skip a compacting extract/pack pass (bit-identical to the compact API). */
extern "C" int xfg2_submit_ex(const void *src, uint32_t src_stride, uint32_t src_off,
                              double *copy_in_ms, double *launch_ms) {
    if (!g_api_rt) return -1;
    if (g_xfg_inflight) return -2;
    fg2_rt &R = *g_api_rt;
    uint32_t H = R.P.H, W = R.P.W;
    const fg2_tensor &tin = R.P.tensors[R.P.input_id];
    buf_t &bin = R.P.bufs[tin.buf_id];
    double t0 = now_ms();
    cache_begin(tin, bin, nullptr);
    uint8_t *tp = (uint8_t *)tcpu(R, tin);
    uint32_t H0 = (H + 3) & ~3u;
    if (H0 > H) memset(tp + (size_t)H * W * 16, 0, (size_t)(H0 - H) * W * 16);
    const uint8_t *sp = (const uint8_t *)src + (size_t)src_off;
    for (uint32_t y = 0; y < H; y++)
        memcpy(tp + (size_t)y * W * 16, sp + (size_t)y * src_stride, (size_t)W * 16);
    cache_end(tin, bin, nullptr);
    double t1 = now_ms();
    int lr = launch_async(R);
    double t2 = now_ms();
    if (lr == 0) g_xfg_inflight = true;
    if (copy_in_ms) *copy_in_ms = t1 - t0;
    if (launch_ms) *launch_ms = t2 - t1;
    return lr;
}

extern "C" int xfg2_finish_ex(void *dst, uint32_t dst_stride, uint32_t dst_off,
                              double *sync_ms, double *copy_out_ms) {
    if (!g_api_rt) return -1;
    if (!g_xfg_inflight) return -3;
    fg2_rt &R = *g_api_rt;
    double t0 = now_ms();
    int sr = A->stream_sync(R.stream);
    int su = env_int("XNNLFG_SETTLE_US", 0);
    if (su > 0) usleep((useconds_t)su);
    double t1 = now_ms();
    uint32_t H = R.P.H, W = R.P.W;
    const fg2_tensor &tout = R.P.tensors[R.P.output_id];
    buf_t &bout = R.P.bufs[tout.buf_id];
    cache_begin(tout, bout, nullptr);
    const uint8_t *op = (const uint8_t *)tcpu(R, tout);
    uint8_t *dp = (uint8_t *)dst + (size_t)dst_off;
    for (uint32_t y = 0; y < H; y++)
        memcpy(dp + (size_t)y * dst_stride, op + (size_t)y * W * 16, (size_t)W * 16);
    cache_end(tout, bout, nullptr);
    double t2 = now_ms();
    g_xfg_inflight = false;
    if (sync_ms) *sync_ms = t1 - t0;
    if (copy_out_ms) *copy_out_ms = t2 - t1;
    return sr;
}

extern "C" bool xfg2_inflight(void) { return g_xfg_inflight; }

/* ---- zero-copy (GPU dmabuf) API: expose the arena dmabuf and split launch/sync
 * from CPU copy/cache maintenance. The caller (GPU) is responsible for ordering:
 * wait for GPU writes to the input tensor before xfg2_submit_zc(), and wait for
 * xfg2_finish_zc() before reading the output tensor from the GPU. No CPU cache
 * operations are performed on the arena in these paths. ---- */
static int get_arena_rt(fg2_rt &R, void **mem, int *fd, uint64_t *arena_bytes,
                        uint64_t *in_off, uint64_t *in_bytes,
                        uint64_t *out_off, uint64_t *out_bytes,
                        uint32_t *H, uint32_t *H0, uint32_t *W) {
    const fg2_tensor &tin = R.P.tensors[R.P.input_id], &tout = R.P.tensors[R.P.output_id];
    if (tin.buf_id != tout.buf_id) return -2;
    if (tin.buf_id >= R.P.bufs.size()) return -2;
    if (!A->mem_fd) return -4;
    buf_t &b = R.P.bufs[tin.buf_id];
    int f = A->mem_fd(b.mem);
    if (f < 0) return -5;
    if (mem) *mem = b.mem;
    if (fd) *fd = f;
    if (arena_bytes) *arena_bytes = b.bytes;
    if (in_off) *in_off = tin.off;
    if (in_bytes) *in_bytes = tin.bytes;
    if (out_off) *out_off = tout.off;
    if (out_bytes) *out_bytes = tout.bytes;
    if (H) *H = R.P.H;
    if (H0) *H0 = (R.P.H + 3) & ~3u;
    if (W) *W = R.P.W;
    return 0;
}

extern "C" int xfg2_get_arena(void **mem, int *fd, uint64_t *arena_bytes,
                              uint64_t *in_off, uint64_t *in_bytes,
                              uint64_t *out_off, uint64_t *out_bytes,
                              uint32_t *H, uint32_t *H0, uint32_t *W) {
    if (!g_api_rt) return -1;
    return get_arena_rt(*g_api_rt, mem, fd, arena_bytes, in_off, in_bytes, out_off, out_bytes, H, H0, W);
}

extern "C" int xfg2_get_arena_slot(int slot, void **mem, int *fd, uint64_t *arena_bytes,
                                   uint64_t *in_off, uint64_t *in_bytes,
                                   uint64_t *out_off, uint64_t *out_bytes,
                                   uint32_t *H, uint32_t *H0, uint32_t *W) {
    if (slot < 0 || slot > 1 || !g_inst[slot]) return -1;
    return get_arena_rt(*g_inst[slot], mem, fd, arena_bytes, in_off, in_bytes, out_off, out_bytes, H, H0, W);
}

static int submit_zc_rt(fg2_rt &R, double *launch_ms) {
    if (g_inflight_slot >= 0) return -2;
    double t0 = now_ms();
    int lr = launch_async(R);
    double t1 = now_ms();
    if (lr == 0) {
        g_xfg_inflight = true;
        g_inflight_slot = (&R == g_inst[0]) ? 0 : 1;
    }
    if (launch_ms) *launch_ms = t1 - t0;
    return lr;
}

static int finish_zc_rt(fg2_rt &R, double *sync_ms) {
    if (g_inflight_slot < 0 || g_inst[g_inflight_slot] != &R) return -3;
    double t0 = now_ms();
    int sr = A->stream_sync(R.stream);
    int su = env_int("XNNLFG_SETTLE_US", 0);
    if (su > 0) usleep((useconds_t)su);
    double t1 = now_ms();
    g_xfg_inflight = false;
    g_inflight_slot = -1;
    if (sync_ms) *sync_ms = t1 - t0;
    return sr;
}

extern "C" int xfg2_submit_zc(double *launch_ms) {
    if (!g_api_rt) return -1;
    return submit_zc_rt(*g_api_rt, launch_ms);
}

extern "C" int xfg2_submit_zc_slot(int slot, double *launch_ms) {
    if (slot < 0 || slot > 1 || !g_inst[slot]) return -1;
    return submit_zc_rt(*g_inst[slot], launch_ms);
}

extern "C" int xfg2_finish_zc(double *sync_ms) {
    if (!g_api_rt) return -1;
    return finish_zc_rt(*g_api_rt, sync_ms);
}

extern "C" int xfg2_finish_zc_slot(int slot, double *sync_ms) {
    if (slot < 0 || slot > 1 || !g_inst[slot]) return -1;
    return finish_zc_rt(*g_inst[slot], sync_ms);
}

extern "C" void xfg2_shutdown(void) {
    if (g_perf_dev) { apply_default_perf(g_perf_dev, 0); g_perf_dev = nullptr; g_perf_mode = 0; }
    delete g_inst[0]; g_inst[0] = nullptr;
    delete g_inst[1]; g_inst[1] = nullptr;
    g_api_rt = nullptr;
    g_xfg_inflight = false;
    g_inflight_slot = -1;
}
