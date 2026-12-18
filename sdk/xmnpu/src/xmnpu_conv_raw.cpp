// xmnpu_conv_raw.cpp - raw-node runner for stock convSplitHW (xnnl conv kernel).
//
// Loads the stock convSplitHW ELF via midaModuleLoadData, builds a single
// mida graph kernel node whose 20 xparams are replayed from a binary template
// produced by conv_dump_to_tpl.py (from a conv_dump_shim log), patches the
// device VAs of the three/four TMA descriptors to our own input/weight/out/sdp
// buffers, instantiates, launches and dumps the output buffer.
//
// Usage:
//   xmnpu_conv_raw --elf FILE --tpl FILE [options]
// Options:
//   --kernel NAME       kernel name (default convSplitHW)
//   --gen-probe1 H,W,C,OC,KH,KW,PAD,STRIDE,dtype   fill in (and w for f16 / w if no --w-file)
//                       with xnnl_conv_probe's deterministic sin() pattern
//   --in-file F / --w-file F / --sdp-file F / --out FILE
//   --in-size N / --w-size N / --out-size N / --sdp-size N
//   --iters N           launch iterations (default 1)
//   --no-patch          keep template VA bytes untouched
//   --lib PATH          libxnumd path (default $XNUMD_LIB or /vendor/lib64/libxnumd.so)
//
// Template format: see tools/npu/scripts/conv_dump_to_tpl.py
// TMA patch: 5-byte device VA at struct offset 0x15 (little endian); param 0=in,
// 1=weight, 2=out, 4=sdp/aux.

#include <dlfcn.h>
#include <time.h>

#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct midaDeviceConfig { uint32_t type, reserved04, mode, flag, count, dsmem_large, power_policy; };
struct midaStreamConfig { uint32_t priority, type; uint8_t drm_protect, pad[3]; };

struct xparam { void *data; uint32_t size; uint32_t type; };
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

template <typename T>
static void need(void *lib, T &fn, const char *name) {
    fn = reinterpret_cast<T>(dlsym(lib, name));
    if (!fn) { fprintf(stderr, "missing symbol %s\n", name); exit(2); }
}
static void load_lib(const char *path) {
    const char *p = path && *path ? path : getenv("XNUMD_LIB");
    if (!p || !*p) p = "/vendor/lib64/libxnumd.so";
    g_hnumd = dlopen(p, RTLD_NOW | RTLD_GLOBAL);
    if (!g_hnumd) { fprintf(stderr, "dlopen %s: %s\n", p, dlerror()); exit(2); }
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
    A->g_exec_destroy = (int (*)(void *))dlsym(g_hnumd, "midaGraphExecDestroy");
    A->g_destroy = (int (*)(void *))dlsym(g_hnumd, "midaGraphDestroy");
    A->mod_unload = (int (*)(void *))dlsym(g_hnumd, "midaModuleUnload");
}

static double now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}
static void die(const char *msg, const std::string &a = std::string()) {
    fprintf(stderr, "error: %s%s%s\n", msg, a.empty() ? "" : " ", a.c_str());
    exit(1);
}
static uint64_t parse_u64(const std::string &s) {
    char *end = nullptr; errno = 0;
    unsigned long long v = strtoull(s.c_str(), &end, 0);
    if (errno || !end || *end) die("bad number", s);
    return v;
}
static std::vector<std::string> split_char(const std::string &s, char sep) {
    std::vector<std::string> out; size_t pos = 0;
    while (true) {
        size_t q = s.find(sep, pos);
        if (q == std::string::npos) { out.push_back(s.substr(pos)); break; }
        out.push_back(s.substr(pos, q - pos)); pos = q + 1;
    }
    return out;
}
static std::vector<uint8_t> read_file(const std::string &path) {
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) die("cannot open", path);
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> v(n > 0 ? n : 0);
    if (n > 0 && fread(v.data(), 1, n, f) != (size_t)n) die("short read", path);
    fclose(f);
    return v;
}
static void write_file(const std::string &path, const uint8_t *p, size_t n) {
    FILE *f = fopen(path.c_str(), "wb");
    if (!f) die("cannot write", path);
    if (n && fwrite(p, 1, n, f) != n) die("short write", path);
    fclose(f);
}
static uint32_t rd32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static void wr32(uint8_t *p, uint32_t v) { memcpy(p, &v, 4); }
static uint16_t rd16(const uint8_t *p) { uint16_t v; memcpy(&v, p, 2); return v; }

struct Param { uint32_t size, type; std::vector<uint8_t> data; };
struct Tpl {
    uint32_t nparam;
    uint32_t dispatch[3], thdblk[3], grid[3], base[3];
    uint32_t shared, subgid, gridid, interleave, traversal;
    std::vector<Param> p;
};
static Tpl load_tpl(const std::string &path) {
    auto b = read_file(path);
    if (b.size() < 16 || memcmp(b.data(), "CRTP", 4) != 0) die("bad tpl magic", path);
    Tpl t{}; size_t o = 4;
    auto take = [&](size_t n) -> const uint8_t * {
        if (o + n > b.size()) die("truncated tpl", path);
        const uint8_t *p = b.data() + o; o += n; return p;
    };
    if (rd32(take(4)) != 1) die("bad tpl version", path);
    t.nparam = rd32(take(4));
    if (t.nparam > 32) die("too many params", path);
    for (int i = 0; i < 3; i++) t.dispatch[i] = rd32(take(4));
    for (int i = 0; i < 3; i++) t.thdblk[i] = rd32(take(4));
    for (int i = 0; i < 3; i++) t.grid[i] = rd32(take(4));
    for (int i = 0; i < 3; i++) t.base[i] = rd32(take(4));
    t.shared = rd32(take(4)); t.subgid = rd32(take(4)); t.gridid = rd32(take(4));
    t.interleave = rd32(take(4)); t.traversal = rd32(take(4));
    (void)take(4);
    t.p.resize(t.nparam);
    for (uint32_t i = 0; i < t.nparam; i++) {
        t.p[i].size = rd32(take(4));
        t.p[i].type = rd32(take(4));
        const uint8_t *d = take(t.p[i].size);
        t.p[i].data.assign(d, d + t.p[i].size);
    }
    return t;
}
static void set_va(uint8_t *b, size_t n, uint64_t va) {
    if (n < 0x1a) return;
    for (int i = 0; i < 5; i++) b[0x15 + i] = (uint8_t)((va >> (8 * i)) & 0xff);
}
static void hexdump(const char *nm, const uint8_t *p, size_t n) {
    printf("  %s(%zuB):", nm, n);
    for (size_t i = 0; i < n; i++) {
        if (i && i % 16 == 0) printf("\n          ");
        printf(" %02x", p[i]);
    }
    printf("\n");
}

struct Buf { void *mem = nullptr; void *cpu = nullptr; uint64_t va = 0, size = 0; };
static Buf alloc_buf(void *dev, const char *name, uint64_t size) {
    Buf b; b.size = (size + 0xfff) & ~0xfffull; if (!b.size) b.size = 0x1000;
    int rc = A->mem_alloc(&b.mem, dev, b.size, 5, 0, name);
    if (rc || !b.mem) die("midaMemoryAlloc", name);
    A->mem_cache_start(b.mem);
    A->mem_cache_end(b.mem);
    b.cpu = A->mem_ptr(b.mem);
    b.va = A->mem_va(b.mem);
    if (!b.cpu || !b.va) die("alloc null ptr", name);
    memset(b.cpu, 0, b.size);
    A->mem_cache_start(b.mem);
    A->mem_cache_end(b.mem);
    printf("alloc %-4s req=%llu alloc=%llu va=0x%llx cpu=%p\n", name,
           (unsigned long long)size, (unsigned long long)b.size, (unsigned long long)b.va, b.cpu);
    return b;
}
static void put_buf(Buf &b, const uint8_t *data, size_t n) {
    size_t m = n < b.size ? n : (size_t)b.size;
    A->mem_cache_start(b.mem);
    memcpy(b.cpu, data, m);
    A->mem_cache_end(b.mem);
}
static std::vector<uint8_t> get_buf(Buf &b) {
    std::vector<uint8_t> v(b.size);
    A->mem_cache_start(b.mem);
    memcpy(v.data(), b.cpu, b.size);
    A->mem_cache_end(b.mem);
    return v;
}

int main(int argc, char **argv) {
    std::string elf_path, tpl_path, kernel = "convSplitHW";
    std::string in_file, w_file, sdp_file, out_path, lib;
    std::string gen; int64_t in_size = -1, w_size = -1, out_size = -1, sdp_size = -1;
    int iters = 1, no_patch = 0;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) die("missing value for", a); return argv[++i]; };
        if (a == "--elf") elf_path = next();
        else if (a == "--tpl") tpl_path = next();
        else if (a == "--kernel") kernel = next();
        else if (a == "--gen-probe1") gen = next();
        else if (a == "--in-file") in_file = next();
        else if (a == "--w-file") w_file = next();
        else if (a == "--sdp-file") sdp_file = next();
        else if (a == "--out") out_path = next();
        else if (a == "--in-size") in_size = (int64_t)parse_u64(next());
        else if (a == "--w-size") w_size = (int64_t)parse_u64(next());
        else if (a == "--out-size") out_size = (int64_t)parse_u64(next());
        else if (a == "--sdp-size") sdp_size = (int64_t)parse_u64(next());
        else if (a == "--iters") iters = (int)parse_u64(next());
        else if (a == "--lib") lib = next();
        else if (a == "--no-patch") no_patch = 1;
        else die("unknown option", a);
    }
    if (elf_path.empty() || tpl_path.empty()) die("need --elf and --tpl");

    int H = 0, W = 0, C = 0, OC = 0, KH = 0, KW = 0, PAD = 0, STRIDE = 1, is_i8 = 0;
    if (!gen.empty()) {
        auto f = split_char(gen, ',');
        if (f.size() != 9) die("bad --gen-probe1 spec", gen);
        H = atoi(f[0].c_str()); W = atoi(f[1].c_str()); C = atoi(f[2].c_str());
        OC = atoi(f[3].c_str()); KH = atoi(f[4].c_str()); KW = atoi(f[5].c_str());
        PAD = atoi(f[6].c_str()); STRIDE = atoi(f[7].c_str());
        is_i8 = (f[8] == "i8");
        if (KW == 0) KW = KH;
        int OH = (H + 2 * PAD - KH) / STRIDE + 1;
        int OW = (W + 2 * PAD - KW) / STRIDE + 1;
        int bpp = is_i8 ? 1 : 2;
        if (in_size < 0) in_size = (int64_t)H * W * C * bpp;
        if (out_size < 0) out_size = (int64_t)OH * OW * OC * bpp;
        if (w_size < 0) w_size = (int64_t)OC * KH * KW * C * bpp;
        printf("gen-probe1: H=%d W=%d C=%d OC=%d KH=%d KW=%d pad=%d stride=%d dtype=%s OH=%d OW=%d "
               "in=%lld w=%lld out=%lld\n", H, W, C, OC, KH, KW, PAD, STRIDE, is_i8 ? "i8" : "f16", OH, OW,
               (long long)in_size, (long long)w_size, (long long)out_size);
    }
    Tpl tpl = load_tpl(tpl_path);
    printf("tpl: nparam=%u dispatch={%u,%u,%u} thdblk={%u,%u,%u} grid={%u,%u,%u} base={%u,%u,%u} "
           "shared=%u subgid=%u gridid=%u il=%u tr=%u\n", tpl.nparam,
           tpl.dispatch[0], tpl.dispatch[1], tpl.dispatch[2], tpl.thdblk[0], tpl.thdblk[1],
           tpl.thdblk[2], tpl.grid[0], tpl.grid[1], tpl.grid[2], tpl.base[0], tpl.base[1],
           tpl.base[2], tpl.shared, tpl.subgid, tpl.gridid, tpl.interleave, tpl.traversal);

    load_lib(lib.c_str());
    bind_api();
    midaDeviceConfig dcfg; memset(&dcfg, 0, sizeof dcfg);
    void *dev = nullptr, *stream = nullptr;
    int rc = A->device_get(&dev, 0, &dcfg);
    printf("midaDeviceGet -> %d dev=%p\n", rc, dev);
    if (rc || !dev) return 3;
    midaStreamConfig scfg; memset(&scfg, 0, sizeof scfg); scfg.type = 1;
    rc = A->stream_create(&stream, dev, &scfg);
    printf("midaStreamCreate -> %d stream=%p\n", rc, stream);
    if (rc || !stream) return 3;

    // Read external files first so the buffer sizes can be expanded to fit them
    // (e.g. the reordered i8 weight blob is larger than the logical weight size).
    auto v_in = in_file.empty() ? std::vector<uint8_t>() : read_file(in_file);
    auto v_w = w_file.empty() ? std::vector<uint8_t>() : read_file(w_file);
    auto v_sdp = sdp_file.empty() ? std::vector<uint8_t>() : read_file(sdp_file);
    if ((int64_t)v_in.size() > in_size) in_size = (int64_t)v_in.size();
    if ((int64_t)v_w.size() > w_size) w_size = (int64_t)v_w.size();
    if ((int64_t)v_sdp.size() > sdp_size) sdp_size = (int64_t)v_sdp.size();
    if (in_size < 0) in_size = 0x1000;
    if (w_size < 0) w_size = 0x1000;
    if (out_size < 0) out_size = 0x1000;
    if (in_size <= 0 || w_size <= 0) die("need --in-size/--w-size or --gen-probe1");
    if (sdp_size > 0 && sdp_size > 1024 * 1024) die("sdp too large");

    // input bytes (probe1 pattern or file)
    std::vector<uint8_t> in_bytes(in_size, 0), w_bytes(w_size, 0), sdp_bytes(sdp_size > 0 ? sdp_size : 0, 0);
    if (!gen.empty()) {
        auto to_h = [](float x) -> uint16_t { _Float16 h = (_Float16)x; uint16_t u; memcpy(&u, &h, sizeof u); return u; };
        size_t in_n = (size_t)H * W * C;
        size_t w_n = (size_t)OC * KH * KW * C;
        if (!is_i8) {
            for (size_t i = 0; i < in_n && i * 2 + 2 <= in_bytes.size(); i++) {
                float f = sinf((float)i * 0.7f); uint16_t h = to_h(f); memcpy(&in_bytes[i * 2], &h, 2);
            }
            for (size_t i = 0; i < w_n && i * 2 + 2 <= w_bytes.size(); i++) {
                float f = sinf((float)i * 1.3f + 0.5f) * 0.5f; uint16_t h = to_h(f); memcpy(&w_bytes[i * 2], &h, 2);
            }
        } else {
            for (size_t i = 0; i < in_n && i < in_bytes.size(); i++) {
                int8_t q = (int8_t)lrintf(sinf((float)i * 0.7f) * 32.0f); in_bytes[i] = (uint8_t)q;
            }
            if (w_file.empty()) {
                for (size_t i = 0; i < w_n && i < w_bytes.size(); i++) {
                    int8_t q = (int8_t)lrintf(sinf((float)i * 1.3f + 0.5f) * 0.5f * 64.0f); w_bytes[i] = (uint8_t)q;
                }
            }
        }
    }
    if (!in_file.empty()) { size_t m = v_in.size() < in_bytes.size() ? v_in.size() : in_bytes.size(); memcpy(in_bytes.data(), v_in.data(), m); printf("in-file %s (%zu B, used %zu)\n", in_file.c_str(), v_in.size(), m); }
    if (!w_file.empty()) { size_t m = v_w.size() < w_bytes.size() ? v_w.size() : w_bytes.size(); memcpy(w_bytes.data(), v_w.data(), m); printf("w-file %s (%zu B, used %zu)\n", w_file.c_str(), v_w.size(), m); }
    if (!sdp_file.empty()) { size_t m = v_sdp.size() < sdp_bytes.size() ? v_sdp.size() : sdp_bytes.size(); memcpy(sdp_bytes.data(), v_sdp.data(), m); printf("sdp-file %s (%zu B, used %zu)\n", sdp_file.c_str(), v_sdp.size(), m); }

    Buf bin = alloc_buf(dev, "in", in_bytes.size());
    put_buf(bin, in_bytes.data(), in_bytes.size());
    Buf bw = alloc_buf(dev, "w", w_bytes.size());
    put_buf(bw, w_bytes.data(), w_bytes.size());
    Buf bout = alloc_buf(dev, "out", (size_t)out_size);
    Buf bsdp; bool has_sdp = sdp_size > 0;
    if (has_sdp) { bsdp = alloc_buf(dev, "sdp", sdp_bytes.size()); put_buf(bsdp, sdp_bytes.data(), sdp_bytes.size()); }

    // ---- load ELF + get function ----------------------------------------
    auto elf = read_file(elf_path);
    void *mod = nullptr, *fn = nullptr;
    rc = A->mod_load(&mod, dev, elf.data(), (uint32_t)elf.size());
    printf("midaModuleLoadData(%s, %zu B) -> %d mod=%p\n", elf_path.c_str(), elf.size(), rc, mod);
    if (rc || !mod) return 4;
    rc = A->mod_fn(&fn, mod, kernel.c_str());
    printf("midaModuleGetFunction(%s) -> %d fn=%p\n", kernel.c_str(), rc, fn);
    if (rc || !fn) return 4;

    // ---- build params from template, patch VAs ---------------------------
    std::vector<xparam> xps(tpl.nparam);
    for (uint32_t i = 0; i < tpl.nparam; i++) {
        xps[i].data = tpl.p[i].data.data();
        xps[i].size = tpl.p[i].size;
        xps[i].type = tpl.p[i].type;
    }
    printf("xparams after tpl load:\n");
    for (int i = 0; i < 5 && i < (int)tpl.nparam; i++) {
        char nm[16]; snprintf(nm, sizeof nm, "s%d", i); hexdump(nm, tpl.p[i].data.data(), tpl.p[i].size);
    }
    for (int i = 5; i < (int)tpl.nparam; i++) {
        if (tpl.p[i].size == 4) printf("  p[%02d]=%u(0x%x)", i, rd32(tpl.p[i].data.data()), rd32(tpl.p[i].data.data()));
    }
    printf("\n");
    if (!no_patch) {
        set_va(tpl.p[0].data.data(), tpl.p[0].data.size(), bin.va);
        set_va(tpl.p[1].data.data(), tpl.p[1].data.size(), bw.va);
        set_va(tpl.p[2].data.data(), tpl.p[2].data.size(), bout.va);
        if (has_sdp && tpl.p.size() > 4 && tpl.p[4].data.size() >= 0x1a)
            set_va(tpl.p[4].data.data(), tpl.p[4].data.size(), bsdp.va);
        printf("patched VA: p0=in(0x%llx) p1=w(0x%llx) p2=out(0x%llx) p4=%s\n",
               (unsigned long long)bin.va, (unsigned long long)bw.va, (unsigned long long)bout.va,
               has_sdp ? "sdp" : "unchanged");
    }

    // ---- graph ------------------------------------------------------------
    xnode xn; memset(&xn, 0, sizeof xn);
    for (int i = 0; i < 3; i++) {
        xn.dispatchDim[i] = tpl.dispatch[i];
        xn.thdblkDim[i] = tpl.thdblk[i];
        xn.gridDim[i] = tpl.grid[i];
        xn.baseThdblkId[i] = tpl.base[i];
    }
    xn.sharedMemBytes = tpl.shared;
    xn.func = fn;
    xn.params = xps.data();
    xn.subGridId = tpl.subgid; xn.gridId = tpl.gridid;
    xn.interleave = tpl.interleave; xn.traversal = tpl.traversal;

    void *graph = nullptr, *node = nullptr, *exec = nullptr;
    rc = A->g_create(&graph, dev);
    printf("midaGraphCreate -> %d graph=%p\n", rc, graph);
    if (rc || !graph) return 5;
    rc = A->g_add(&node, graph, nullptr, 0, &xn);
    printf("midaGraphAddKernelNode -> %d node=%p\n", rc, node);
    if (rc || !node) { if (A->g_destroy) A->g_destroy(graph); return 5; }
    double t0 = now_ms();
    rc = A->g_inst(&exec, graph);
    printf("midaGraphInstantiate -> %d exec=%p (%.2f ms)\n", rc, exec, now_ms() - t0);
    if (rc || !exec) { if (A->g_destroy) A->g_destroy(graph); return 6; }

    int fail = 0;
    for (int it = 0; it < iters; it++) {
        double l0 = now_ms();
        int lrc = A->g_launch(exec, nullptr, stream);
        int src = lrc == 0 ? A->stream_sync(stream) : lrc;
        int drc = (lrc == 0 && src == 0) ? A->dev_sync(dev) : (src ? src : lrc);
        printf("iter %d: LaunchGraphAsync=%d StreamSync=%d DeviceSync=%d (%.3f ms)\n", it, lrc, src, drc, now_ms() - l0);
        if (lrc || src || drc) { fail = 1; break; }
    }

    auto outv = get_buf(bout);
    size_t show = outv.size() < 64 ? outv.size() : 64;
    printf("out first %zu bytes:", show);
    for (size_t i = 0; i < show; i++) printf(" %02x", outv[i]);
    printf("\n");
    if (!out_path.empty()) { write_file(out_path, outv.data(), outv.size()); printf("wrote %s (%zu B)\n", out_path.c_str(), outv.size()); }
    if (has_sdp) {
        auto sv = get_buf(bsdp);
        printf("sdp first 32 bytes:");
        for (size_t i = 0; i < 32 && i < sv.size(); i++) printf(" %02x", sv[i]);
        printf("\n");
    }
    printf("RESULT %s\n", fail ? "fail" : "ok");

    if (A->g_exec_destroy) A->g_exec_destroy(exec);
    if (A->g_destroy) A->g_destroy(graph);
    if (A->mod_unload) A->mod_unload(mod);
    A->mem_free(bin.mem); A->mem_free(bw.mem); A->mem_free(bout.mem);
    if (has_sdp) A->mem_free(bsdp.mem);
    return fail ? 8 : 0;
}
