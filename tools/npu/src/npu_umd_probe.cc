// npu_umd_probe.cc — 通过 vendor libNPURuntime_wrapper.so 的 C API 在玄戒 O3 上
// 直接加载并执行 TIM-VX 生成的 NBG（绕过 libovxlib/OpenVX→libGAL→/dev/galcore 的路径）。
// 所有函数均为 libNPURuntime_wrapper.so 导出的 C 符号（NPU release 库，见
// rom/vendor_root/lib64/libNPURuntime_wrapper.so / libNPURuntime.so）。
//
// 逆向依据（2026-12-16，本仓库 notes/npu-fsr4-nbg.md 续）：
//   * Device_Get(Device**, id, DeviceConfig*)        -> npu::umd::Device::Get
//   * Network_Create(Device*, nbg_buf, size, cfg, Network**) -> Network::Create（cfg 为 POD，
//     名字字符串在 cfg+0x3c；其余字段 0 表示默认）
//   * Memory_Alloc(Device*, size, w2, w3, name, Memory**)
//   * Network_SetInput/SetOutput(Network*, idx, Memory*, w3, w4)  （libxnn 传 0,0）
//   * Stream_Create(Device*, Stream**, uint32_t* priority)（libxnn 传 1，且只给 4 字节）
//   * Task_Create(Network** , int count, Task**)（wrapper 内部构造 std::vector<Network*>）
//   * LaunchTaskAsync(Stream*, Task*, cfg)（cfg 前 8 字节为 ptr/count；count=0 -> 空 patch 配置）
//   * Stream_Synchronize(Stream*), Memory_GetPtr(Memory*)
//
// 用法: npu_umd_probe --nbg F.nbg --input in.f16.bin --output out.f16.bin [--out-size N]
#include <cstdio>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>

extern "C" {
int Device_Get(void** dev, uint32_t id, void* cfg);
int Release(void* dev);
int Network_Create(void* dev, void* nbg, uint32_t size, void* cfg, void** net);
int Network_Destroy(void* net);
int Network_GetInputCount(void* net);
int Network_GetOutputCount(void* net);
int Network_GetInputInfo(void* net, uint32_t idx, void* info);
int Network_GetOutputInfo(void* net, uint32_t idx, void* info);
int Network_SetInput(void* net, uint32_t idx, void* mem, uint32_t w3, uint32_t w4);
int Network_SetOutput(void* net, uint32_t idx, void* mem, uint32_t w3, uint32_t w4);
int Memory_Alloc(void* dev, size_t size, uint32_t w2, uint32_t w3, const char* name, void** mem);
void* Memory_GetPtr(void* mem);
int Memory_Free(void* mem);
int Memory_CacheStart(void* mem);
int Memory_CacheEnd(void* mem);
int Stream_Create(void* dev, void** stream, void* cfg);
int Stream_Destroy(void* stream);
int Stream_Synchronize(void* stream);
int Task_Create(void** nets, int count, void** task);
int Task_Destroy(void* task);
int LaunchTaskAsync(void* stream, void* task, void* cfg);
int LaunchTask(void* stream, void* task, void* cfg);
}

static std::vector<uint8_t> read_file(const char* p) {
    FILE* f = fopen(p, "rb");
    if (!f) { fprintf(stderr, "open %s: %s\n", p, strerror(errno)); return {}; }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> d((size_t)n);
    if (n > 0 && fread(d.data(), 1, (size_t)n, f) != (size_t)n) { fclose(f); return {}; }
    fclose(f); return d;
}

static void dump_io_info(const char* tag, const uint8_t* p, size_t n) {
    printf("%s raw:", tag);
    for (size_t i = 0; i + 4 <= n; i += 4) { uint32_t v; memcpy(&v, p + i, 4); printf(" %.2zx=%u", i, v); }
    printf("\n%s ascii:", tag);
    for (size_t i = 0; i < n; ++i) putchar((p[i] >= 32 && p[i] < 127) ? p[i] : '.');
    printf("\n");
}

int main(int argc, char** argv) {
    const char* nbg_path = nullptr; const char* in_path = nullptr; const char* out_path = nullptr;
    size_t out_size = 0, in_size_override = 0;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--nbg") && i + 1 < argc) nbg_path = argv[++i];
        else if (!strcmp(argv[i], "--input") && i + 1 < argc) in_path = argv[++i];
        else if (!strcmp(argv[i], "--output") && i + 1 < argc) out_path = argv[++i];
        else if (!strcmp(argv[i], "--out-size") && i + 1 < argc) out_size = strtoull(argv[++i], nullptr, 0);
        else if (!strcmp(argv[i], "--in-size") && i + 1 < argc) in_size_override = strtoull(argv[++i], nullptr, 0);
    }
    if (!nbg_path || !in_path || !out_path) {
        fprintf(stderr, "usage: %s --nbg F.nbg --input in.f16.bin --output out.f16.bin [--out-size N]\n", argv[0]);
        return 10;
    }
    auto nbg = read_file(nbg_path);
    auto in = read_file(in_path);
    if (nbg.size() < 16) { fprintf(stderr, "bad nbg\n"); return 2; }
    if (in.empty()) { fprintf(stderr, "empty input\n"); return 2; }
    uint32_t ver; memcpy(&ver, nbg.data() + 4, 4);
    printf("probe: nbg=%s bytes=%zu magic=%.4s version=0x%08x\n", nbg_path, nbg.size(),
           (const char*)nbg.data(), ver);
    if (memcmp(nbg.data(), "VPMN", 4) != 0) { fprintf(stderr, "not VPMN\n"); return 2; }
    size_t in_size = in_size_override ? in_size_override : in.size();

    // DeviceConfig+0x10 是一个可选指针：非空时 Device::Get 走 0xc3f4（保存 ptr+8 并返回 0），
    // 为空时走 0xc5a8→C 虚表 slot0（0x10424：open /dev/hpc-heap 后 ioctl 0x80045800，
    // 与内核 hpc_mem_ctrl_ioctl 支持的 0x80105800 不匹配 → EINVAL），实测返回 10。
    // 这里按 libxnn 的做法给一个最小对象（[ptr+8] 指向 8 字节可读内存）。
    uint64_t cap_pair[2] = {0, 0};
    uint64_t cap_obj[2] = {0, (uint64_t)(uintptr_t)cap_pair};
    uint8_t devcfg[0x40] = {0};
    uint64_t cap_ptr = (uint64_t)(uintptr_t)cap_obj;
    memcpy(devcfg + 0x10, &cap_ptr, 8);
    void* dev = nullptr;
    int st = Device_Get(&dev, 0, devcfg);
    printf("Device_Get -> %d dev=%p\n", st, dev);
    if (st != 0 || !dev) return 3;

    uint8_t ncfg[0x100] = {0};
    strcpy((char*)ncfg + 0x3c, "fsr4");
    void* net = nullptr;
    st = Network_Create(dev, nbg.data(), (uint32_t)nbg.size(), ncfg, &net);
    printf("Network_Create -> %d net=%p\n", st, net);
    if (st != 0 || !net) { fprintf(stderr, "Network_Create failed\n"); return 4; }

    int nin = Network_GetInputCount(net), nout = Network_GetOutputCount(net);
    printf("io counts: in=%d out=%d\n", nin, nout);
    for (int i = 0; i < nin && i < 4; ++i) {
        uint8_t info[0x80] = {0};
        int s = Network_GetInputInfo(net, (uint32_t)i, info);
        char t[32]; snprintf(t, sizeof t, "in[%d] st=%d", i, s);
        dump_io_info(t, info, 0x74);
    }
    for (int i = 0; i < nout && i < 4; ++i) {
        uint8_t info[0x80] = {0};
        int s = Network_GetOutputInfo(net, (uint32_t)i, info);
        char t[32]; snprintf(t, sizeof t, "out[%d] st=%d", i, s);
        dump_io_info(t, info, 0x74);
    }
    if (nin < 1 || nout < 1) { fprintf(stderr, "unexpected io counts\n"); return 4; }

    if (!out_size) out_size = in_size;
    void* mem_in = nullptr; void* mem_out = nullptr;
    uint32_t mem_flags = getenv("O1_MEM_FLAGS") ? (uint32_t)strtoul(getenv("O1_MEM_FLAGS"), nullptr, 0) : 0x6u;
    uint32_t mem_align = getenv("O1_MEM_FLAGS2") ? (uint32_t)strtoul(getenv("O1_MEM_FLAGS2"), nullptr, 0) : 0u;
    printf("Memory_Alloc flags=0x%x flags2=0x%x\n", mem_flags, mem_align);
    st = Memory_Alloc(dev, in_size, mem_flags, mem_align, "fsr4_in", &mem_in);
    printf("Memory_Alloc in(%zu) -> %d mem=%p\n", in_size, st, mem_in);
    if (st != 0 || !mem_in) return 5;
    st = Memory_Alloc(dev, out_size, mem_flags, mem_align, "fsr4_out", &mem_out);
    printf("Memory_Alloc out(%zu) -> %d mem=%p\n", out_size, st, mem_out);
    if (st != 0 || !mem_out) return 5;

    void* pin = Memory_GetPtr(mem_in);
    void* pout = Memory_GetPtr(mem_out);
    printf("Memory_GetPtr in=%p out=%p\n", pin, pout);
    if (!pin || !pout) return 5;
    memcpy(pin, in.data(), in.size() < in_size ? in.size() : in_size);
    memset(pout, 0, out_size);
    Memory_CacheEnd(mem_in);      // CPU writes -> device (flush)
    Memory_CacheStart(mem_out);   // device writes -> CPU (invalidate)

    st = Network_SetInput(net, 0, mem_in, 0, 0);
    printf("Network_SetInput(0) -> %d\n", st);
    if (st != 0) return 6;
    st = Network_SetOutput(net, 0, mem_out, 0, 0);
    printf("Network_SetOutput(0) -> %d\n", st);
    if (st != 0) return 6;

    uint32_t prio = 1;
    void* stream = nullptr;
    st = Stream_Create(dev, &stream, &prio);
    printf("Stream_Create(prio=%u) -> %d stream=%p\n", prio, st, stream);
    if (st != 0 || !stream) return 7;
    void* nets[1] = {net};
    void* task = nullptr;
    st = Task_Create(nets, 1, &task);
    printf("Task_Create -> %d task=%p\n", st, task);
    if (st != 0 || !task) return 7;
    uint8_t patch[0x80] = {0};
    st = LaunchTaskAsync(stream, task, patch);
    printf("LaunchTaskAsync -> %d\n", st);
    if (st == 0) {
        st = Stream_Synchronize(stream);
        printf("Stream_Synchronize -> %d\n", st);
    } else {
        st = LaunchTask(stream, task, patch);
        printf("LaunchTask -> %d\n", st);
    }
    Memory_CacheStart(mem_out);   // ensure CPU sees device writes
    std::vector<uint8_t> out(out_size);
    memcpy(out.data(), pout, out_size);
    FILE* f = fopen(out_path, "wb");
    if (!f) { fprintf(stderr, "open out %s: %s\n", out_path, strerror(errno)); return 8; }
    fwrite(out.data(), 1, out.size(), f); fclose(f);
    const uint16_t* h = (const uint16_t*)out.data();
    printf("out[0..3] fp16 bits: %04x %04x %04x %04x (bytes=%zu)\n",
           h[0], h[1], h[2], h[3], out.size());
    printf("DONE st=%d\n", st);
    return st == 0 ? 0 : 9;
}
