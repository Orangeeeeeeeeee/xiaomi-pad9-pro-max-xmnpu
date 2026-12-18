// zerocopy_probe2: cache-coherency variants, compute-shader SSBO access, and
// multi-buffer/offset import tests for mida dmabuf -> Vulkan external memory.
// Build (NDK r27c):
//   $NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android35-clang++ \
//     -std=c++17 -O2 -fPIE -pie -I nx/third_party/Vulkan-Headers/include \
//     -Wl,--dynamic-linker=/system/bin/linker64 -Wl,-rpath,/vendor/lib64:/system/lib64 \
//     tools/npu/src/zerocopy_probe2.cpp -lvulkan -ldl -o tools/npu/out/zerocopy_probe2
// Shader: tools/npu/src/zc/xor_add.comp -> xor_add.spv -> zerocopy_probe2_spv.h
#include <vulkan/vulkan.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <time.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <string>
#include <algorithm>
#include "zerocopy_probe2_spv.h"

static double now_ms() {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}
#define CK(x) do { VkResult _r=(x); if(_r!=VK_SUCCESS){ fprintf(stderr,"[VK FAIL] %s -> %d at line %d\n", #x, (int)_r, __LINE__); } } while(0)

struct Numd {
    void *lib = nullptr;
    int (*device_get)(void **, uint32_t, void *) = nullptr;
    int (*mem_alloc)(void **, void *, uint64_t, uint32_t, uint32_t, const char *) = nullptr;
    int (*mem_free)(void *) = nullptr;
    void *(*mem_ptr)(void *) = nullptr;
    int (*mem_fd)(void *) = nullptr;
    uint64_t (*mem_va)(void *) = nullptr;
    int (*mem_cstart)(void *) = nullptr;
    int (*mem_cend)(void *) = nullptr;
};
template <class T> static bool sym(void *lib, T &fn, const char *name) {
    fn = (T)dlsym(lib, name);
    if (!fn) fprintf(stderr, "missing %s\n", name);
    return fn != nullptr;
}
static bool load_numd(Numd &n) {
    const char *p = getenv("XNUMD_LIB"); if (!p) p = "/vendor/lib64/libxnumd.so";
    n.lib = dlopen(p, RTLD_NOW | RTLD_GLOBAL);
    if (!n.lib) { fprintf(stderr, "dlopen %s: %s\n", p, dlerror()); return false; }
    bool ok = true;
    ok &= sym(n.lib, n.device_get, "midaDeviceGet");
    ok &= sym(n.lib, n.mem_alloc, "midaMemoryAlloc");
    ok &= sym(n.lib, n.mem_free, "midaMemoryFree");
    ok &= sym(n.lib, n.mem_ptr, "midaMemoryGetPtr");
    ok &= sym(n.lib, n.mem_fd, "midaMemoryGetFd");
    sym(n.lib, n.mem_va, "midaMemoryGetDeviceVa");
    sym(n.lib, n.mem_cstart, "midaMemoryCacheStart");
    sym(n.lib, n.mem_cend, "midaMemoryCacheEnd");
    return ok;
}

struct VkCtx {
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue q = VK_NULL_HANDLE;
    uint32_t qf = 0;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
};

static bool init_vk(VkCtx &v) {
    VkApplicationInfo ai{}; ai.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO; ai.pApplicationName = "zerocopy_probe2";
    ai.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo ici{}; ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO; ici.pApplicationInfo = &ai;
    VkResult r = vkCreateInstance(&ici, nullptr, &v.inst);
    if (r) { fprintf(stderr, "vkCreateInstance -> %d\n", r); return false; }
    uint32_t np = 0; vkEnumeratePhysicalDevices(v.inst, &np, nullptr);
    if (!np) { fprintf(stderr, "no physical devices\n"); return false; }
    std::vector<VkPhysicalDevice> pds(np); vkEnumeratePhysicalDevices(v.inst, &np, pds.data());
    v.phys = pds[0];
    VkPhysicalDeviceProperties props; vkGetPhysicalDeviceProperties(v.phys, &props);
    printf("Vulkan device: %s api=%u.%u.%u driver=0x%x\n", props.deviceName,
           VK_VERSION_MAJOR(props.apiVersion), VK_VERSION_MINOR(props.apiVersion), VK_VERSION_PATCH(props.apiVersion), props.driverVersion);
    printf("  limits: minStorageBufferOffsetAlignment=%llu minTexelBufferOffsetAlignment=%llu nonCoherentAtomSize=%llu\n",
           (unsigned long long)props.limits.minStorageBufferOffsetAlignment,
           (unsigned long long)props.limits.minTexelBufferOffsetAlignment,
           (unsigned long long)props.limits.nonCoherentAtomSize);
    uint32_t ne = 0; vkEnumerateDeviceExtensionProperties(v.phys, nullptr, &ne, nullptr);
    std::vector<VkExtensionProperties> exts(ne); vkEnumerateDeviceExtensionProperties(v.phys, nullptr, &ne, exts.data());
    const char *want[] = {"VK_KHR_external_memory", "VK_KHR_external_memory_fd", "VK_EXT_external_memory_dma_buf", nullptr};
    std::vector<const char *> enable;
    for (int i = 0; want[i]; i++) {
        bool found = false;
        for (auto &e : exts) if (!strcmp(e.extensionName, want[i])) { found = true; break; }
        printf("  ext %-40s %s\n", want[i], found ? "YES" : "no");
        if (found) enable.push_back(want[i]);
    }
    float qprio = 1.0f;
    VkDeviceQueueCreateInfo qci{}; qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueCount = 1; qci.pQueuePriorities = &qprio;
    vkGetPhysicalDeviceQueueFamilyProperties(v.phys, &np, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(np); vkGetPhysicalDeviceQueueFamilyProperties(v.phys, &np, qfs.data());
    int chosen = -1;
    for (uint32_t i = 0; i < np; i++) {
        if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && (qfs[i].queueFlags & VK_QUEUE_TRANSFER_BIT)) { chosen = (int)i; break; }
        if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) || (qfs[i].queueFlags & VK_QUEUE_TRANSFER_BIT)) chosen = (int)i;
    }
    if (chosen < 0) { fprintf(stderr, "no queue\n"); return false; }
    v.qf = (uint32_t)chosen; qci.queueFamilyIndex = v.qf;
    VkDeviceCreateInfo dci{}; dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = (uint32_t)enable.size(); dci.ppEnabledExtensionNames = enable.data();
    r = vkCreateDevice(v.phys, &dci, nullptr, &v.dev);
    if (r) { fprintf(stderr, "vkCreateDevice -> %d\n", r); return false; }
    vkGetDeviceQueue(v.dev, v.qf, 0, &v.q);
    VkCommandPoolCreateInfo pci{}; pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO; pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT; pci.queueFamilyIndex = v.qf;
    CK(vkCreateCommandPool(v.dev, &pci, nullptr, &v.pool));
    VkCommandBufferAllocateInfo cbai{}; cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO; cbai.commandPool = v.pool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
    CK(vkAllocateCommandBuffers(v.dev, &cbai, &v.cmd));
    VkFenceCreateInfo fci{}; fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    CK(vkCreateFence(v.dev, &fci, nullptr, &v.fence));
    return true;
}

static void begin_cmd(VkCtx &v) {
    VkCommandBufferBeginInfo bi{}; bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO; bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    CK(vkBeginCommandBuffer(v.cmd, &bi));
}
static VkResult end_submit(VkCtx &v, double *ms = nullptr) {
    CK(vkEndCommandBuffer(v.cmd));
    VkSubmitInfo si{}; si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO; si.commandBufferCount = 1; si.pCommandBuffers = &v.cmd;
    double t0 = now_ms();
    CK(vkResetFences(v.dev, 1, &v.fence));
    VkResult r = vkQueueSubmit(v.q, 1, &si, v.fence);
    if (r) { fprintf(stderr, "vkQueueSubmit -> %d\n", r); return r; }
    r = vkWaitForFences(v.dev, 1, &v.fence, VK_TRUE, 2000000000ULL);
    double t1 = now_ms();
    if (ms) *ms = t1 - t0;
    if (r) fprintf(stderr, "vkWaitForFences -> %d\n", r);
    return r;
}
static void full_barrier(VkCommandBuffer cmd) {
    VkMemoryBarrier mb{}; mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT;
    mb.dstAccessMask = VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
}

struct HostBuf {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void *map = nullptr;
    VkDeviceSize size = 0;
};
static bool alloc_staging(VkCtx &v, HostBuf &h, VkDeviceSize sz) {
    VkBufferCreateInfo bci{}; bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO; bci.size = sz;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT; bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(v.dev, &bci, nullptr, &h.buf)) return false;
    VkMemoryRequirements mr{}; vkGetBufferMemoryRequirements(v.dev, h.buf, &mr);
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(v.phys, &mp);
    uint32_t ti = ~0u;
    VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
        if ((mr.memoryTypeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) { ti = i; break; }
    if (ti == ~0u) return false;
    VkMemoryAllocateInfo mai{}; mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO; mai.allocationSize = mr.size; mai.memoryTypeIndex = ti;
    if (vkAllocateMemory(v.dev, &mai, nullptr, &h.mem)) return false;
    if (vkBindBufferMemory(v.dev, h.buf, h.mem, 0)) return false;
    if (vkMapMemory(v.dev, h.mem, 0, sz, 0, &h.map)) return false;
    h.size = sz;
    return true;
}
static void free_staging(VkCtx &v, HostBuf &h) {
    if (h.map) vkUnmapMemory(v.dev, h.mem);
    if (h.buf) vkDestroyBuffer(v.dev, h.buf, nullptr);
    if (h.mem) vkFreeMemory(v.dev, h.mem, nullptr);
    h = HostBuf{};
}

struct Imp {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize req = 0;
    VkDeviceSize alloc = 0;
    uint32_t type = 0;
    bool dedicated = false;
};
static bool import_fd(VkCtx &v, VkPhysicalDeviceMemoryProperties &mp, int fd, VkDeviceSize buf_size,
                      bool dedicated, VkDeviceSize alloc_override, VkBufferUsageFlags usage, Imp &o, bool verbose = false) {
    VkExternalMemoryBufferCreateInfo embci{}; embci.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
    embci.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    VkBufferCreateInfo bci{}; bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO; bci.pNext = &embci;
    bci.size = buf_size; bci.usage = usage; bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkResult r = vkCreateBuffer(v.dev, &bci, nullptr, &o.buf);
    if (r) { if (verbose) printf("  vkCreateBuffer -> %d\n", r); return false; }
    VkMemoryRequirements mr{}; vkGetBufferMemoryRequirements(v.dev, o.buf, &mr);
    o.req = mr.size;
    VkMemoryFdPropertiesKHR fdp{}; fdp.sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR;
    auto pfnFdProps = (PFN_vkGetMemoryFdPropertiesKHR)vkGetDeviceProcAddr(v.dev, "vkGetMemoryFdPropertiesKHR");
    if (!pfnFdProps) { vkDestroyBuffer(v.dev, o.buf, nullptr); return false; }
    r = pfnFdProps(v.dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, fd, &fdp);
    if (r) { if (verbose) printf("  fdProps -> %d\n", r); vkDestroyBuffer(v.dev, o.buf, nullptr); return false; }
    uint32_t bits = mr.memoryTypeBits & fdp.memoryTypeBits;
    uint32_t ti = ~0u, tifb = ~0u;
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        if (!(bits & (1u << i))) continue;
        if (tifb == ~0u) tifb = i;
        if (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) { ti = i; break; }
    }
    if (ti == ~0u) ti = tifb;
    if (ti == ~0u) { if (verbose) printf("  no type intersection buf=0x%x fd=0x%x\n", mr.memoryTypeBits, fdp.memoryTypeBits); vkDestroyBuffer(v.dev, o.buf, nullptr); return false; }
    o.type = ti;
    VkDeviceSize asz = alloc_override ? alloc_override : mr.size;
    if (asz < mr.size) asz = mr.size;
    int fd2 = dup(fd);
    if (fd2 < 0) { vkDestroyBuffer(v.dev, o.buf, nullptr); return false; }
    VkImportMemoryFdInfoKHR imp{}; imp.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR;
    imp.pNext = nullptr; imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT; imp.fd = fd2;
    VkMemoryDedicatedAllocateInfo ded{}; ded.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO; ded.buffer = o.buf;
    if (dedicated) imp.pNext = &ded;
    VkMemoryAllocateInfo mai{}; mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.pNext = &imp; mai.allocationSize = asz; mai.memoryTypeIndex = ti;
    r = vkAllocateMemory(v.dev, &mai, nullptr, &o.mem);
    if (r) {
        if (verbose) printf("  vkAllocateMemory(ded=%d,size=%llu) -> %d\n", dedicated, (unsigned long long)asz, r);
        close(fd2); vkDestroyBuffer(v.dev, o.buf, nullptr); return false;
    }
    r = vkBindBufferMemory(v.dev, o.buf, o.mem, 0);
    if (r) {
        if (verbose) printf("  vkBindBufferMemory -> %d\n", r);
        vkFreeMemory(v.dev, o.mem, nullptr); vkDestroyBuffer(v.dev, o.buf, nullptr); return false;
    }
    o.alloc = asz; o.dedicated = dedicated;
    if (verbose) printf("  import OK ded=%d req=%llu alloc=%llu type=%u\n", dedicated,
                        (unsigned long long)mr.size, (unsigned long long)asz, ti);
    return true;
}
static void free_imp(VkCtx &v, Imp &i) {
    if (i.buf) vkDestroyBuffer(v.dev, i.buf, nullptr);
    if (i.mem) vkFreeMemory(v.dev, i.mem, nullptr);
    i = Imp{};
}

struct MidaMem {
    void *mem = nullptr;
    void *cpu = nullptr;
    int fd = -1;
    uint64_t va = 0;
};
static bool alloc_mida(Numd &n, void *dev, VkDeviceSize sz, const char *name, MidaMem &m, bool quiet = false) {
    void *mem = nullptr;
    int rc = n.mem_alloc(&mem, dev, sz, 5, 0, name);
    if (rc || !mem) { fprintf(stderr, "midaMemoryAlloc(%s,%llu) -> %d\n", name, (unsigned long long)sz, rc); return false; }
    m.mem = mem; m.cpu = n.mem_ptr(mem); m.fd = n.mem_fd(mem);
    m.va = n.mem_va ? n.mem_va(mem) : 0;
    if (!quiet) printf("  mida alloc %s size=%llu cpu=%p va=0x%llx fd=%d\n", name, (unsigned long long)sz, m.cpu, (unsigned long long)m.va, m.fd);
    return true;
}
static void free_mida(Numd &n, MidaMem &m) { if (m.mem) n.mem_free(m.mem); m = MidaMem{}; }

static inline uint32_t pat(uint32_t i, uint32_t seed) { return 0x9e3779b9u * (i + 1u) ^ seed; }
static inline uint32_t xf(uint32_t x, uint32_t i) { return (x ^ 0x5a5a5a5au) + i * 2654435761u; }

static size_t count_mismatch_pat(const uint32_t *p, size_t nwords, uint32_t seed) {
    size_t bad = 0;
    for (size_t i = 0; i < nwords; i++) if (p[i] != pat((uint32_t)i, seed)) bad++;
    return bad;
}
static size_t count_not_const(const uint32_t *p, size_t nwords, uint32_t c) {
    size_t bad = 0;
    for (size_t i = 0; i < nwords; i++) if (p[i] != c) bad++;
    return bad;
}
static uint32_t warm_read(volatile uint32_t *p, size_t nwords) {
    uint32_t s = 0;
    for (size_t i = 0; i < nwords; i += 16) s += p[i];
    return s;
}

// compute pipeline state
struct Comp {
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
    VkDescriptorPool dp = VK_NULL_HANDLE;
    VkDescriptorSet ds = VK_NULL_HANDLE;
    VkShaderModule sm = VK_NULL_HANDLE;
};
static bool init_compute(VkCtx &v, Comp &c) {
    std::vector<uint32_t> code((g_xor_add_spv_len + 3) / 4, 0);
    memcpy(code.data(), g_xor_add_spv, g_xor_add_spv_len);
    VkShaderModuleCreateInfo smci{}; smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = g_xor_add_spv_len; smci.pCode = code.data();
    if (vkCreateShaderModule(v.dev, &smci, nullptr, &c.sm)) { fprintf(stderr, "shader module failed\n"); return false; }
    VkDescriptorSetLayoutBinding b[2]{};
    for (int i = 0; i < 2; i++) {
        b[i].binding = i; b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        b[i].descriptorCount = 1; b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci{}; dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = 2; dslci.pBindings = b;
    if (vkCreateDescriptorSetLayout(v.dev, &dslci, nullptr, &c.dsl)) { fprintf(stderr, "dsl failed\n"); return false; }
    VkPipelineLayoutCreateInfo plci{}; plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1; plci.pSetLayouts = &c.dsl;
    if (vkCreatePipelineLayout(v.dev, &plci, nullptr, &c.pl)) { fprintf(stderr, "pl failed\n"); return false; }
    VkComputePipelineCreateInfo cpci{}; cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; cpci.stage.module = c.sm; cpci.stage.pName = "main";
    cpci.layout = c.pl;
    VkResult r = vkCreateComputePipelines(v.dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &c.pipe);
    if (r) { fprintf(stderr, "vkCreateComputePipelines -> %d\n", r); return false; }
    VkDescriptorPoolSize ps{}; ps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; ps.descriptorCount = 2;
    VkDescriptorPoolCreateInfo dpci{}; dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 1; dpci.poolSizeCount = 1; dpci.pPoolSizes = &ps;
    if (vkCreateDescriptorPool(v.dev, &dpci, nullptr, &c.dp)) return false;
    VkDescriptorSetAllocateInfo dsai{}; dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = c.dp; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &c.dsl;
    if (vkAllocateDescriptorSets(v.dev, &dsai, &c.ds)) return false;
    return true;
}
static void bind_ssbo(VkCtx &v, Comp &c, VkBuffer a, VkDeviceSize ao, VkDeviceSize ar, VkBuffer b, VkDeviceSize bo, VkDeviceSize br) {
    VkDescriptorBufferInfo bi[2]{};
    bi[0].buffer = a; bi[0].offset = ao; bi[0].range = ar;
    bi[1].buffer = b; bi[1].offset = bo; bi[1].range = br;
    VkWriteDescriptorSet w[2]{};
    for (int i = 0; i < 2; i++) {
        w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; w[i].dstSet = c.ds;
        w[i].dstBinding = i; w[i].descriptorCount = 1;
        w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[i].pBufferInfo = &bi[i];
    }
    vkUpdateDescriptorSets(v.dev, 2, w, 0, nullptr);
}
static void destroy_compute(VkCtx &v, Comp &c) {
    if (c.dp) vkDestroyDescriptorPool(v.dev, c.dp, nullptr);
    if (c.pipe) vkDestroyPipeline(v.dev, c.pipe, nullptr);
    if (c.pl) vkDestroyPipelineLayout(v.dev, c.pl, nullptr);
    if (c.dsl) vkDestroyDescriptorSetLayout(v.dev, c.dsl, nullptr);
    if (c.sm) vkDestroyShaderModule(v.dev, c.sm, nullptr);
    c = Comp{};
}

int main() {
    Numd n;
    if (!load_numd(n)) return 2;
    void *dev = nullptr; uint8_t dcfg[0x40] = {0};
    int rc = n.device_get(&dev, 0, dcfg);
    printf("midaDeviceGet -> %d dev=%p\n", rc, dev);
    if (rc || !dev) return 2;
    VkCtx v;
    if (!init_vk(v)) return 3;
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(v.phys, &mp);

    const VkDeviceSize N = 540ull * 960ull * 16ull;
    const size_t NW = (size_t)(N / 4);
    const VkBufferUsageFlags U = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;

    // ---------------- TEST A: cache sync semantics ----------------
    printf("\n=== TEST A: cache sync semantics (N=%llu B) ===\n", (unsigned long long)N);
    {
        MidaMem m; HostBuf stg{};
        if (!alloc_mida(n, dev, N, "zc_cacheA", m)) return 4;
        if (!alloc_staging(v, stg, N)) return 4;
        Imp imp{};
        if (!import_fd(v, mp, m.fd, N, true, 0, U, imp, true)) return 4;
        uint32_t *cpu = (uint32_t *)m.cpu, *sp = (uint32_t *)stg.map;
        VkBufferCopy bc{}; bc.size = N;

        n.mem_cstart(m.mem); n.mem_cend(m.mem);

        // A1: CPU dirty write (no cache ops) -> GPU reads
        for (size_t i = 0; i < NW; i++) cpu[i] = pat((uint32_t)i, 0x11111111u);
        begin_cmd(v); vkCmdCopyBuffer(v.cmd, imp.buf, stg.buf, 1, &bc); end_submit(v);
        size_t bad = count_mismatch_pat(sp, NW, 0x11111111u);
        printf("A1 CPU-dirty -> GPU copy (no sync): bad=%zu/%zu\n", bad, NW);
        n.mem_cstart(m.mem); n.mem_cend(m.mem);
        begin_cmd(v); vkCmdCopyBuffer(v.cmd, imp.buf, stg.buf, 1, &bc); end_submit(v);
        bad = count_mismatch_pat(sp, NW, 0x11111111u);
        printf("A1b after CacheStart+CacheEnd -> GPU copy: bad=%zu/%zu\n", bad, NW);

        // A1c CacheEnd only
        n.mem_cstart(m.mem); n.mem_cend(m.mem);
        for (size_t i = 0; i < NW; i++) cpu[i] = pat((uint32_t)i, 0x22222222u);
        n.mem_cend(m.mem);
        begin_cmd(v); vkCmdCopyBuffer(v.cmd, imp.buf, stg.buf, 1, &bc); end_submit(v);
        printf("A1c CPU-dirty -> CacheEnd-only -> GPU copy: bad=%zu/%zu\n", count_mismatch_pat(sp, NW, 0x22222222u), NW);

        // A1d CacheStart only
        n.mem_cstart(m.mem);
        begin_cmd(v); vkCmdCopyBuffer(v.cmd, imp.buf, stg.buf, 1, &bc); end_submit(v);
        printf("A1d CPU-dirty -> CacheStart-only -> GPU copy: bad=%zu/%zu\n", count_mismatch_pat(sp, NW, 0x22222222u), NW);
        n.mem_cstart(m.mem); n.mem_cend(m.mem);

        // A2: warm CPU cache with current data, GPU fill new constant, CPU read w/o sync
        warm_read(cpu, NW); // cache lines populated from DDR (should be 0x2222...)
        begin_cmd(v); vkCmdFillBuffer(v.cmd, imp.buf, 0, N, 0xA5A5A5A5u); end_submit(v);
        size_t bad_no = count_not_const(cpu, NW, 0xA5A5A5A5u);
        n.mem_cstart(m.mem);
        size_t bad_cs = count_not_const(cpu, NW, 0xA5A5A5A5u);
        n.mem_cend(m.mem);
        printf("A2 GPU fill 0xA5.. after CPU warm-cache: CPU read no-sync bad=%zu/%zu, after CacheStart bad=%zu/%zu\n", bad_no, NW, bad_cs, NW);

        // A3: GPU copy writes new pattern after CPU warm cache; CPU read w/o sync / after CacheStart
        n.mem_cstart(m.mem); n.mem_cend(m.mem);
        for (size_t i = 0; i < NW; i++) sp[i] = pat((uint32_t)i, 0x33333333u);
        n.mem_cstart(m.mem); n.mem_cend(m.mem); // flush staging path not needed; warm CPU cache of imported (now 0xA5...)
        warm_read(cpu, NW);
        begin_cmd(v); vkCmdCopyBuffer(v.cmd, stg.buf, imp.buf, 1, &bc); end_submit(v);
        bad_no = count_mismatch_pat(cpu, NW, 0x33333333u);
        n.mem_cstart(m.mem);
        bad_cs = count_mismatch_pat(cpu, NW, 0x33333333u);
        n.mem_cend(m.mem);
        printf("A3 GPU copy 0x3333.. after CPU warm-cache: CPU read no-sync bad=%zu/%zu, after CacheStart bad=%zu/%zu\n", bad_no, NW, bad_cs, NW);

        // A4: GPU fill -> CPU read directly when CPU had *not* warmed cache (fresh clean state)
        n.mem_cstart(m.mem); n.mem_cend(m.mem);
        begin_cmd(v); vkCmdFillBuffer(v.cmd, imp.buf, 0, N, 0x5A5A5A5Au); end_submit(v);
        printf("A4 GPU fill 0x5A.. clean CPU cache -> CPU read no-sync bad=%zu/%zu\n", count_not_const(cpu, NW, 0x5A5A5A5Au), NW);

        free_imp(v, imp); free_staging(v, stg); free_mida(n, m);
    }

    // ---------------- TEST B: compute shader SSBO on imported buffers ----------------
    printf("\n=== TEST B: compute shader SSBO read/write imported buffers (N=%llu B) ===\n", (unsigned long long)N);
    {
        MidaMem ma, mb;
        HostBuf stg{};
        if (!alloc_mida(n, dev, N, "zc_cmpA", ma)) return 4;
        if (!alloc_mida(n, dev, N, "zc_cmpB", mb)) return 4;
        Imp ia{}, ib{};
        if (!import_fd(v, mp, ma.fd, N, true, 0, U, ia, true)) return 4;
        if (!import_fd(v, mp, mb.fd, N, true, 0, U, ib, true)) return 4;
        if (!alloc_staging(v, stg, N)) return 4;
        uint32_t *sp = (uint32_t *)stg.map;
        Comp c{};
        if (!init_compute(v, c)) return 4;
        bind_ssbo(v, c, ia.buf, 0, N, ib.buf, 0, N);
        for (size_t i = 0; i < NW; i++) sp[i] = pat((uint32_t)i, 0x44444444u);
        // upload -> barrier -> compute -> barrier -> download in ONE command buffer
        begin_cmd(v);
        VkBufferCopy bc{}; bc.size = N;
        vkCmdCopyBuffer(v.cmd, stg.buf, ia.buf, 1, &bc);
        full_barrier(v.cmd);
        vkCmdBindPipeline(v.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.pipe);
        vkCmdBindDescriptorSets(v.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.pl, 0, 1, &c.ds, 0, nullptr);
        vkCmdDispatch(v.cmd, (uint32_t)((NW + 63) / 64), 1, 1);
        full_barrier(v.cmd);
        vkCmdCopyBuffer(v.cmd, ib.buf, stg.buf, 1, &bc);
        double ms = 0; end_submit(v, &ms);
        size_t bad = 0;
        for (size_t i = 0; i < NW; i++) if (sp[i] != xf(pat((uint32_t)i, 0x44444444u), (uint32_t)i)) bad++;
        printf("B1 upload+compute+download one submit: %.3f ms, bad=%zu/%zu\n", ms, bad, NW);

        // B2: descriptor offsets: A at 4096, B at 8192
        const VkDeviceSize ao = 4096, bo = 8192;
        const size_t nw2 = (size_t)((N - bo) / 4);
        for (size_t i = 0; i < NW; i++) sp[i] = pat((uint32_t)i, 0x55555555u);
        n.mem_cstart(ma.mem); n.mem_cend(ma.mem); n.mem_cstart(mb.mem); n.mem_cend(mb.mem);
        begin_cmd(v);
        vkCmdCopyBuffer(v.cmd, stg.buf, ia.buf, 1, &bc);
        vkCmdFillBuffer(v.cmd, ib.buf, 0, N, 0xCCCCCCCCu);
        full_barrier(v.cmd);
        end_submit(v);
        bind_ssbo(v, c, ia.buf, ao, N - ao, ib.buf, bo, N - bo);
        begin_cmd(v);
        vkCmdBindPipeline(v.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.pipe);
        vkCmdBindDescriptorSets(v.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.pl, 0, 1, &c.ds, 0, nullptr);
        vkCmdDispatch(v.cmd, (uint32_t)((nw2 + 63) / 64), 1, 1);
        full_barrier(v.cmd);
        vkCmdCopyBuffer(v.cmd, ib.buf, stg.buf, 1, &bc);
        end_submit(v, &ms);
        size_t bad_pre = 0, bad2 = 0;
        size_t bo_w = (size_t)(bo / 4), ao_w = (size_t)(ao / 4);
        for (size_t i = 0; i < bo_w; i++) if (sp[i] != 0xCCCCCCCCu) bad_pre++;
        for (size_t i = 0; i < nw2; i++) if (sp[bo_w + i] != xf(pat((uint32_t)(ao_w + i), 0x55555555u), (uint32_t)i)) bad2++;
        printf("B2 desc offsets A=%llu B=%llu: %.3f ms, prefix bad=%zu/%zu, body bad=%zu/%zu\n",
               (unsigned long long)ao, (unsigned long long)bo, ms, bad_pre, bo_w, bad2, nw2);

        // B3: 20x compute timing (full range, no copies)
        bind_ssbo(v, c, ia.buf, 0, N, ib.buf, 0, N);
        double t0 = now_ms();
        for (int it = 0; it < 20; it++) {
            begin_cmd(v);
            vkCmdBindPipeline(v.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.pipe);
            vkCmdBindDescriptorSets(v.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.pl, 0, 1, &c.ds, 0, nullptr);
            vkCmdDispatch(v.cmd, (uint32_t)((NW + 63) / 64), 1, 1);
            end_submit(v);
        }
        double t1 = now_ms();
        printf("B3 20x compute dispatch submit+fence avg %.3f ms (read+write %.1f MB -> %.1f GB/s)\n",
               (t1 - t0) / 20.0, 2.0 * N / 1e6, 2.0 * N / ((t1 - t0) / 20.0 * 1e6));

        // B4: 20x fill from staging->imported copy (transfer BW baseline on same imported buffer)
        double t2 = now_ms();
        for (int it = 0; it < 20; it++) {
            begin_cmd(v);
            vkCmdCopyBuffer(v.cmd, stg.buf, ia.buf, 1, &bc);
            end_submit(v);
        }
        double t3 = now_ms();
        printf("B4 20x GPU copy staging->imported avg %.3f ms (%.1f GB/s one-way)\n",
               (t3 - t2) / 20.0, N / ((t3 - t2) / 20.0 * 1e6));

        destroy_compute(v, c);
        free_imp(v, ia); free_imp(v, ib); free_staging(v, stg);
        free_mida(n, ma); free_mida(n, mb);
    }

    // ---------------- TEST C: import variants ----------------
    printf("\n=== TEST C: import variants ===\n");
    {
        const VkDeviceSize SMALL = 65536;
        MidaMem m;
        if (alloc_mida(n, dev, SMALL, "zc_small", m)) {
            HostBuf stg{};
            alloc_staging(v, stg, SMALL);
            // C1: VkBuffer 4096 smaller than mida allocation (dedicated=1)
            Imp i1{};
            bool ok = import_fd(v, mp, m.fd, 4096, true, 0, U, i1, true);
            printf("C1 buffer 4096 from 64KB dmabuf ded=1: %s\n", ok ? "OK" : "FAIL");
            if (ok) {
                uint32_t *sp = (uint32_t *)stg.map;
                memset(sp, 0, 4096);
                begin_cmd(v);
                vkCmdFillBuffer(v.cmd, i1.buf, 0, 4096, 0x12345678u);
                full_barrier(v.cmd);
                VkBufferCopy bc{}; bc.size = 4096;
                vkCmdCopyBuffer(v.cmd, i1.buf, stg.buf, 1, &bc);
                end_submit(v);
                printf("C1 fill+copy verify bad=%zu/%zu\n", count_not_const(sp, 1024, 0x12345678u), (size_t)1024);
                free_imp(v, i1);
            }
            // C2: non-dedicated import of full 64KB, then bind two buffers at offsets
            Imp i2{};
            ok = import_fd(v, mp, m.fd, SMALL, false, 0, U, i2, true);
            printf("C2 non-dedicated import 64KB: %s\n", ok ? "OK" : "FAIL");
            if (ok) {
                VkBuffer b2 = VK_NULL_HANDLE;
                VkBufferCreateInfo bci{}; bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
                bci.size = 4096; bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT; bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
                VkResult r = vkCreateBuffer(v.dev, &bci, nullptr, &b2);
                VkResult rbind = VK_ERROR_UNKNOWN;
                if (!r) rbind = vkBindBufferMemory(v.dev, b2, i2.mem, 4096);
                printf("C2 bind second buffer at offset 4096: create=%d bind=%d\n", r, rbind);
                if (!rbind) {
                    uint32_t *sp = (uint32_t *)stg.map;
                    memset(sp, 0, SMALL);
                    begin_cmd(v);
                    vkCmdFillBuffer(v.cmd, i2.buf, 0, 4096, 0xAAAAAAAAu);
                    vkCmdFillBuffer(v.cmd, b2, 0, 4096, 0xBBBBBBBBu);
                    full_barrier(v.cmd);
                    VkBufferCopy bc{}; bc.size = SMALL;
                    vkCmdCopyBuffer(v.cmd, i2.buf, stg.buf, 1, &bc);
                    end_submit(v);
                    size_t b0 = count_not_const(sp, 1024, 0xAAAAAAAAu);
                    size_t b1 = count_not_const(sp + 1024, 1024, 0xBBBBBBBBu);
                    printf("C2 dual-buffer fill+copy: off0 bad=%zu/1024, off4096 bad=%zu/1024\n", b0, b1);
                    vkDestroyBuffer(v.dev, b2, nullptr);
                }
                free_imp(v, i2);
            }
            // C3: same fd imported into two separate VkDeviceMemory objects
            Imp a{}, b{};
            bool oka = import_fd(v, mp, m.fd, SMALL, true, 0, U, a, true);
            bool okb = import_fd(v, mp, m.fd, SMALL, true, 0, U, b, true);
            printf("C3 import same fd twice: %d %d\n", oka, okb);
            if (oka && okb) {
                uint32_t *sp = (uint32_t *)stg.map;
                memset(sp, 0, SMALL);
                begin_cmd(v); vkCmdFillBuffer(v.cmd, a.buf, 0, SMALL, 0x77777777u); end_submit(v);
                begin_cmd(v);
                VkBufferCopy bc{}; bc.size = SMALL;
                vkCmdCopyBuffer(v.cmd, b.buf, stg.buf, 1, &bc);
                end_submit(v);
                printf("C3 alias check (second import sees first's fill): bad=%zu/%zu\n", count_not_const(sp, SMALL / 4, 0x77777777u), (size_t)(SMALL / 4));
            }
            if (oka) free_imp(v, a);
            if (okb) free_imp(v, b);
            free_staging(v, stg);
            free_mida(n, m);
        }
    }
    printf("\ndone.\n");
    return 0;
}
