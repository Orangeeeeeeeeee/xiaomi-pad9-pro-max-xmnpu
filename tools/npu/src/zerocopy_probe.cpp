// zerocopy_probe: feasibility probe for mida dmabuf <-> Vulkan external memory import
// build: aarch64-linux-android35-clang++ -std=c++17 -O2 -fPIE -pie -I nx/third_party/Vulkan-Headers/include ... -lvulkan -ldl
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

static double now_ms() {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}
#define CK(x) do { VkResult _r=(x); if(_r!=VK_SUCCESS){ fprintf(stderr,"[VK FAIL] %s -> %d at line %d\n", #x, (int)_r, __LINE__); } } while(0)

struct Numd {
    void *lib = nullptr;
    int (*device_get)(void **, uint32_t, void *) = nullptr;
    int (*device_release)(void *) = nullptr;
    int (*mem_alloc)(void **, void *, uint64_t, uint32_t, uint32_t, const char *) = nullptr;
    int (*mem_free)(void *) = nullptr;
    void *(*mem_ptr)(void *) = nullptr;
    int (*mem_fd)(void *) = nullptr;
    uint64_t (*mem_va)(void *) = nullptr;
    uint64_t (*mem_size)(void *) = nullptr;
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
    ok &= sym(n.lib, n.device_release, "midaDeviceRelease");
    ok &= sym(n.lib, n.mem_alloc, "midaMemoryAlloc");
    ok &= sym(n.lib, n.mem_free, "midaMemoryFree");
    ok &= sym(n.lib, n.mem_ptr, "midaMemoryGetPtr");
    ok &= sym(n.lib, n.mem_fd, "midaMemoryGetFd");
    sym(n.lib, n.mem_va, "midaMemoryGetDeviceVa");
    sym(n.lib, n.mem_size, "midaMemorySize");
    sym(n.lib, n.mem_cstart, "midaMemoryCacheStart");
    sym(n.lib, n.mem_cend, "midaMemoryCacheEnd");
    return ok;
}

static const char *res_name(VkResult r) {
    switch (r) {
        case VK_SUCCESS: return "SUCCESS";
        case VK_ERROR_OUT_OF_HOST_MEMORY: return "OUT_OF_HOST_MEMORY";
        case VK_ERROR_OUT_OF_DEVICE_MEMORY: return "OUT_OF_DEVICE_MEMORY";
        case VK_ERROR_INITIALIZATION_FAILED: return "INITIALIZATION_FAILED";
        case VK_ERROR_EXTENSION_NOT_PRESENT: return "EXTENSION_NOT_PRESENT";
        case VK_ERROR_FEATURE_NOT_PRESENT: return "FEATURE_NOT_PRESENT";
        case VK_ERROR_INVALID_EXTERNAL_HANDLE: return "INVALID_EXTERNAL_HANDLE";
        case VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS: return "INVALID_OPAQUE_CAPTURE_ADDRESS";
        default: return "OTHER";
    }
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

static void print_mem_props(VkPhysicalDevice phys, const VkPhysicalDeviceMemoryProperties &mp) {
    printf("Vulkan memory heaps=%u types=%u\n", mp.memoryHeapCount, mp.memoryTypeCount);
    for (uint32_t h = 0; h < mp.memoryHeapCount; h++)
        printf("  heap[%u] size=%.1f MB flags=0x%x\n", h, mp.memoryHeaps[h].size / 1048576.0, mp.memoryHeaps[h].flags);
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
        printf("  type[%u] heap=%u flags=0x%x (%s%s%s%s)\n", i, mp.memoryTypes[i].heapIndex, mp.memoryTypes[i].propertyFlags,
               (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) ? "DEVICE_LOCAL " : "",
               (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) ? "HOST_VISIBLE " : "",
               (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) ? "HOST_COHERENT " : "",
               (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) ? "HOST_CACHED " : "");
}

static bool init_vk(VkCtx &v, bool verbose) {
    VkApplicationInfo ai{}; ai.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO; ai.pApplicationName = "zerocopy_probe";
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
    uint32_t ne = 0; vkEnumerateDeviceExtensionProperties(v.phys, nullptr, &ne, nullptr);
    std::vector<VkExtensionProperties> exts(ne); vkEnumerateDeviceExtensionProperties(v.phys, nullptr, &ne, exts.data());
    const char *want[] = {"VK_KHR_external_memory", "VK_KHR_external_memory_fd", "VK_KHR_external_memory_capabilities",
                          "VK_EXT_external_memory_dma_buf", "VK_EXT_external_memory_host", "VK_KHR_external_memory_win32",
                          "VK_ANDROID_external_memory_android_hardware_buffer", "VK_KHR_buffer_device_address",
                          "VK_KHR_synchronization2", "VK_KHR_timeline_semaphore", "VK_EXT_memory_budget", nullptr};
    std::vector<const char *> enable;
    for (int i = 0; want[i]; i++) {
        bool found = false;
        for (auto &e : exts) if (!strcmp(e.extensionName, want[i])) { found = true; break; }
        printf("  ext %-48s %s\n", want[i], found ? "YES" : "no");
        if (found && (strcmp(want[i], "VK_KHR_external_memory") == 0 ||
                      strcmp(want[i], "VK_KHR_external_memory_fd") == 0 ||
                      strcmp(want[i], "VK_EXT_external_memory_dma_buf") == 0))
            enable.push_back(want[i]);
    }
    if (verbose) {
        printf("  all %u extensions:\n", ne);
        for (auto &e : exts) printf("    %s\n", e.extensionName);
    }
    float qprio = 1.0f;
    VkDeviceQueueCreateInfo qci{}; qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueCount = 1; qci.pQueuePriorities = &qprio;
    vkGetPhysicalDeviceQueueFamilyProperties(v.phys, &np, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(np); vkGetPhysicalDeviceQueueFamilyProperties(v.phys, &np, qfs.data());
    int chosen = -1;
    for (uint32_t i = 0; i < np; i++) {
        if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) || (qfs[i].queueFlags & VK_QUEUE_TRANSFER_BIT) || (qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) { chosen = (int)i; break; }
    }
    if (chosen < 0) { fprintf(stderr, "no queue\n"); return false; }
    v.qf = (uint32_t)chosen; qci.queueFamilyIndex = v.qf;
    VkDeviceCreateInfo dci{}; dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = (uint32_t)enable.size(); dci.ppEnabledExtensionNames = enable.data();
    r = vkCreateDevice(v.phys, &dci, nullptr, &v.dev);
    if (r) { fprintf(stderr, "vkCreateDevice -> %d (%s)\n", r, res_name(r)); return false; }
    vkGetDeviceQueue(v.dev, v.qf, 0, &v.q);
    VkCommandPoolCreateInfo pci{}; pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO; pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT; pci.queueFamilyIndex = v.qf;
    CK(vkCreateCommandPool(v.dev, &pci, nullptr, &v.pool));
    VkCommandBufferAllocateInfo cbai{}; cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO; cbai.commandPool = v.pool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
    CK(vkAllocateCommandBuffers(v.dev, &cbai, &v.cmd));
    VkFenceCreateInfo fci{}; fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    CK(vkCreateFence(v.dev, &fci, nullptr, &v.fence));
    return true;
}

static bool pick_mem_type(VkPhysicalDeviceMemoryProperties mp, uint32_t bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid, uint32_t *out) {
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        if (!(bits & (1u << i))) continue;
        if ((mp.memoryTypes[i].propertyFlags & want) != want) continue;
        if ((mp.memoryTypes[i].propertyFlags & avoid) != 0) continue;
        *out = i; return true;
    }
    return false;
}

struct Buf {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    VkDeviceSize alloc_size = 0;
    uint32_t type = 0;
    bool dedicated = false;
};
static void destroy_buf(VkCtx &v, Buf &b) {
    if (b.buf) vkDestroyBuffer(v.dev, b.buf, nullptr);
    if (b.mem) vkFreeMemory(v.dev, b.mem, nullptr);
    b = Buf{};
}
static bool alloc_host_buf(VkCtx &v, const VkPhysicalDeviceMemoryProperties &mp, Buf &b, VkDeviceSize sz, bool cached, VkBufferUsageFlags usage) {
    VkBufferCreateInfo bci{}; bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO; bci.size = sz; bci.usage = usage; bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkResult r = vkCreateBuffer(v.dev, &bci, nullptr, &b.buf);
    if (r) { fprintf(stderr, "host vkCreateBuffer -> %d\n", r); return false; }
    VkMemoryRequirements mr{}; vkGetBufferMemoryRequirements(v.dev, b.buf, &mr);
    VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | (cached ? VK_MEMORY_PROPERTY_HOST_CACHED_BIT : VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    uint32_t ti = 0;
    if (!pick_mem_type(mp, mr.memoryTypeBits, want, 0, &ti)) {
        if (!pick_mem_type(mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0, &ti)) { fprintf(stderr, "no host mem type\n"); return false; }
    }
    VkMemoryAllocateInfo mai{}; mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO; mai.allocationSize = mr.size; mai.memoryTypeIndex = ti;
    r = vkAllocateMemory(v.dev, &mai, nullptr, &b.mem);
    if (r) { fprintf(stderr, "host vkAllocateMemory -> %d\n", r); return false; }
    r = vkBindBufferMemory(v.dev, b.buf, b.mem, 0);
    if (r) { fprintf(stderr, "host vkBindBufferMemory -> %d\n", r); return false; }
    b.size = sz; b.alloc_size = mr.size; b.type = ti;
    return true;
}

// Import mida dmabuf into a VkBuffer; tries dedicated first, then non-dedicated, and allocationSize variants.
static bool import_mida(VkCtx &v, const VkPhysicalDeviceMemoryProperties &mp, void *hnumd, Numd &n,
                        void *mida_mem, int fd, VkDeviceSize mida_req_size, VkBufferUsageFlags usage, Buf &out, bool verbose) {
    VkPhysicalDeviceExternalBufferInfo ebi{}; ebi.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO;
    ebi.usage = usage; ebi.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    VkExternalBufferProperties ebp{}; ebp.sType = VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES;
    vkGetPhysicalDeviceExternalBufferProperties(v.phys, &ebi, &ebp);
    if (verbose) {
        printf("  externalBufferProperties: compatibleHandles=0x%x features=0x%x\n",
               ebp.externalMemoryProperties.compatibleHandleTypes, ebp.externalMemoryProperties.externalMemoryFeatures);
        printf("    importable=%d exportable=%d dedicatedOnly=%d\n",
               !!(ebp.externalMemoryProperties.externalMemoryFeatures & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT),
               !!(ebp.externalMemoryProperties.externalMemoryFeatures & VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT),
               !!(ebp.externalMemoryProperties.externalMemoryFeatures & VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT));
    }
    if (!(ebp.externalMemoryProperties.compatibleHandleTypes & VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT)) {
        fprintf(stderr, "  DMA_BUF not compatible with usage 0x%x\n", usage);
        return false;
    }
    VkExternalMemoryBufferCreateInfo embci{}; embci.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
    embci.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    VkBufferCreateInfo bci{}; bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO; bci.pNext = &embci;
    bci.size = mida_req_size; bci.usage = usage; bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkResult r = vkCreateBuffer(v.dev, &bci, nullptr, &out.buf);
    if (r) { fprintf(stderr, "  vkCreateBuffer(ext) -> %d (%s)\n", r, res_name(r)); return false; }
    VkMemoryRequirements mr{}; vkGetBufferMemoryRequirements(v.dev, out.buf, &mr);
    if (verbose) printf("  buffer req: size=%llu align=%llu typeBits=0x%x\n", (unsigned long long)mr.size, (unsigned long long)mr.alignment, mr.memoryTypeBits);
    VkMemoryFdPropertiesKHR fdp{}; fdp.sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR;
    auto pfnFdProps = (PFN_vkGetMemoryFdPropertiesKHR)vkGetDeviceProcAddr(v.dev, "vkGetMemoryFdPropertiesKHR");
    if (!pfnFdProps) { fprintf(stderr, "  vkGetMemoryFdPropertiesKHR not found\n"); return false; }
    r = pfnFdProps(v.dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, fd, &fdp);
    if (r) { fprintf(stderr, "  vkGetMemoryFdPropertiesKHR -> %d (%s)\n", r, res_name(r)); return false; }
    if (verbose) printf("  fd typeBits=0x%x\n", fdp.memoryTypeBits);
    uint32_t bits = mr.memoryTypeBits & fdp.memoryTypeBits;
    // choose any allowed type; prefer device-local, then host-visible
    uint32_t ti = 0; bool found = false;
    for (uint32_t pass = 0; pass < 2 && !found; pass++) {
        VkMemoryPropertyFlags want = pass == 0 ? VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT : 0;
        for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
            if (!(bits & (1u << i))) continue;
            if (want && !(mp.memoryTypes[i].propertyFlags & want)) continue;
            ti = i; found = true; break;
        }
    }
    if (!found) { fprintf(stderr, "  no memory type intersection (buf=0x%x fd=0x%x)\n", mr.memoryTypeBits, fdp.memoryTypeBits); return false; }
    out.size = mr.size; out.type = ti;
    if (verbose) {
        printf("  chosen type=%u flags=0x%x heap=%u\n", ti, mp.memoryTypes[ti].propertyFlags, mp.memoryTypes[ti].heapIndex);
    }
    const VkDeviceSize sizes[] = { mr.size, mida_req_size };
    for (int didx = 0; didx < 2; didx++) {
        bool dedicated = didx == 0;
        for (VkDeviceSize asz : sizes) {
            if (asz < mr.size) continue;
            int fd2 = dup(fd);
            if (fd2 < 0) continue;
            VkImportMemoryFdInfoKHR imp{}; imp.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR;
            imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT; imp.fd = fd2;
            VkMemoryDedicatedAllocateInfo ded{}; ded.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
            ded.buffer = out.buf;
            if (dedicated) imp.pNext = &ded;
            VkMemoryAllocateInfo mai{}; mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO; mai.pNext = &imp;
            mai.allocationSize = asz; mai.memoryTypeIndex = ti;
            r = vkAllocateMemory(v.dev, &mai, nullptr, &out.mem);
            if (r == VK_SUCCESS) {
                r = vkBindBufferMemory(v.dev, out.buf, out.mem, 0);
                if (r == VK_SUCCESS) {
                    out.alloc_size = asz; out.dedicated = dedicated;
                    if (verbose) printf("  import OK: dedicated=%d allocSize=%llu\n", dedicated, (unsigned long long)asz);
                    return true;
                }
                fprintf(stderr, "  vkBindBufferMemory -> %d (%s) (dedicated=%d allocSize=%llu)\n", r, res_name(r), dedicated, (unsigned long long)asz);
                vkFreeMemory(v.dev, out.mem, nullptr); out.mem = VK_NULL_HANDLE;
            } else {
                if (verbose || (didx == 1 && asz == sizes[1]))
                    printf("  import FAIL: dedicated=%d allocSize=%llu -> %d (%s)\n", dedicated, (unsigned long long)asz, r, res_name(r));
            }
            // vkAllocateMemory failure: fd2 ownership remains ours; on success consumed.
            if (r != VK_SUCCESS) close(fd2);
        }
    }
    vkDestroyBuffer(v.dev, out.buf, nullptr); out.buf = VK_NULL_HANDLE;
    return false;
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

static void cpu_write(void *p, size_t n, uint32_t seed) {
    uint32_t *q = (uint32_t *)p;
    for (size_t i = 0; i < n / 4; i++) q[i] = 0x9e3779b9u * (uint32_t)(i + 1) ^ seed;
}
static uint32_t cpu_sum(void *p, size_t n) {
    uint32_t *q = (uint32_t *)p; uint32_t s = 0;
    for (size_t i = 0; i < n / 4; i++) s += q[i] * (uint32_t)(i * 3 + 1);
    return s;
}

int main(int argc, char **argv) {
    bool verbose = true;
    bool all_ext = false;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--all-ext")) all_ext = true;
    }
    Numd n;
    if (!load_numd(n)) return 2;
    void *dev = nullptr; uint8_t dcfg[0x40] = {0};
    int rc = n.device_get(&dev, 0, dcfg);
    printf("midaDeviceGet -> %d dev=%p\n", rc, dev);
    if (rc || !dev) return 2;

    VkCtx v;
    if (!init_vk(v, all_ext)) return 3;
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(v.phys, &mp);
    print_mem_props(v.phys, mp);

    struct Case { const char *name; uint64_t size; };
    Case cases[] = {
        {"4KB", 4096},
        {"64KB", 65536},
        {"x0_540x960x16", 540ull * 960ull * 16ull},
        {"x0_padded_region", 15392ull * 542ull},
    };
    for (auto &c : cases) {
        printf("\n=== mida alloc %s: size=%llu ===\n", c.name, (unsigned long long)c.size);
        void *mem = nullptr;
        double t0 = now_ms();
        rc = n.mem_alloc(&mem, dev, c.size, 5, 0, "zc_probe");
        double t1 = now_ms();
        printf("midaMemoryAlloc -> %d mem=%p (%.2f ms)\n", rc, mem, t1 - t0);
        if (rc || !mem) continue;
        void *cpu = n.mem_ptr ? n.mem_ptr(mem) : nullptr;
        uint64_t va = n.mem_va ? n.mem_va(mem) : 0;
        uint64_t msz = n.mem_size ? n.mem_size(mem) : 0;
        int fd = n.mem_fd ? n.mem_fd(mem) : -1;
        printf("cpu=%p va=0x%llx mida_size=%llu fd=%d\n", cpu, (unsigned long long)va, (unsigned long long)msz, fd);
        if (fd >= 0) {
            struct stat st{}; int sr = fstat(fd, &st);
            char link[256] = {0}; ssize_t lr = readlink((std::string("/proc/self/fd/") + std::to_string(fd)).c_str(), link, sizeof(link) - 1);
            int fl = fcntl(fd, F_GETFL);
            printf("  fstat=%d mode=0%o st_size=%lld | readlink(%zd)=%s | fcntl F_GETFL=0x%x\n",
                   sr, st.st_mode, (long long)st.st_size, lr, lr > 0 ? link : "?", fl);
        }
        if (n.mem_cstart) n.mem_cstart(mem);
        if (n.mem_cend) n.mem_cend(mem);
        // CPU pattern check
        if (cpu) {
            cpu_write(cpu, c.size, 0x12345678u);
            if (n.mem_cstart) { int cr = n.mem_cstart(mem); printf("  CacheStart(flush) -> %d\n", cr); }
            if (n.mem_cend) { int cr = n.mem_cend(mem); printf("  CacheEnd -> %d\n", cr); }
        }
        if (fd < 0 || !cpu) { n.mem_free(mem); continue; }

        // staging coherent buffer (size = c.size)
        Buf stg{};
        bool okstg = alloc_host_buf(v, mp, stg, c.size, false, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        if (!okstg) { n.mem_free(mem); continue; }
        void *sp = nullptr;
        CK(vkMapMemory(v.dev, stg.mem, 0, c.size, 0, &sp));

        // import
        Buf imp{};
        bool ok = import_mida(v, mp, nullptr, n, mem, fd, c.size,
                              VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, imp, verbose);
        if (!ok) {
            printf("  import failed -> destroy staging, free mida\n");
            vkUnmapMemory(v.dev, stg.mem); destroy_buf(v, stg); n.mem_free(mem); continue;
        }
        // Test 1: CPU->GPU read. CPU wrote pattern into mida buffer before import; copy imported -> staging.
        double submit_ms = 0;
        begin_cmd(v);
        VkBufferCopy bc{}; bc.srcOffset = 0; bc.dstOffset = 0; bc.size = c.size;
        vkCmdCopyBuffer(v.cmd, imp.buf, stg.buf, 1, &bc);
        VkResult rr = end_submit(v, &submit_ms);
        vkMapMemory(v.dev, stg.mem, 0, c.size, 0, &sp);
        bool m1 = (memcmp(sp, cpu, c.size) == 0);
        printf("  TEST1 CPU->GPU copy: submit+fence=%.3f ms matches=%d (cpu_sum=0x%x gpu_sum=0x%x)\n",
               submit_ms, m1, cpu_sum(cpu, c.size), cpu_sum(sp, c.size));

        // Test 2: GPU->CPU write via GPU fill (0xA5A5A5A5) into imported, then CPU read after CacheStart/End.
        begin_cmd(v);
        vkCmdFillBuffer(v.cmd, imp.buf, 0, c.size, 0xA5A5A5A5u);
        rr = end_submit(v, &submit_ms);
        if (n.mem_cstart) n.mem_cstart(mem);
        uint32_t *q = (uint32_t *)cpu; size_t nw = c.size / 4; bool fillok = true;
        for (size_t i = 0; i < nw; i++) if (q[i] != 0xA5A5A5A5u) { fillok = false; break; }
        if (n.mem_cend) n.mem_cend(mem);
        printf("  TEST2 GPU fill->CPU read: submit+fence=%.3f ms fill_ok=%d (q[0]=0x%x q[-1]=0x%x)\n",
               submit_ms, fillok, nw ? q[0] : 0, nw ? q[nw - 1] : 0);

        // Test 3: CPU writes new pattern -> CacheStart/End -> GPU copy imported->staging again (to check flush again)
        cpu_write(cpu, c.size, 0xdeadbeefu);
        if (n.mem_cstart) n.mem_cstart(mem);
        if (n.mem_cend) n.mem_cend(mem);
        begin_cmd(v);
        vkCmdCopyBuffer(v.cmd, imp.buf, stg.buf, 1, &bc);
        end_submit(v, &submit_ms);
        vkMapMemory(v.dev, stg.mem, 0, c.size, 0, &sp);
        bool m3 = (memcmp(sp, cpu, c.size) == 0);
        printf("  TEST3 CPU rewrite->GPU copy: matches=%d\n", m3);

        // Test 4: staging (coherent, filled by CPU with pattern) -> GPU copy to imported -> CPU read after cache sync.
        cpu_write(sp, c.size, 0x55aa55aau);
        begin_cmd(v);
        VkBufferCopy bc2{}; bc2.srcOffset = 0; bc2.dstOffset = 0; bc2.size = c.size;
        vkCmdCopyBuffer(v.cmd, stg.buf, imp.buf, 1, &bc2);
        end_submit(v, &submit_ms);
        if (n.mem_cstart) n.mem_cstart(mem);
        bool m4 = (memcmp(cpu, sp, c.size) == 0);
        if (n.mem_cend) n.mem_cend(mem);
        printf("  TEST4 staging->GPU copy->imported->CPU read: matches=%d\n", m4);

        // Test 5: 20-iter GPU copy imported->staging timing (bandwidth)
        double tcopy0 = now_ms();
        for (int it = 0; it < 20; it++) {
            begin_cmd(v);
            vkCmdCopyBuffer(v.cmd, imp.buf, stg.buf, 1, &bc);
            end_submit(v);
        }
        double tcopy1 = now_ms();
        printf("  TEST5 20x GPU copy imported->staging %.1f MB: avg %.2f ms (%.1f GB/s)\n",
               c.size / 1048576.0, (tcopy1 - tcopy0) / 20.0, (double)c.size / ((tcopy1 - tcopy0) / 20.0 * 1e6));

        vkUnmapMemory(v.dev, stg.mem);
        destroy_buf(v, imp);
        destroy_buf(v, stg);
        n.mem_free(mem);
    }
    printf("\ndone. dev=%p\n", dev);
    return 0;
}
