// zerocopy_npu_test.cpp - GPU<->NPU coherence test on the fg4 full graph.
//
// Imports the whole xfg4 arena dmabuf (midaMemoryAlloc via xnnl_fg4_rt.cpp)
// into Vulkan as a VkBuffer, then tests:
//   1) GPU copy (or compute) writes input tensor at arena offset tin.off;
//      NPU launch_exec() runs fg4; GPU copy/compute reads output at tout.off;
//      compare to golden md5 98eb12b1... (lite_out_540x960.bin).
//   2) CPU cache semantics around GPU/NPU writes (CacheStart/End required).
// Build (NDK r27c): see tools/npu/src/README or notes/o3-npu-zerocopy.md
#define XNNLFG2_NO_MAIN
#include <vulkan/vulkan.h>
#include <sys/stat.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include "xnnl_fg4_rt.cpp"
#include "zerocopy_npu_id_spv.h"

#define CK(x) do { VkResult _r=(x); if(_r!=VK_SUCCESS){ fprintf(stderr,"[VK FAIL] %s -> %d at %d\n", #x, (int)_r, __LINE__); } } while(0)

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
    VkApplicationInfo ai{}; ai.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    ai.pApplicationName = "zerocopy_npu_test"; ai.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo ici{}; ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO; ici.pApplicationInfo = &ai;
    if (vkCreateInstance(&ici, nullptr, &v.inst)) return false;
    uint32_t np = 0; vkEnumeratePhysicalDevices(v.inst, &np, nullptr);
    if (!np) return false;
    std::vector<VkPhysicalDevice> pds(np); vkEnumeratePhysicalDevices(v.inst, &np, pds.data());
    v.phys = pds[0];
    VkPhysicalDeviceProperties pr; vkGetPhysicalDeviceProperties(v.phys, &pr);
    printf("VK device=%s api=%u.%u.%u\n", pr.deviceName, VK_VERSION_MAJOR(pr.apiVersion),
           VK_VERSION_MINOR(pr.apiVersion), VK_VERSION_PATCH(pr.apiVersion));
    const char *want[] = {"VK_KHR_external_memory", "VK_KHR_external_memory_fd",
                          "VK_EXT_external_memory_dma_buf", nullptr};
    std::vector<const char *> enable;
    uint32_t ne = 0; vkEnumerateDeviceExtensionProperties(v.phys, nullptr, &ne, nullptr);
    std::vector<VkExtensionProperties> exts(ne);
    vkEnumerateDeviceExtensionProperties(v.phys, nullptr, &ne, exts.data());
    for (int i = 0; want[i]; i++)
        for (auto &e : exts) if (!strcmp(e.extensionName, want[i])) { enable.push_back(want[i]); break; }
    float qprio = 1.0f;
    VkDeviceQueueCreateInfo qci{}; qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueCount = 1; qci.pQueuePriorities = &qprio;
    uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(v.phys, &nq, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(nq); vkGetPhysicalDeviceQueueFamilyProperties(v.phys, &nq, qfs.data());
    int chosen = -1;
    for (uint32_t i = 0; i < nq; i++)
        if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && (qfs[i].queueFlags & VK_QUEUE_TRANSFER_BIT)) { chosen = (int)i; break; }
    if (chosen < 0) for (uint32_t i = 0; i < nq; i++)
        if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) || (qfs[i].queueFlags & VK_QUEUE_TRANSFER_BIT)) chosen = (int)i;
    if (chosen < 0) return false;
    v.qf = (uint32_t)chosen; qci.queueFamilyIndex = v.qf;
    VkDeviceCreateInfo dci{}; dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = (uint32_t)enable.size(); dci.ppEnabledExtensionNames = enable.data();
    if (vkCreateDevice(v.phys, &dci, nullptr, &v.dev)) return false;
    vkGetDeviceQueue(v.dev, v.qf, 0, &v.q);
    VkCommandPoolCreateInfo pci{}; pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT; pci.queueFamilyIndex = v.qf;
    CK(vkCreateCommandPool(v.dev, &pci, nullptr, &v.pool));
    VkCommandBufferAllocateInfo cbai{}; cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = v.pool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
    CK(vkAllocateCommandBuffers(v.dev, &cbai, &v.cmd));
    VkFenceCreateInfo fci{}; fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    CK(vkCreateFence(v.dev, &fci, nullptr, &v.fence));
    return true;
}
static void begin_cmd(VkCtx &v) {
    VkCommandBufferBeginInfo bi{}; bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    CK(vkBeginCommandBuffer(v.cmd, &bi));
}
static VkResult end_submit(VkCtx &v, double *ms = nullptr) {
    CK(vkEndCommandBuffer(v.cmd));
    VkSubmitInfo si{}; si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO; si.commandBufferCount = 1; si.pCommandBuffers = &v.cmd;
    double t0 = now_ms();
    CK(vkResetFences(v.dev, 1, &v.fence));
    VkResult r = vkQueueSubmit(v.q, 1, &si, v.fence);
    if (r) return r;
    r = vkWaitForFences(v.dev, 1, &v.fence, VK_TRUE, 2000000000ULL);
    if (ms) *ms = now_ms() - t0;
    return r;
}

struct HostBuf { VkBuffer buf = VK_NULL_HANDLE; VkDeviceMemory mem = VK_NULL_HANDLE; void *map = nullptr; VkDeviceSize size = 0; };
static bool alloc_staging(VkCtx &v, HostBuf &h, VkDeviceSize sz) {
    VkBufferCreateInfo bci{}; bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO; bci.size = sz;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(v.dev, &bci, nullptr, &h.buf)) return false;
    VkMemoryRequirements mr{}; vkGetBufferMemoryRequirements(v.dev, h.buf, &mr);
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(v.phys, &mp);
    uint32_t ti = ~0u;
    VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
        if ((mr.memoryTypeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) { ti = i; break; }
    if (ti == ~0u) return false;
    VkMemoryAllocateInfo mai{}; mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = mr.size; mai.memoryTypeIndex = ti;
    if (vkAllocateMemory(v.dev, &mai, nullptr, &h.mem)) return false;
    if (vkBindBufferMemory(v.dev, h.buf, h.mem, 0)) return false;
    if (vkMapMemory(v.dev, h.mem, 0, sz, 0, &h.map)) return false;
    h.size = sz; return true;
}

struct Imp { VkBuffer buf = VK_NULL_HANDLE; VkDeviceMemory mem = VK_NULL_HANDLE; VkDeviceSize req = 0, alloc = 0; uint32_t type = 0; };
static bool import_fd(VkCtx &v, int fd, VkDeviceSize buf_size, bool dedicated, VkBufferUsageFlags usage, Imp &o) {
    VkExternalMemoryBufferCreateInfo embci{}; embci.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
    embci.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    VkBufferCreateInfo bci{}; bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO; bci.pNext = &embci;
    bci.size = buf_size; bci.usage = usage; bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(v.dev, &bci, nullptr, &o.buf)) { printf("  vkCreateBuffer failed\n"); return false; }
    VkMemoryRequirements mr{}; vkGetBufferMemoryRequirements(v.dev, o.buf, &mr); o.req = mr.size;
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(v.phys, &mp);
    auto pfnFdProps = (PFN_vkGetMemoryFdPropertiesKHR)vkGetDeviceProcAddr(v.dev, "vkGetMemoryFdPropertiesKHR");
    if (!pfnFdProps) return false;
    VkMemoryFdPropertiesKHR fdp{}; fdp.sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR;
    if (pfnFdProps(v.dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, fd, &fdp)) { printf("  fdProps failed\n"); return false; }
    uint32_t bits = mr.memoryTypeBits & fdp.memoryTypeBits, ti = ~0u, tifb = ~0u;
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        if (!(bits & (1u << i))) continue;
        if (tifb == ~0u) tifb = i;
        if (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) { ti = i; break; }
    }
    if (ti == ~0u) ti = tifb;
    if (ti == ~0u) { printf("  no memory type intersection\n"); return false; }
    o.type = ti;
    VkDeviceSize asz = mr.size;
    int fd2 = dup(fd);
    VkImportMemoryFdInfoKHR imp{}; imp.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR;
    imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT; imp.fd = fd2;
    VkMemoryDedicatedAllocateInfo ded{}; ded.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO; ded.buffer = o.buf;
    if (dedicated) imp.pNext = &ded;
    VkMemoryAllocateInfo mai{}; mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.pNext = &imp; mai.allocationSize = asz; mai.memoryTypeIndex = ti;
    VkResult r = vkAllocateMemory(v.dev, &mai, nullptr, &o.mem);
    if (r) { printf("  vkAllocateMemory ded=%d req=%llu -> %d\n", (int)dedicated, (unsigned long long)asz, (int)r); return false; }
    r = vkBindBufferMemory(v.dev, o.buf, o.mem, 0);
    if (r) { printf("  vkBindBufferMemory -> %d\n", (int)r); return false; }
    o.alloc = asz;
    printf("  import OK ded=%d buf_size=%llu req=%llu alloc=%llu type=%u\n", (int)dedicated,
           (unsigned long long)buf_size, (unsigned long long)mr.size, (unsigned long long)asz, ti);
    return true;
}

struct Comp {
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE; VkPipelineLayout pl = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE; VkDescriptorPool dp = VK_NULL_HANDLE;
    VkDescriptorSet ds = VK_NULL_HANDLE; VkShaderModule sm = VK_NULL_HANDLE;
};
static bool init_compute(VkCtx &v, Comp &c) {
    VkShaderModuleCreateInfo smci{}; smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = sizeof(g_copy_id_spv); smci.pCode = (const uint32_t *)g_copy_id_spv;
    if (vkCreateShaderModule(v.dev, &smci, nullptr, &c.sm)) { printf("shader module failed\n"); return false; }
    VkDescriptorSetLayoutBinding b[2]{};
    for (int i = 0; i < 2; i++) { b[i].binding = i; b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        b[i].descriptorCount = 1; b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT; }
    VkDescriptorSetLayoutCreateInfo dslci{}; dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = 2; dslci.pBindings = b;
    if (vkCreateDescriptorSetLayout(v.dev, &dslci, nullptr, &c.dsl)) return false;
    VkPipelineLayoutCreateInfo plci{}; plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1; plci.pSetLayouts = &c.dsl;
    if (vkCreatePipelineLayout(v.dev, &plci, nullptr, &c.pl)) return false;
    VkComputePipelineCreateInfo cpci{}; cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; cpci.stage.module = c.sm; cpci.stage.pName = "main";
    cpci.layout = c.pl;
    if (vkCreateComputePipelines(v.dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &c.pipe)) return false;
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
        w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; w[i].dstSet = c.ds; w[i].dstBinding = i;
        w[i].descriptorCount = 1; w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[i].pBufferInfo = &bi[i];
    }
    vkUpdateDescriptorSets(v.dev, 2, w, 0, nullptr);
}
static bool gpu_copy(VkCtx &v, VkBuffer src, VkDeviceSize so, VkBuffer dst, VkDeviceSize doff, VkDeviceSize sz, double *ms) {
    begin_cmd(v);
    VkBufferCopy bc{}; bc.srcOffset = so; bc.dstOffset = doff; bc.size = sz;
    vkCmdCopyBuffer(v.cmd, src, dst, 1, &bc);
    return end_submit(v, ms) == VK_SUCCESS;
}
static bool gpu_compute_copy(VkCtx &v, Comp &c, VkBuffer src, VkDeviceSize so, VkDeviceSize sz,
                             VkBuffer dst, VkDeviceSize doff, double *ms) {
    bind_ssbo(v, c, src, so, sz, dst, doff, sz);
    begin_cmd(v);
    vkCmdBindPipeline(v.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.pipe);
    vkCmdBindDescriptorSets(v.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.pl, 0, 1, &c.ds, 0, nullptr);
    uint32_t words = (uint32_t)(sz / 4);
    vkCmdDispatch(v.cmd, (words + 63) / 64, 1, 1);
    return end_submit(v, ms) == VK_SUCCESS;
}

static bool read_file(const char *p, std::vector<uint8_t> &v) {
    FILE *f = fopen(p, "rb"); if (!f) { perror(p); return false; }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    v.resize((size_t)n);
    bool ok = fread(v.data(), 1, v.size(), f) == v.size();
    fclose(f); return ok;
}
static size_t cmp_buf(const char *tag, const void *p, const std::vector<uint8_t> &gold) {
    const uint8_t *b = (const uint8_t *)p;
    size_t bad = 0, first = (size_t)-1;
    for (size_t i = 0; i < gold.size(); i++) if (b[i] != gold[i]) { if (bad == 0) first = i; bad++; }
    printf("  [%s] %s (%zu mismatches, first=%zd)\n", tag, bad ? "MISMATCH" : "MATCH", bad, (ssize_t)first);
    return bad;
}
static void poison_cpu(fg2_rt &R, const fg2_tensor &tin, const buf_t &bin, uint8_t val) {
    if (A->mem_cache_start) A->mem_cache_start(bin.mem);
    memset((uint8_t *)bin.cpu + tin.off, val, (size_t)tin.bytes);
    if (A->mem_cache_end) A->mem_cache_end(bin.mem);
}

int main(int argc, char **argv) {
    const char *plan = "tools/npu/out/xfg4/fg4_540x960.xfg4";
    const char *inpath = "tools/npu/out/lite_in_540x960.bin";
    const char *goldpath = "tools/npu/out/lite_out_540x960.bin";
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--plan") && i + 1 < argc) plan = argv[++i];
        else if (!strcmp(argv[i], "--input") && i + 1 < argc) inpath = argv[++i];
        else if (!strcmp(argv[i], "--golden") && i + 1 < argc) goldpath = argv[++i];
    }
    std::vector<uint8_t> in, gold;
    if (!read_file(inpath, in) || !read_file(goldpath, gold)) return 2;
    fg2_rt R;
    double ti = 0, ta = 0, tr = 0, ts = 0; uint64_t tb = 0;
    if (fg2_setup(R, plan, &ti, &ta, &tr, &ts, &tb)) { fprintf(stderr, "fg2_setup failed\n"); return 3; }
    printf("fg2 setup ok: buf=%zu tensors=%zu convs=%zu ops=%zu bytes=%.1fMB init=%.1f alloc=%.1f re=%.1f sub=%.1f\n",
           R.P.bufs.size(), R.P.tensors.size(), R.P.convs.size(), R.P.ops.size(), tb / 1e6, ti, ta, tr, ts);
    const fg2_tensor &tin = R.P.tensors[R.P.input_id], &tout = R.P.tensors[R.P.output_id];
    buf_t &bin = R.P.bufs[tin.buf_id], &bout = R.P.bufs[tout.buf_id];
    if (in.size() != tin.bytes || gold.size() != tout.bytes) {
        fprintf(stderr, "size mismatch in=%zu/%llu gold=%zu/%llu\n", in.size(),
                (unsigned long long)tin.bytes, gold.size(), (unsigned long long)tout.bytes);
        return 2;
    }
    printf("tin off=%llu bytes=%llu | tout off=%llu bytes=%llu | buf1=%llu\n",
           (unsigned long long)tin.off, (unsigned long long)tin.bytes,
           (unsigned long long)tout.off, (unsigned long long)tout.bytes,
           (unsigned long long)R.P.bufs[tout.buf_id].bytes);

    /* 0. baseline through the standard runtime path */
    {
        double c0 = 0, c1 = 0, c2 = 0, c3 = 0;
        cache_begin(tin, bin, &c0);
        memcpy(tcpu(R, tin), in.data(), in.size());
        cache_end(tin, bin, &c1);
        double t0 = now_ms(); int lr = launch_exec(R); double tnpu = now_ms() - t0;
        cache_begin(tout, bout, &c2);
        cmp_buf("baseline CPU-read output", tcpu(R, tout), gold);
        cache_end(tout, bout, &c3);
        printf("baseline: launch rc=%d npu=%.2fms cache in cs=%.2f ce=%.2f out cs=%.2f ce=%.2f\n",
               lr, tnpu, c0, c1, c2, c3);
    }

    int libfd = ((int (*)(void *))dlsym(g_hnumd, "midaMemoryGetFd"))(bin.mem);
    struct stat st{}; fstat(libfd, &st);
    printf("arena mida fd=%d dmabuf st_size=%lld (arena_bytes=%llu)\n", libfd,
           (long long)st.st_size, (unsigned long long)bin.bytes);

    VkCtx v;
    if (!init_vk(v)) { fprintf(stderr, "init_vk failed\n"); return 4; }
    Imp arena{};
    VkBufferUsageFlags usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    bool ok = import_fd(v, libfd, bin.bytes, true, usage, arena);
    if (!ok) { arena = Imp{}; ok = import_fd(v, libfd, bin.bytes, false, usage, arena); }
    if (!ok) { fprintf(stderr, "arena import failed\n"); return 4; }
    HostBuf in_st{}, out_st{}, out_st2{}, zero_st{};
    if (!alloc_staging(v, in_st, tin.bytes) || !alloc_staging(v, out_st, tout.bytes) ||
        !alloc_staging(v, out_st2, tout.bytes)) { fprintf(stderr, "staging alloc failed\n"); return 4; }
    memcpy(in_st.map, in.data(), in.size());
    Comp comp;
    if (!init_compute(v, comp)) { fprintf(stderr, "init_compute failed\n"); return 4; }
    printf("vulkan+staging+compute ready\n");

    /* -------- T1: GPU copy -> arena input, NPU, GPU copy read output -------- */
    printf("\n== T1 GPU copy write -> NPU -> GPU copy read ==\n");
    poison_cpu(R, tin, bin, 0x00); /* DDR input = 0 (proves GPU write is used) */
    double gms = 0;
    gpu_copy(v, in_st.buf, 0, arena.buf, tin.off, tin.bytes, &gms);
    printf("  GPU copy in: %.3f ms (submit+fence)\n", gms);
    double t0 = now_ms(); int lr = launch_exec(R); double tnpu = now_ms() - t0;
    double npu_ms = tnpu;
    printf("  NPU launch rc=%d %.2f ms\n", lr, tnpu);
    /* GPU read output via copy */
    gpu_copy(v, arena.buf, tout.off, out_st.buf, 0, tout.bytes, &gms);
    printf("  GPU copy out: %.3f ms\n", gms);
    cmp_buf("T1 GPU-read output (copy)", out_st.map, gold);
    /* GPU read output via compute identity */
    gpu_compute_copy(v, comp, arena.buf, tout.off, tout.bytes, out_st2.buf, 0, &gms);
    printf("  GPU compute read out: %.3f ms\n", gms);
    cmp_buf("T1 GPU-read output (compute)", out_st2.map, gold);
    /* CPU read output WITHOUT cache maintenance (likely stale from baseline) */
    cmp_buf("T1 CPU-read output NO cache ops", tcpu(R, tout), gold);
    /* CPU read output WITH cache maintenance */
    {
        double cs = 0, ce = 0;
        cache_begin(tout, bout, &cs);
        cmp_buf("T1 CPU-read output after cache_begin", tcpu(R, tout), gold);
        cache_end(tout, bout, &ce);
        printf("  CPU cache begin/end out: %.3f / %.3f ms\n", cs, ce);
    }

    /* -------- T2: GPU compute identity write -> NPU -> GPU read -------- */
    printf("\n== T2 GPU compute write -> NPU -> GPU copy read ==\n");
    poison_cpu(R, tin, bin, 0xAA);
    gpu_compute_copy(v, comp, in_st.buf, 0, tin.bytes, arena.buf, tin.off, &gms);
    printf("  GPU compute in: %.3f ms\n", gms);
    t0 = now_ms(); lr = launch_exec(R); tnpu = now_ms() - t0;
    printf("  NPU launch rc=%d %.2f ms\n", lr, tnpu);
    gpu_copy(v, arena.buf, tout.off, out_st.buf, 0, tout.bytes, &gms);
    printf("  GPU copy out: %.3f ms\n", gms);
    cmp_buf("T2 GPU-read output", out_st.map, gold);
    /* also CPU read after cache_begin for cross-check */
    {
        double cs = 0, ce = 0; cache_begin(tout, bout, &cs);
        cmp_buf("T2 CPU-read output after cache_begin", tcpu(R, tout), gold);
        cache_end(tout, bout, &ce);
    }

    /* -------- T3: GPU input write / NPU output read: reverse and dirty CPU cases -------- */
    printf("\n== T3 dirty CPU cache scenario ==\n");
    poison_cpu(R, tin, bin, 0x11); /* flush known value to DDR */
    if (A->mem_cache_start) A->mem_cache_start(bin.mem);
    memset((uint8_t *)bin.cpu + tin.off, 0x55, (size_t)tin.bytes); /* CPU dirty, NOT flushed */
    gpu_copy(v, in_st.buf, 0, arena.buf, tin.off, tin.bytes, &gms);
    printf("  dirty CPU 0x55 then GPU copy in: %.3f ms\n", gms);
    t0 = now_ms(); lr = launch_exec(R); tnpu = now_ms() - t0;
    printf("  NPU launch rc=%d %.2f ms\n", lr, tnpu);
    gpu_copy(v, arena.buf, tout.off, out_st.buf, 0, tout.bytes, &gms);
    cmp_buf("T3 GPU-read output (CPU dirty cache present)", out_st.map, gold);
    /* now the CPU may later flush its dirty 0x55 lines over DDR input; flush now */
    if (A->mem_cache_end) A->mem_cache_end(bin.mem);

    /* -------- T4: NPU output read by CPU without cache invalidation after clean baseline -------- */
    printf("\n== T4 CPU-cache stale output read scenario ==\n");
    poison_cpu(R, tin, bin, 0x00);
    gpu_copy(v, in_st.buf, 0, arena.buf, tin.off, tin.bytes, &gms);
    t0 = now_ms(); lr = launch_exec(R); tnpu = now_ms() - t0;
    printf("  NPU launch rc=%d %.2f ms\n", lr, tnpu);
    printf("  CPU cache currently:");
    cmp_buf("T4 CPU direct read (no cache op, cached baseline lines)", tcpu(R, tout), gold);
    {
        double cs = 0, ce = 0; cache_begin(tout, bout, &cs);
        cmp_buf("T4 CPU read after cache_begin", tcpu(R, tout), gold);
        cache_end(tout, bout, &ce);
    }

    printf("\nSummary: T1/T2/T3/T4 done; NPU ms amb=%.2f\n", npu_ms);
    apply_default_perf(R.dev, 0);
    return 0;
}
