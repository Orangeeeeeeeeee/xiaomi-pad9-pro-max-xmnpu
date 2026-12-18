// vk_harness.cpp -- minimal Vulkan compute host for the FSR4 4.0.2 pre/post
// GLSL ports (pre.glsl / post.glsl in this directory).
//
// Usage:
//   vk_harness pre  --data <dir> --out <dir> --shader pre.spv  --w W --h H --wlr WL --hlr HL [--repeat N]
//   vk_harness post --data <dir> --out <dir> --shader post.spv --w W --h H --wlr WL --hlr HL [--repeat N]
//   vk_harness --info
//
// Files in <data> (raw, tightly packed RGB/RGBA, NHWC):
//   pre : params.bin (128 B), input_color.rgba16f (wlr*hlr), depth.r32f (wlr*hlr),
//         velocity.rg16f (wlr*hlr if low-res MV else w*h), history.rgba16f (tw*th),
//         recurrent.rgba16f (tw*th), exposure.r32f (2 floats)
//   post: params.bin (128 B), input_color.rgba16f (wlr*hlr),
//         reprojected.rgba16f (w*h), exposure.r32f (2 floats),
//         model_output.f32 (w*h*8)
// Files in <out>:
//   pre : features.f32 (w*h*8), reprojected.rgba16f (w*h*4)
//   post: final.rgba16f (w*h*4), history.rgba16f (w*h*4), recurrent.rgba16f (w*h*4)
//
// Build (host, lavapipe):
//   g++ -O2 -std=c++17 -I nx/third_party/Vulkan-Headers/include \
//       tools/fsr4/prepost_glsl/vk_harness.cpp -o /tmp/vk_harness_host \
//       /usr/lib/x86_64-linux-gnu/libvulkan.so.1 -Wl,-rpath,/usr/lib/x86_64-linux-gnu
// Build (Android arm64):
//   aarch64-linux-android35-clang++ -O2 -std=c++17 -I nx/third_party/Vulkan-Headers/include \
//       tools/fsr4/prepost_glsl/vk_harness.cpp -o /tmp/vk_harness_arm64 -PIE -pie -lvulkan
//
// Descriptor layout, shader math and fp16-storage rounding are documented in
// notes/fsr402-prepost.md §10.

#include <vulkan/vulkan.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#define VKCHECK(x)                                                              \
    do {                                                                        \
        VkResult _r = (x);                                                      \
        if (_r != VK_SUCCESS) {                                                 \
            fprintf(stderr, "VKCHECK failed: %d (%s) at %s:%d\n", (int)_r, #x,  \
                    __FILE__, __LINE__);                                        \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

static bool read_file(const std::string &p, std::vector<unsigned char> &out) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) return false;
    std::streamsize n = f.tellg();
    if (n < 0) return false;
    f.seekg(0);
    out.resize((size_t)n);
    if (n > 0) f.read((char *)out.data(), n);
    return (bool)f;
}
static void write_file(const std::string &p, const void *d, size_t n) {
    std::ofstream f(p, std::ios::binary);
    if (n) f.write((const char *)d, (std::streamsize)n);
    if (!f) {
        fprintf(stderr, "cannot write %s\n", p.c_str());
        exit(1);
    }
}

struct Ctx {
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    uint32_t qf = 0;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mp;
    std::string devName;

    void init() {
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "fsr4_prepost_harness";
        app.apiVersion = VK_API_VERSION_1_2;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &app;
        VKCHECK(vkCreateInstance(&ici, nullptr, &inst));
        uint32_t n = 0;
        VKCHECK(vkEnumeratePhysicalDevices(inst, &n, nullptr));
        if (n == 0) {
            fprintf(stderr, "no Vulkan physical device\n");
            exit(1);
        }
        std::vector<VkPhysicalDevice> pd(n);
        VKCHECK(vkEnumeratePhysicalDevices(inst, &n, pd.data()));
        for (uint32_t i = 0; i < n; i++) {
            VkPhysicalDeviceProperties prop;
            vkGetPhysicalDeviceProperties(pd[i], &prop);
            fprintf(stderr, "[vk] device %u: %s (api %u.%u.%u)\n", i, prop.deviceName,
                    VK_VERSION_MAJOR(prop.apiVersion), VK_VERSION_MINOR(prop.apiVersion),
                    VK_VERSION_PATCH(prop.apiVersion));
        }
        phys = pd[0];
        VkPhysicalDeviceProperties prop;
        vkGetPhysicalDeviceProperties(phys, &prop);
        devName = prop.deviceName;
        vkGetPhysicalDeviceMemoryProperties(phys, &mp);

        uint32_t qn = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &qn, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(qn);
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &qn, qfs.data());
        bool found = false;
        for (uint32_t i = 0; i < qn; i++) {
            if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                qf = i;
                found = true;
                break;
            }
        }
        if (!found) {
            fprintf(stderr, "no compute queue family\n");
            exit(1);
        }
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = qf;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        VKCHECK(vkCreateDevice(phys, &dci, nullptr, &dev));
        vkGetDeviceQueue(dev, qf, 0, &queue);
        VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pci.queueFamilyIndex = qf;
        pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        VKCHECK(vkCreateCommandPool(dev, &pci, nullptr, &pool));
    }
};

static uint32_t find_mem(Ctx &c, uint32_t bits, VkMemoryPropertyFlags want) {
    for (uint32_t i = 0; i < c.mp.memoryTypeCount; i++) {
        if ((bits & (1u << i)) && (c.mp.memoryTypes[i].propertyFlags & want) == want) return i;
    }
    fprintf(stderr, "no suitable memory type for props %u\n", (unsigned)want);
    exit(1);
}

struct Buf {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
};

static Buf make_buf(Ctx &c, VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags props) {
    Buf b;
    b.size = size;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = size;
    bi.usage = usage;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VKCHECK(vkCreateBuffer(c.dev, &bi, nullptr, &b.buf));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(c.dev, b.buf, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = find_mem(c, req.memoryTypeBits, props);
    VKCHECK(vkAllocateMemory(c.dev, &ai, nullptr, &b.mem));
    VKCHECK(vkBindBufferMemory(c.dev, b.buf, b.mem, 0));
    return b;
}

struct Img {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    uint32_t w = 0, h = 0;
    VkFormat fmt = VK_FORMAT_UNDEFINED;
};

static Img make_img(Ctx &c, uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage) {
    Img im;
    im.w = w;
    im.h = h;
    im.fmt = fmt;
    VkImageCreateInfo ii{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = fmt;
    ii.extent = {w, h, 1};
    ii.mipLevels = 1;
    ii.arrayLayers = 1;
    ii.samples = VK_SAMPLE_COUNT_1_BIT;
    ii.tiling = VK_IMAGE_TILING_OPTIMAL;
    ii.usage = usage;
    ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VKCHECK(vkCreateImage(c.dev, &ii, nullptr, &im.image));
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(c.dev, im.image, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = find_mem(c, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VKCHECK(vkAllocateMemory(c.dev, &ai, nullptr, &im.mem));
    VKCHECK(vkBindImageMemory(c.dev, im.image, im.mem, 0));
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = im.image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = fmt;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VKCHECK(vkCreateImageView(c.dev, &vi, nullptr, &im.view));
    return im;
}

static VkCommandBuffer begin_cmd(Ctx &c) {
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = c.pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VkCommandBuffer cb;
    VKCHECK(vkAllocateCommandBuffers(c.dev, &ai, &cb));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VKCHECK(vkBeginCommandBuffer(cb, &bi));
    return cb;
}

static void submit_wait(Ctx &c, VkCommandBuffer cb) {
    VKCHECK(vkEndCommandBuffer(cb));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    VKCHECK(vkQueueSubmit(c.queue, 1, &si, VK_NULL_HANDLE));
    VKCHECK(vkQueueWaitIdle(c.queue));
    vkFreeCommandBuffers(c.dev, c.pool, 1, &cb);
}

static void img_barrier(VkCommandBuffer cb, VkImage img, VkImageLayout oldL, VkImageLayout newL,
                        VkPipelineStageFlags srcStage, VkPipelineStageFlags dstStage,
                        VkAccessFlags srcAcc, VkAccessFlags dstAcc) {
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.oldLayout = oldL;
    b.newLayout = newL;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    b.srcAccessMask = srcAcc;
    b.dstAccessMask = dstAcc;
    vkCmdPipelineBarrier(cb, srcStage, dstStage, 0, 0, nullptr, 0, nullptr, 1, &b);
}

static void upload_image(Ctx &c, Img &im, const void *data, size_t nbytes) {
    if (nbytes != (size_t)im.w * im.h * (im.fmt == VK_FORMAT_R32_SFLOAT ? 4
                                         : im.fmt == VK_FORMAT_R16G16_SFLOAT ? 4 : 8)) {
        fprintf(stderr, "upload_image size mismatch: got %zu for %ux%u fmt %d\n", nbytes, im.w,
                im.h, (int)im.fmt);
        exit(1);
    }
    Buf st = make_buf(c, (VkDeviceSize)nbytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    void *p = nullptr;
    VKCHECK(vkMapMemory(c.dev, st.mem, 0, nbytes, 0, &p));
    memcpy(p, data, nbytes);
    vkUnmapMemory(c.dev, st.mem);
    VkCommandBuffer cb = begin_cmd(c);
    img_barrier(cb, im.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                VK_ACCESS_TRANSFER_WRITE_BIT);
    VkBufferImageCopy reg{};
    reg.bufferOffset = 0;
    reg.bufferRowLength = 0;
    reg.bufferImageHeight = 0;
    reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    reg.imageOffset = {0, 0, 0};
    reg.imageExtent = {im.w, im.h, 1};
    vkCmdCopyBufferToImage(cb, st.buf, im.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &reg);
    img_barrier(cb, im.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_ACCESS_SHADER_READ_BIT);
    submit_wait(c, cb);
    vkDestroyBuffer(c.dev, st.buf, nullptr);
    vkFreeMemory(c.dev, st.mem, nullptr);
}

static void upload_buf(Ctx &c, Buf &dst, const void *data, size_t n) {
    Buf st = make_buf(c, (VkDeviceSize)n, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    void *p = nullptr;
    VKCHECK(vkMapMemory(c.dev, st.mem, 0, n, 0, &p));
    memcpy(p, data, n);
    vkUnmapMemory(c.dev, st.mem);
    VkCommandBuffer cb = begin_cmd(c);
    VkBufferCopy reg{0, 0, n};
    vkCmdCopyBuffer(cb, st.buf, dst.buf, 1, &reg);
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, nullptr, 0, nullptr);
    submit_wait(c, cb);
    vkDestroyBuffer(c.dev, st.buf, nullptr);
    vkFreeMemory(c.dev, st.mem, nullptr);
}

static void download_buf(Ctx &c, Buf &src, void *data, size_t n) {
    Buf st = make_buf(c, (VkDeviceSize)n, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VkCommandBuffer cb = begin_cmd(c);
    VkBufferCopy reg{0, 0, n};
    vkCmdCopyBuffer(cb, src.buf, st.buf, 1, &reg);
    submit_wait(c, cb);
    void *p = nullptr;
    VKCHECK(vkMapMemory(c.dev, st.mem, 0, n, 0, &p));
    memcpy(data, p, n);
    vkUnmapMemory(c.dev, st.mem);
    vkDestroyBuffer(c.dev, st.buf, nullptr);
    vkFreeMemory(c.dev, st.mem, nullptr);
}

static void download_image(Ctx &c, Img &im, void *data, size_t n) {
    Buf st = make_buf(c, (VkDeviceSize)n, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VkCommandBuffer cb = begin_cmd(c);
    img_barrier(cb, im.image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    VkBufferImageCopy reg{};
    reg.bufferOffset = 0;
    reg.bufferRowLength = 0;
    reg.bufferImageHeight = 0;
    reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    reg.imageOffset = {0, 0, 0};
    reg.imageExtent = {im.w, im.h, 1};
    vkCmdCopyImageToBuffer(cb, im.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, st.buf, 1, &reg);
    submit_wait(c, cb);
    void *p = nullptr;
    VKCHECK(vkMapMemory(c.dev, st.mem, 0, n, 0, &p));
    memcpy(data, p, n);
    vkUnmapMemory(c.dev, st.mem);
    vkDestroyBuffer(c.dev, st.buf, nullptr);
    vkFreeMemory(c.dev, st.mem, nullptr);
}

static void transition_storage_in(Ctx &c, Img &im) {
    VkCommandBuffer cb = begin_cmd(c);
    img_barrier(cb, im.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT);
    submit_wait(c, cb);
}

static void format_check(Ctx &c, VkFormat fmt, VkFormatFeatureFlags need, const char *what) {
    VkFormatProperties fp;
    vkGetPhysicalDeviceFormatProperties(c.phys, fmt, &fp);
    if ((fp.optimalTilingFeatures & need) != need) {
        fprintf(stderr, "format %d %s: missing features (have 0x%x need 0x%x)\n", (int)fmt, what,
                (unsigned)fp.optimalTilingFeatures, (unsigned)need);
        exit(2);
    }
}

struct Args {
    std::string mode, data, out, shader;
    uint32_t w = 0, h = 0, wlr = 0, hlr = 0;
    uint32_t repeat = 1;
};

static int run_info(Ctx &c) {
    VkFormatProperties f16, r32, rg16;
    vkGetPhysicalDeviceFormatProperties(c.phys, VK_FORMAT_R16G16B16A16_SFLOAT, &f16);
    vkGetPhysicalDeviceFormatProperties(c.phys, VK_FORMAT_R32_SFLOAT, &r32);
    vkGetPhysicalDeviceFormatProperties(c.phys, VK_FORMAT_R16G16_SFLOAT, &rg16);
    printf("device=%s\n", c.devName.c_str());
    printf("rgba16f_storage=%d rgba16f_sampled=%d r32f_sampled=%d rg16f_sampled=%d\n",
           !!(f16.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT),
           !!(f16.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT),
           !!(r32.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT),
           !!(rg16.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT));
    return 0;
}

int main(int argc, char **argv) {
    Args a;
    for (int i = 1; i < argc; i++) {
        std::string s = argv[i];
        if (s == "--info") a.mode = "info";
        else if (s == "pre" || s == "post" || s == "info") a.mode = s;
        else if (s == "--data" && i + 1 < argc) a.data = argv[++i];
        else if (s == "--out" && i + 1 < argc) a.out = argv[++i];
        else if (s == "--shader" && i + 1 < argc) a.shader = argv[++i];
        else if (s == "--w" && i + 1 < argc) a.w = (uint32_t)atoi(argv[++i]);
        else if (s == "--h" && i + 1 < argc) a.h = (uint32_t)atoi(argv[++i]);
        else if (s == "--wlr" && i + 1 < argc) a.wlr = (uint32_t)atoi(argv[++i]);
        else if (s == "--hlr" && i + 1 < argc) a.hlr = (uint32_t)atoi(argv[++i]);
        else if (s == "--repeat" && i + 1 < argc) a.repeat = (uint32_t)atoi(argv[++i]);
        else {
            fprintf(stderr, "unknown arg %s\n", s.c_str());
            return 1;
        }
    }
    if (a.mode.empty()) {
        fprintf(stderr,
                "usage: vk_harness pre|post --data DIR --out DIR --shader SPV --w W --h H --wlr WL --hlr HL [--repeat N]\n"
                "       vk_harness --info\n");
        return 1;
    }
    Ctx c;
    c.init();
    if (a.mode == "info") return run_info(c);
    if (a.repeat == 0) a.repeat = 1;

    format_check(c, VK_FORMAT_R16G16B16A16_SFLOAT,
                 VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT,
                 "rgba16f");
    format_check(c, VK_FORMAT_R32_SFLOAT, VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT, "r32f");
    format_check(c, VK_FORMAT_R16G16_SFLOAT, VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT, "rg16f");

    std::vector<unsigned char> params;
    if (!read_file(a.data + "/params.bin", params) || params.size() != 128) {
        fprintf(stderr, "params.bin missing or != 128 bytes\n");
        return 1;
    }
    float texw_f, texh_f;
    memcpy(&texw_f, params.data() + 40, 4);
    memcpy(&texh_f, params.data() + 44, 4);
    uint32_t tw = (uint32_t)(texw_f + 0.5f), th = (uint32_t)(texh_f + 0.5f);

    std::vector<unsigned char> shader_spv;
    if (!read_file(a.shader, shader_spv)) {
        fprintf(stderr, "cannot read shader %s\n", a.shader.c_str());
        return 1;
    }

    bool is_pre = (a.mode == "pre");
    uint32_t w = a.w, h = a.h, wlr = a.wlr, hlr = a.hlr;

    // ---- shared resources --------------------------------------------------
    Buf ubuf = make_buf(c, 128, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    upload_buf(c, ubuf, params.data(), 128);

    Img input_color = make_img(c, wlr, hlr, VK_FORMAT_R16G16B16A16_SFLOAT,
                               VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    Img exposure = make_img(c, 2, 1, VK_FORMAT_R32_SFLOAT,
                            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);

    std::vector<unsigned char> bin;
    auto load_img = [&](const std::string &name, Img &im) {
        if (!read_file(a.data + "/" + name, bin)) {
            fprintf(stderr, "cannot read %s\n", (a.data + "/" + name).c_str());
            exit(1);
        }
        upload_image(c, im, bin.data(), bin.size());
    };
    load_img("input_color.rgba16f", input_color);
    load_img("exposure.r32f", exposure);

    uint32_t vel_w = 0, vel_h = 0;
    Img velocity, depth, history, recurrent, reprojected;
    Img history_out, recurrent_out, final_out;
    Buf features, model_out;

    if (is_pre) {
        depth = make_img(c, wlr, hlr, VK_FORMAT_R32_SFLOAT,
                         VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        load_img("depth.r32f", depth);
        // infer velocity resolution from its byte size
        std::string vp = a.data + "/velocity.rg16f";
        std::vector<unsigned char> vbin;
        if (!read_file(vp, vbin)) {
            fprintf(stderr, "cannot read %s\n", vp.c_str());
            return 1;
        }
        if (vbin.size() == (size_t)wlr * hlr * 4) {
            vel_w = wlr;
            vel_h = hlr;
        } else if (vbin.size() == (size_t)w * h * 4) {
            vel_w = w;
            vel_h = h;
        } else {
            fprintf(stderr, "velocity size %zu != wlr*hlr*4 or w*h*4\n", vbin.size());
            return 1;
        }
        velocity = make_img(c, vel_w, vel_h, VK_FORMAT_R16G16_SFLOAT,
                            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        upload_image(c, velocity, vbin.data(), vbin.size());
        history = make_img(c, tw, th, VK_FORMAT_R16G16B16A16_SFLOAT,
                           VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        recurrent = make_img(c, tw, th, VK_FORMAT_R16G16B16A16_SFLOAT,
                             VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        load_img("history.rgba16f", history);
        load_img("recurrent.rgba16f", recurrent);
        reprojected = make_img(c, w, h, VK_FORMAT_R16G16B16A16_SFLOAT,
                               VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
        features = make_buf(c, (VkDeviceSize)w * h * 8 * 4,
                            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    } else {
        reprojected = make_img(c, w, h, VK_FORMAT_R16G16B16A16_SFLOAT,
                               VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        load_img("reprojected.rgba16f", reprojected);
        model_out = make_buf(c, (VkDeviceSize)w * h * 8 * 4,
                             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!read_file(a.data + "/model_output.f32", bin)) {
            fprintf(stderr, "cannot read model_output.f32\n");
            return 1;
        }
        if (bin.size() != (size_t)w * h * 8 * 4) {
            fprintf(stderr, "model_output.f32 size mismatch\n");
            return 1;
        }
        upload_buf(c, model_out, bin.data(), bin.size());
        VkImageUsageFlags sou = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        history_out = make_img(c, w, h, VK_FORMAT_R16G16B16A16_SFLOAT, sou);
        recurrent_out = make_img(c, w, h, VK_FORMAT_R16G16B16A16_SFLOAT, sou);
        final_out = make_img(c, w, h, VK_FORMAT_R16G16B16A16_SFLOAT, sou);
    }

    // ---- descriptor set layout --------------------------------------------
    struct Binding {
        uint32_t binding;
        VkDescriptorType type;
    };
    std::vector<Binding> binds;
    if (is_pre) {
        binds = {{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER},
                 {1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},  // input_color
                 {2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},  // depth
                 {3, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},  // velocity
                 {4, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},  // history
                 {5, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},  // recurrent
                 {6, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},  // exposure
                 {7, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},  // reprojected
                 {8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}};
    } else {
        binds = {{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER},
                 {1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},  // input_color
                 {2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},  // reprojected
                 {3, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},  // exposure
                 {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, // model_out
                 {5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},  // history_out
                 {6, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},  // recurrent_out
                 {7, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE}};
    }
    std::vector<VkDescriptorSetLayoutBinding> lb;
    for (auto &b : binds) {
        VkDescriptorSetLayoutBinding x{};
        x.binding = b.binding;
        x.descriptorType = b.type;
        x.descriptorCount = 1;
        x.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        lb.push_back(x);
    }
    VkDescriptorSetLayoutCreateInfo dlci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dlci.bindingCount = (uint32_t)lb.size();
    dlci.pBindings = lb.data();
    VkDescriptorSetLayout dsl;
    VKCHECK(vkCreateDescriptorSetLayout(c.dev, &dlci, nullptr, &dsl));

    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &dsl;
    VkPipelineLayout pl;
    VKCHECK(vkCreatePipelineLayout(c.dev, &plci, nullptr, &pl));

    VkDescriptorPoolSize ps[4] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1},
        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 8},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 4},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2}};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 1;
    dpci.poolSizeCount = 4;
    dpci.pPoolSizes = ps;
    VkDescriptorPool dpool;
    VKCHECK(vkCreateDescriptorPool(c.dev, &dpci, nullptr, &dpool));
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = dpool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &dsl;
    VkDescriptorSet ds;
    VKCHECK(vkAllocateDescriptorSets(c.dev, &dsai, &ds));

    std::vector<VkDescriptorImageInfo> img_infos;
    std::vector<VkDescriptorBufferInfo> buf_infos;
    std::vector<VkWriteDescriptorSet> writes;
    auto add_img = [&](uint32_t binding, Img &im, VkImageLayout layout) {
        VkDescriptorImageInfo di{};
        di.sampler = VK_NULL_HANDLE;
        di.imageView = im.view;
        di.imageLayout = layout;
        img_infos.push_back(di);
        VkWriteDescriptorSet wd{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        wd.dstSet = ds;
        wd.dstBinding = binding;
        wd.descriptorCount = 1;
        wd.descriptorType = layout == VK_IMAGE_LAYOUT_GENERAL ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                                              : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        writes.push_back(wd);
        img_infos.back().imageLayout = layout;
        // We need stable pointers when writing -> assign pImageInfo later after vector is final.
    };
    // Build infos in fixed arrays (max 8 images / 4 buffers) to keep pointers stable.
    std::vector<VkDescriptorImageInfo> imgs_reserve;
    imgs_reserve.reserve(16);
    std::vector<VkDescriptorBufferInfo> bufs_reserve;
    bufs_reserve.reserve(8);

    auto push_img_write = [&](uint32_t binding, Img &im, VkImageLayout layout, VkDescriptorType type) {
        imgs_reserve.push_back(VkDescriptorImageInfo{VK_NULL_HANDLE, im.view, layout});
        VkWriteDescriptorSet wd{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        wd.dstSet = ds;
        wd.dstBinding = binding;
        wd.descriptorCount = 1;
        wd.descriptorType = type;
        wd.pImageInfo = &imgs_reserve.back();
        writes.push_back(wd);
    };
    auto push_buf_write = [&](uint32_t binding, Buf &b, VkDescriptorType type, VkDeviceSize range) {
        bufs_reserve.push_back(VkDescriptorBufferInfo{b.buf, 0, range});
        VkWriteDescriptorSet wd{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        wd.dstSet = ds;
        wd.dstBinding = binding;
        wd.descriptorCount = 1;
        wd.descriptorType = type;
        wd.pBufferInfo = &bufs_reserve.back();
        writes.push_back(wd);
    };

    if (is_pre) {
        push_buf_write(0, ubuf, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 128);
        push_img_write(1, input_color, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
        push_img_write(2, depth, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
        push_img_write(3, velocity, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
        push_img_write(4, history, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
        push_img_write(5, recurrent, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
        push_img_write(6, exposure, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
        push_img_write(7, reprojected, VK_IMAGE_LAYOUT_GENERAL, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        push_buf_write(8, features, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, features.size);
        transition_storage_in(c, reprojected);
    } else {
        push_buf_write(0, ubuf, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 128);
        push_img_write(1, input_color, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
        push_img_write(2, reprojected, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
        push_img_write(3, exposure, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
        push_buf_write(4, model_out, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, model_out.size);
        push_img_write(5, history_out, VK_IMAGE_LAYOUT_GENERAL, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        push_img_write(6, recurrent_out, VK_IMAGE_LAYOUT_GENERAL, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        push_img_write(7, final_out, VK_IMAGE_LAYOUT_GENERAL, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        transition_storage_in(c, history_out);
        transition_storage_in(c, recurrent_out);
        transition_storage_in(c, final_out);
    }
    // imgs_reserve / bufs_reserve hold pointers already; vector reallocation is
    // avoided by reserve(16)/reserve(8).
    vkUpdateDescriptorSets(c.dev, (uint32_t)writes.size(), writes.data(), 0, nullptr);

    // ---- shader module & pipeline -----------------------------------------
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = shader_spv.size();
    smci.pCode = (const uint32_t *)shader_spv.data();
    VkShaderModule sm;
    VKCHECK(vkCreateShaderModule(c.dev, &smci, nullptr, &sm));
    VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stage.module = sm;
    stage.pName = "main";
    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpci.stage = stage;
    cpci.layout = pl;
    VkPipeline pipe;
    VKCHECK(vkCreateComputePipelines(c.dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe));

    uint32_t gx = (w + 15) / 16, gy = (h + 15) / 16;

    auto record_dispatch = [&](VkCommandBuffer cb, uint32_t reps) {
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
        for (uint32_t r = 0; r < reps; r++) {
            vkCmdDispatch(cb, gx, gy, 1);
            if (r + 1 < reps) {
                VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
                mb.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
                vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0,
                                     nullptr, 0, nullptr);
            }
        }
    };

    // warm-up
    {
        VkCommandBuffer cb = begin_cmd(c);
        record_dispatch(cb, 1);
        submit_wait(c, cb);
    }
    // timed run
    double per_ms = 0.0, total_ms = 0.0;
    {
        VkCommandBuffer cb = begin_cmd(c);
        record_dispatch(cb, a.repeat);
        VKCHECK(vkEndCommandBuffer(cb));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        auto t0 = std::chrono::steady_clock::now();
        VKCHECK(vkQueueSubmit(c.queue, 1, &si, VK_NULL_HANDLE));
        VKCHECK(vkQueueWaitIdle(c.queue));
        auto t1 = std::chrono::steady_clock::now();
        total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        per_ms = total_ms / (double)a.repeat;
        vkFreeCommandBuffers(c.dev, c.pool, 1, &cb);
    }

    // ---- readback -----------------------------------------------------------
    std::vector<unsigned char> ob;
    if (is_pre) {
        ob.resize((size_t)w * h * 8 * 4);
        download_buf(c, features, ob.data(), ob.size());
        write_file(a.out + "/features.f32", ob.data(), ob.size());
        ob.resize((size_t)w * h * 8);
        download_image(c, reprojected, ob.data(), ob.size());
        write_file(a.out + "/reprojected.rgba16f", ob.data(), ob.size());
    } else {
        ob.resize((size_t)w * h * 8);
        download_image(c, final_out, ob.data(), ob.size());
        write_file(a.out + "/final.rgba16f", ob.data(), ob.size());
        download_image(c, history_out, ob.data(), ob.size());
        write_file(a.out + "/history.rgba16f", ob.data(), ob.size());
        download_image(c, recurrent_out, ob.data(), ob.size());
        write_file(a.out + "/recurrent.rgba16f", ob.data(), ob.size());
    }

    printf("TIMING mode=%s device=%s w=%u h=%u dispatch=%ux%ux1 repeat=%u total_ms=%.3f per_ms=%.3f\n",
           a.mode.c_str(), c.devName.c_str(), w, h, gx, gy, a.repeat, total_ms, per_ms);
    fflush(stdout);
    return 0;
}
