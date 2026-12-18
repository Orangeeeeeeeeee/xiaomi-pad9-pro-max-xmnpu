// FSR 4.1.2 Lite hybrid harness (host/device): GPU prepass (0000) + NPU (external) + K1 (0009) + K2 (0013)
#include <vulkan/vulkan.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>
#include <fstream>
#include <chrono>
static double now_ms(){ using namespace std::chrono; return duration<double,std::milli>(steady_clock::now().time_since_epoch()).count(); }

#define VKCHECK(x) do { VkResult _r=(x); if(_r!=VK_SUCCESS){ fprintf(stderr,"VK error %d at line %d: %s\n",(int)_r,__LINE__,#x); exit(1);} } while(0)

static std::vector<uint8_t> read_file(const std::string& p){
  std::ifstream f(p, std::ios::binary|std::ios::ate);
  if(!f){ fprintf(stderr,"cannot open %s\n",p.c_str()); exit(1);} 
  size_t n=(size_t)f.tellg(); f.seekg(0); std::vector<uint8_t> v(n); f.read((char*)v.data(),(std::streamsize)n); return v;
}
static void write_file(const std::string& p, const void* d, size_t n){
  FILE* f=fopen(p.c_str(),"wb"); if(!f){ fprintf(stderr,"cannot write %s\n",p.c_str()); exit(1);} 
  if(n && fwrite(d,1,n,f)!=n){ fprintf(stderr,"short write %s\n",p.c_str()); exit(1);} fclose(f);
}

struct Buf { VkBuffer b=0; VkDeviceMemory m=0; VkDeviceSize size=0; void* map=nullptr; };
struct Img { VkImage img=0; VkDeviceMemory m=0; VkImageView view=0; VkFormat fmt=VK_FORMAT_UNDEFINED; uint32_t w=0,h=0; };

struct L4OptConsts {
  float inv_size[2]; float scale[2]; float inv_scale[2]; float jitter[2]; float mv_scale[2];
  float tex_size[2]; float max_render_size[2]; float motion_vector_jitter_cancellation[2];
  uint32_t width, height, reset, width_lr, height_lr;
  float pre_exposure, previous_pre_exposure; uint32_t rcas_enabled; float rcas_sharpness; float padding;
};
static_assert(sizeof(L4OptConsts)==104,"L4OptConsts size");

static uint32_t find_mem(VkPhysicalDevice pd, uint32_t bits, VkMemoryPropertyFlags need, VkMemoryPropertyFlags prefer){
  VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd,&mp);
  for(int pass=0;pass<2;pass++) for(uint32_t i=0;i<mp.memoryTypeCount;i++){
    if(!(bits&(1u<<i))) continue;
    VkMemoryPropertyFlags pf=mp.memoryTypes[i].propertyFlags;
    if((pf&need)!=need) continue;
    if(pass==0 && (pf&prefer)!=prefer) continue;
    return i;
  }
  fprintf(stderr,"find_mem failed bits=%x need=%x\n",bits,(unsigned)need); exit(1);
}
static Buf create_buf(VkPhysicalDevice pd, VkDevice dev, VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags need, VkMemoryPropertyFlags prefer, bool map){
  VkBufferCreateInfo bci{}; bci.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO; bci.size=size; bci.usage=usage; bci.sharingMode=VK_SHARING_MODE_EXCLUSIVE;
  Buf r; VKCHECK(vkCreateBuffer(dev,&bci,nullptr,&r.b));
  VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev,r.b,&mr);
  VkMemoryAllocateInfo mai{}; mai.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO; mai.allocationSize=mr.size; mai.memoryTypeIndex=find_mem(pd,mr.memoryTypeBits,need,prefer);
  VKCHECK(vkAllocateMemory(dev,&mai,nullptr,&r.m)); VKCHECK(vkBindBufferMemory(dev,r.b,r.m,0));
  r.size=size; if(map) VKCHECK(vkMapMemory(dev,r.m,0,size,0,&r.map)); return r;
}
static Img create_img(VkPhysicalDevice pd, VkDevice dev, VkFormat fmt, uint32_t w, uint32_t h, VkImageUsageFlags usage){
  VkImageCreateInfo ci{}; ci.sType=VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO; ci.imageType=VK_IMAGE_TYPE_2D; ci.format=fmt; ci.extent.width=w; ci.extent.height=h; ci.extent.depth=1;
  ci.mipLevels=1; ci.arrayLayers=1; ci.samples=VK_SAMPLE_COUNT_1_BIT; ci.tiling=VK_IMAGE_TILING_OPTIMAL; ci.usage=usage; ci.sharingMode=VK_SHARING_MODE_EXCLUSIVE; ci.initialLayout=VK_IMAGE_LAYOUT_UNDEFINED;
  Img r; r.fmt=fmt; r.w=w; r.h=h; VKCHECK(vkCreateImage(dev,&ci,nullptr,&r.img));
  VkMemoryRequirements mr; vkGetImageMemoryRequirements(dev,r.img,&mr);
  VkMemoryAllocateInfo mai{}; mai.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO; mai.allocationSize=mr.size; mai.memoryTypeIndex=find_mem(pd,mr.memoryTypeBits,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,0);
  VKCHECK(vkAllocateMemory(dev,&mai,nullptr,&r.m)); VKCHECK(vkBindImageMemory(dev,r.img,r.m,0));
  VkImageViewCreateInfo vi{}; vi.sType=VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO; vi.image=r.img; vi.viewType=VK_IMAGE_VIEW_TYPE_2D; vi.format=fmt;
  vi.subresourceRange.aspectMask=VK_IMAGE_ASPECT_COLOR_BIT; vi.subresourceRange.baseMipLevel=0; vi.subresourceRange.levelCount=1; vi.subresourceRange.baseArrayLayer=0; vi.subresourceRange.layerCount=1;
  VKCHECK(vkCreateImageView(dev,&vi,nullptr,&r.view)); return r;
}
static void copy_buf_to_img(VkCommandBuffer cmd, const Buf& s, Img& d){
  VkBufferImageCopy r{}; r.imageSubresource.aspectMask=VK_IMAGE_ASPECT_COLOR_BIT; r.imageSubresource.layerCount=1; r.imageExtent.width=d.w; r.imageExtent.height=d.h; r.imageExtent.depth=1;
  vkCmdCopyBufferToImage(cmd,s.b,d.img,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,1,&r);
}
static void copy_img_to_buf(VkCommandBuffer cmd, Img& s, Buf& d){
  VkBufferImageCopy r{}; r.imageSubresource.aspectMask=VK_IMAGE_ASPECT_COLOR_BIT; r.imageSubresource.layerCount=1; r.imageExtent.width=s.w; r.imageExtent.height=s.h; r.imageExtent.depth=1;
  vkCmdCopyImageToBuffer(cmd,s.img,VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,d.b,1,&r);
}
static void clear_img(VkCommandBuffer cmd, Img& im, float a, float b, float c, float d){
  VkClearColorValue col{}; col.float32[0]=a; col.float32[1]=b; col.float32[2]=c; col.float32[3]=d;
  VkImageSubresourceRange r{VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1};
  vkCmdClearColorImage(cmd,im.img,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,&col,1,&r);
}
static void img_barrier(VkCommandBuffer cmd, Img& im, VkImageLayout oldL, VkImageLayout newL, VkAccessFlags srcA, VkAccessFlags dstA, VkPipelineStageFlags srcS, VkPipelineStageFlags dstS){
  VkImageMemoryBarrier b{}; b.sType=VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER; b.oldLayout=oldL; b.newLayout=newL; b.srcQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED; b.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;
  b.image=im.img; b.subresourceRange.aspectMask=VK_IMAGE_ASPECT_COLOR_BIT; b.subresourceRange.levelCount=1; b.subresourceRange.layerCount=1; b.srcAccessMask=srcA; b.dstAccessMask=dstA;
  vkCmdPipelineBarrier(cmd,srcS,dstS,0,0,nullptr,0,nullptr,1,&b);
}
static void mem_barrier(VkCommandBuffer cmd, VkAccessFlags srcA, VkAccessFlags dstA, VkPipelineStageFlags srcS, VkPipelineStageFlags dstS){
  VkMemoryBarrier b{}; b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER; b.srcAccessMask=srcA; b.dstAccessMask=dstA;
  vkCmdPipelineBarrier(cmd,srcS,dstS,0,1,&b,0,nullptr,0,nullptr);
}

struct SetWriter {
  VkDescriptorSet set=0; std::vector<VkDescriptorImageInfo> ii; std::vector<VkDescriptorBufferInfo> bi; std::vector<VkWriteDescriptorSet> ws;
  SetWriter(){ ii.reserve(32); bi.reserve(16); ws.reserve(24); }
  void img(uint32_t bind, VkImageView v, VkImageLayout l){ VkDescriptorImageInfo d{}; d.imageView=v; d.imageLayout=l; ii.push_back(d); VkWriteDescriptorSet w{}; w.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; w.dstSet=set; w.dstBinding=bind; w.descriptorCount=1; w.descriptorType=VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE; w.pImageInfo=&ii.back(); ws.push_back(w); }
  void simg(uint32_t bind, VkImageView v){ VkDescriptorImageInfo d{}; d.imageView=v; d.imageLayout=VK_IMAGE_LAYOUT_GENERAL; ii.push_back(d); VkWriteDescriptorSet w{}; w.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; w.dstSet=set; w.dstBinding=bind; w.descriptorCount=1; w.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_IMAGE; w.pImageInfo=&ii.back(); ws.push_back(w); }
  void buf(uint32_t bind, VkBuffer b, VkDeviceSize size, VkDescriptorType t){ VkDescriptorBufferInfo d{}; d.buffer=b; d.offset=0; d.range=size; bi.push_back(d); VkWriteDescriptorSet w{}; w.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; w.dstSet=set; w.dstBinding=bind; w.descriptorCount=1; w.descriptorType=t; w.pBufferInfo=&bi.back(); ws.push_back(w); }
  void commit(VkDevice dev){ if(!ws.empty()) vkUpdateDescriptorSets(dev,(uint32_t)ws.size(),ws.data(),0,nullptr); }
};

#define W 960
#define H 540
#define OW 1920
#define OH 1080
#define SCRATCH_SIZE 25030656u
#define NPU_OUT_BASE 16687104u
#define PAD_STRIDE 15392u

int main(int argc, char** argv){
  double t0=now_ms();
  if(argc<6){ fprintf(stderr,"usage: %s pre|post --data <dir> --in <file> --out <dir>\n",argv[0]); return 10; }
  std::string mode=argv[1], data="", inpath="", outdir="";
  for(int i=2;i<argc;i++){ std::string a=argv[i]; if(a=="--data"&&i+1<argc) data=argv[++i]; else if(a=="--in"&&i+1<argc) inpath=argv[++i]; else if(a=="--out"&&i+1<argc) outdir=argv[++i]; }
  bool is_pre = (mode=="pre"); bool is_post = (mode=="post");
  if(!is_pre && !is_post){ fprintf(stderr,"bad mode\n"); return 10; }
  if(data.empty()||outdir.empty()){ fprintf(stderr,"missing args\n"); return 10; }

  // ---- instance
  VkApplicationInfo ai{}; ai.sType=VK_STRUCTURE_TYPE_APPLICATION_INFO; ai.pApplicationName="lite_harness"; ai.apiVersion=VK_API_VERSION_1_3;
  VkInstanceCreateInfo ici{}; ici.sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO; ici.pApplicationInfo=&ai;
  VkInstance inst; VKCHECK(vkCreateInstance(&ici,nullptr,&inst));
  uint32_t npd=0; vkEnumeratePhysicalDevices(inst,&npd,nullptr); if(!npd){ fprintf(stderr,"no GPU\n"); return 1; }
  VkPhysicalDevice pds[8]; if(npd>8) npd=8; VKCHECK(vkEnumeratePhysicalDevices(inst,&npd,pds)); VkPhysicalDevice pd=pds[0];
  VkPhysicalDeviceProperties props; vkGetPhysicalDeviceProperties(pd,&props);
  fprintf(stderr,"GPU: %s api=%u.%u.%u\n",props.deviceName,VK_VERSION_MAJOR(props.apiVersion),VK_VERSION_MINOR(props.apiVersion),VK_VERSION_PATCH(props.apiVersion));

  // ---- device features
  VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR der{}; der.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR;
  VkPhysicalDeviceVulkan13Features f13{}; f13.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES; f13.pNext=&der;
  VkPhysicalDeviceVulkan12Features f12{}; f12.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES; f12.pNext=&f13;
  VkPhysicalDeviceFeatures2 f2{}; f2.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2; f2.pNext=&f12;
  vkGetPhysicalDeviceFeatures2(pd,&f2);
  fprintf(stderr,"features: f16=%d int8=%d sb8=%d intdot=%d quads=%d linear=%d writeNoFmt=%d\n",f12.shaderFloat16,f12.shaderInt8,f12.storageBuffer8BitAccess,f13.shaderIntegerDotProduct,der.computeDerivativeGroupQuads,der.computeDerivativeGroupLinear,f2.features.shaderStorageImageWriteWithoutFormat);
  if(!f12.shaderFloat16||!f13.shaderIntegerDotProduct||!der.computeDerivativeGroupLinear||!f2.features.shaderStorageImageWriteWithoutFormat){ fprintf(stderr,"missing required features\n"); return 1; }
  f12.shaderFloat16=VK_TRUE; f12.shaderInt8=VK_TRUE; f12.storageBuffer8BitAccess=VK_TRUE; f12.uniformAndStorageBuffer8BitAccess=VK_TRUE;
  f13.shaderIntegerDotProduct=VK_TRUE; der.computeDerivativeGroupLinear=VK_TRUE; f2.features.shaderStorageImageWriteWithoutFormat=VK_TRUE;
  const char* exts[]={"VK_KHR_compute_shader_derivatives"};
  float prio=1.0f;
  VkDeviceQueueCreateInfo qci{}; qci.sType=VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
  // find queue family with compute
  uint32_t nqf=0; vkGetPhysicalDeviceQueueFamilyProperties(pd,&nqf,nullptr); std::vector<VkQueueFamilyProperties> qfs(nqf); vkGetPhysicalDeviceQueueFamilyProperties(pd,&nqf,qfs.data());
  uint32_t qf=0; bool found=false; for(uint32_t i=0;i<nqf;i++){ if((qfs[i].queueFlags&(VK_QUEUE_COMPUTE_BIT|VK_QUEUE_GRAPHICS_BIT))==(VK_QUEUE_COMPUTE_BIT|VK_QUEUE_GRAPHICS_BIT)){qf=i;found=true;break;} }
  if(!found) for(uint32_t i=0;i<nqf;i++){ if(qfs[i].queueFlags&VK_QUEUE_COMPUTE_BIT){qf=i;found=true;break;} }
  if(!found){ fprintf(stderr,"no compute queue\n"); return 1; }
  qci.queueFamilyIndex=qf; qci.queueCount=1; qci.pQueuePriorities=&prio;
  VkDeviceCreateInfo dci{}; dci.sType=VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO; dci.pNext=&f2; dci.queueCreateInfoCount=1; dci.pQueueCreateInfos=&qci; dci.enabledExtensionCount=1; dci.ppEnabledExtensionNames=exts;
  VkDevice dev; VkResult dr=vkCreateDevice(pd,&dci,nullptr,&dev); if(dr){ fprintf(stderr,"vkCreateDevice failed %d\n",(int)dr); return 1; }
  VkQueue q; vkGetDeviceQueue(dev,qf,0,&q);
  double t_dev=now_ms();

  VkCommandPoolCreateInfo cpci{}; cpci.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO; cpci.queueFamilyIndex=qf; cpci.flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  VkCommandPool pool; VKCHECK(vkCreateCommandPool(dev,&cpci,nullptr,&pool));
  VkCommandBuffer cmd; VkCommandBufferAllocateInfo cbai{}; cbai.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO; cbai.commandPool=pool; cbai.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount=1; VKCHECK(vkAllocateCommandBuffers(dev,&cbai,&cmd));
  VkCommandBufferBeginInfo cbbi{}; cbbi.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO; cbbi.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  VkFenceCreateInfo fci{}; fci.sType=VK_STRUCTURE_TYPE_FENCE_CREATE_INFO; VkFence fence; VKCHECK(vkCreateFence(dev,&fci,nullptr,&fence));
  auto submit_wait = [&](){
    VkSubmitInfo si{}; si.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO; si.commandBufferCount=1; si.pCommandBuffers=&cmd;
    VKCHECK(vkQueueSubmit(q,1,&si,fence)); VKCHECK(vkWaitForFences(dev,1,&fence,VK_TRUE,~0ull)); VKCHECK(vkResetFences(dev,1,&fence));
  };

  // ---- resources
  std::string wpath=data+"/weights.bin";
  Img vcol=create_img(pd,dev,VK_FORMAT_R16G16B16A16_SFLOAT,W,H,VK_IMAGE_USAGE_SAMPLED_BIT|VK_IMAGE_USAGE_TRANSFER_DST_BIT|VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
  Img vmv=create_img(pd,dev,VK_FORMAT_R16G16_SFLOAT,W,H,VK_IMAGE_USAGE_SAMPLED_BIT|VK_IMAGE_USAGE_TRANSFER_DST_BIT);
  Img vdep=create_img(pd,dev,VK_FORMAT_R32_SFLOAT,W,H,VK_IMAGE_USAGE_SAMPLED_BIT|VK_IMAGE_USAGE_TRANSFER_DST_BIT);
  Img hist=create_img(pd,dev,VK_FORMAT_R16G16B16A16_SFLOAT,OW,OH,VK_IMAGE_USAGE_SAMPLED_BIT|VK_IMAGE_USAGE_STORAGE_BIT|VK_IMAGE_USAGE_TRANSFER_DST_BIT|VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
  Img reproj=create_img(pd,dev,VK_FORMAT_R16G16B16A16_SFLOAT,OW,OH,VK_IMAGE_USAGE_SAMPLED_BIT|VK_IMAGE_USAGE_STORAGE_BIT|VK_IMAGE_USAGE_TRANSFER_DST_BIT|VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
  Img recur=create_img(pd,dev,VK_FORMAT_R32G32B32A32_SFLOAT,OW,OH,VK_IMAGE_USAGE_SAMPLED_BIT|VK_IMAGE_USAGE_STORAGE_BIT|VK_IMAGE_USAGE_TRANSFER_DST_BIT|VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
  Img exposure=create_img(pd,dev,VK_FORMAT_R32_SFLOAT,2,1,VK_IMAGE_USAGE_SAMPLED_BIT|VK_IMAGE_USAGE_STORAGE_BIT|VK_IMAGE_USAGE_TRANSFER_DST_BIT|VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
  Img outimg=create_img(pd,dev,VK_FORMAT_R16G16B16A16_SFLOAT,OW,OH,VK_IMAGE_USAGE_SAMPLED_BIT|VK_IMAGE_USAGE_STORAGE_BIT|VK_IMAGE_USAGE_TRANSFER_DST_BIT|VK_IMAGE_USAGE_TRANSFER_SRC_BIT);

  Buf scratch=create_buf(pd,dev,SCRATCH_SIZE,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_TRANSFER_SRC_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,false);
  Buf weights;
  if(is_pre) weights=create_buf(pd,dev,27392,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,false);
  Buf ubo=create_buf(pd,dev,sizeof(L4OptConsts),VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT,VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,true);

  // sampler & descriptor layouts
  VkSamplerCreateInfo sci{}; sci.sType=VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO; sci.magFilter=VK_FILTER_LINEAR; sci.minFilter=VK_FILTER_LINEAR; sci.mipmapMode=VK_SAMPLER_MIPMAP_MODE_NEAREST; sci.addressModeU=VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE; sci.addressModeV=VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE; sci.addressModeW=VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE; sci.maxLod=VK_LOD_CLAMP_NONE;
  VkSampler sampler; VKCHECK(vkCreateSampler(dev,&sci,nullptr,&sampler));

  struct BindDef { uint32_t b; VkDescriptorType t; };
  BindDef b1[]={{0,VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},{1,VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},{2,VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},{3,VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},{4,VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},{17,VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},{21,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},{131,VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},{141,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},{257,VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER},{320,VK_DESCRIPTOR_TYPE_SAMPLER}};
  BindDef b10[]={{3,VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},{9,VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},{17,VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},{129,VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},{130,VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},{134,VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},{141,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},{257,VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER},{320,VK_DESCRIPTOR_TYPE_SAMPLER}};
  auto make_dsl=[&](BindDef* bs,int n){ std::vector<VkDescriptorSetLayoutBinding> vb; for(int i=0;i<n;i++){ VkDescriptorSetLayoutBinding b{}; b.binding=bs[i].b; b.descriptorType=bs[i].t; b.descriptorCount=1; b.stageFlags=VK_SHADER_STAGE_COMPUTE_BIT; if(bs[i].t==VK_DESCRIPTOR_TYPE_SAMPLER) b.pImmutableSamplers=&sampler; vb.push_back(b);} VkDescriptorSetLayoutCreateInfo ci{}; ci.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO; ci.bindingCount=(uint32_t)vb.size(); ci.pBindings=vb.data(); VkDescriptorSetLayout l; VKCHECK(vkCreateDescriptorSetLayout(dev,&ci,nullptr,&l)); return l; };
  VkDescriptorSetLayout dsl1=make_dsl(b1,sizeof(b1)/sizeof(b1[0]));
  VkDescriptorSetLayout dsl10=make_dsl(b10,sizeof(b10)/sizeof(b10[0]));
  auto make_pl=[&](VkDescriptorSetLayout l){ VkPipelineLayoutCreateInfo ci{}; ci.sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO; ci.setLayoutCount=1; ci.pSetLayouts=&l; VkPipelineLayout pl; VKCHECK(vkCreatePipelineLayout(dev,&ci,nullptr,&pl)); return pl; };
  VkPipelineLayout pl1=make_pl(dsl1), pl10=make_pl(dsl10);
  auto load_pipe=[&](const std::string& fname,const char* entry,VkPipelineLayout pl){ std::vector<uint8_t> code=read_file(fname); VkShaderModuleCreateInfo ci{}; ci.sType=VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO; ci.codeSize=code.size(); ci.pCode=(const uint32_t*)code.data(); VkShaderModule m; VKCHECK(vkCreateShaderModule(dev,&ci,nullptr,&m)); VkComputePipelineCreateInfo pi{}; pi.sType=VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO; pi.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO; pi.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT; pi.stage.module=m; pi.stage.pName=entry; pi.layout=pl; VkPipeline p; VKCHECK(vkCreateComputePipelines(dev,VK_NULL_HANDLE,1,&pi,nullptr,&p)); vkDestroyShaderModule(dev,m,nullptr); return p; };
  VkPipeline pipe_pre=0,pipe_k1=0,pipe_k2=0;
  if(is_pre) pipe_pre=load_pipe(data+"/0000.spv","fsr4_model_v07_fp8_no_scale_prepass",pl1);
  if(is_post){ pipe_k1=load_pipe(data+"/0009.spv","fsr4_model_v07_fp8_no_scale_postpass",pl10); pipe_k2=load_pipe(data+"/0013.spv","fsr4_model_v07_fp8_no_scale_postpass",pl10); }

  VkDescriptorPoolSize psizes[]={{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,16},{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,8},{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,6},{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,4},{VK_DESCRIPTOR_TYPE_SAMPLER,4}};
  VkDescriptorPoolCreateInfo dpci{}; dpci.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO; dpci.maxSets=4; dpci.poolSizeCount=5; dpci.pPoolSizes=psizes;
  VkDescriptorPool dpool; VKCHECK(vkCreateDescriptorPool(dev,&dpci,nullptr,&dpool));
  VkDescriptorSetAllocateInfo dsai{}; dsai.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO; dsai.descriptorPool=dpool; dsai.descriptorSetCount=1; dsai.pSetLayouts=(is_pre?&dsl1:&dsl10);
  VkDescriptorSet dset; VKCHECK(vkAllocateDescriptorSets(dev,&dsai,&dset));

  // UBO
  L4OptConsts k{}; memset(&k,0,sizeof(k));
  k.inv_size[0]=1.0f/OW; k.inv_size[1]=1.0f/OH; k.scale[0]=(float)OW/W; k.scale[1]=(float)OH/H; k.inv_scale[0]=1.0f/k.scale[0]; k.inv_scale[1]=1.0f/k.scale[1];
  k.tex_size[0]=(float)OW; k.tex_size[1]=(float)OH; k.max_render_size[0]=(float)W; k.max_render_size[1]=(float)H; k.mv_scale[0]=1.0f/W; k.mv_scale[1]=1.0f/H;
  k.width=OW; k.height=OH; k.reset=1; k.width_lr=W; k.height_lr=H; k.pre_exposure=1.0f; k.previous_pre_exposure=1.0f; k.rcas_enabled=0; k.rcas_sharpness=0.0f;
  memcpy(ubo.map,&k,sizeof(k));

  double t_res=now_ms();
  VKCHECK(vkBeginCommandBuffer(cmd,&cbbi));
  // helpers for creating staging with data
  std::vector<Buf> tmps;
  auto stage_upload=[&](const void* d, size_t n){ Buf s=create_buf(pd,dev,n,VK_BUFFER_USAGE_TRANSFER_SRC_BIT,VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,0,true); memcpy(s.map,d,n); tmps.push_back(s); return s; };
  auto up_buf=[&](Buf& dst,const void* d,size_t n){ Buf s=stage_upload(d,n); VkBufferCopy c{}; c.size=n; vkCmdCopyBuffer(cmd,s.b,dst.b,1,&c); };
  auto up_img=[&](Img& im,const void* d,size_t n){ Buf s=stage_upload(d,n); copy_buf_to_img(cmd,s,im); };
  auto up_img_to_buf=[&](Img& im, Buf& s){ copy_img_to_buf(cmd,im,s); };

  // transitions to TRANSFER_DST
  VkAccessFlags a_none=0, a_trw=VK_ACCESS_TRANSFER_WRITE_BIT;
  VkPipelineStageFlags st_top=VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, st_tr=VK_PIPELINE_STAGE_TRANSFER_BIT;
  auto to_dst=[&](Img& im){ img_barrier(cmd,im,VK_IMAGE_LAYOUT_UNDEFINED,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,a_none,a_trw,st_top,st_tr); };
  to_dst(vcol); to_dst(vmv); to_dst(vdep); to_dst(hist); to_dst(reproj); to_dst(recur); to_dst(exposure); to_dst(outimg);

  if(is_pre){
    auto vcol_data=read_file(inpath);
    if(vcol_data.size()!= (size_t)W*H*8){ fprintf(stderr,"input size %zu != %d\n",vcol_data.size(),W*H*8); return 11; }
    std::vector<uint16_t> vmv0((size_t)W*H*2,0);
    std::vector<float> dep0((size_t)W*H,0.5f);
    up_img(vcol,vcol_data.data(),vcol_data.size());
    up_img(vmv,vmv0.data(),vmv0.size()*2);
    up_img(vdep,dep0.data(),dep0.size()*4);
    clear_img(cmd,hist,0,0,0,0); clear_img(cmd,reproj,0,0,0,0); clear_img(cmd,recur,0,0,0,0); clear_img(cmd,exposure,1,0,0,0); clear_img(cmd,outimg,0,0,0,0);
    auto wdata=read_file(wpath);
    if(wdata.size()!=27392){ fprintf(stderr,"weights size %zu\n",wdata.size()); return 11; }
    up_buf(weights,wdata.data(),wdata.size());
    // to compute
    img_barrier(cmd,vcol,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,a_trw,VK_ACCESS_SHADER_READ_BIT,st_tr,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    img_barrier(cmd,vmv,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,a_trw,VK_ACCESS_SHADER_READ_BIT,st_tr,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    img_barrier(cmd,vdep,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,a_trw,VK_ACCESS_SHADER_READ_BIT,st_tr,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    VkAccessFlags ga=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
    img_barrier(cmd,hist,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,VK_IMAGE_LAYOUT_GENERAL,a_trw,ga,st_tr,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    img_barrier(cmd,reproj,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,VK_IMAGE_LAYOUT_GENERAL,a_trw,ga,st_tr,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    img_barrier(cmd,recur,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,VK_IMAGE_LAYOUT_GENERAL,a_trw,ga,st_tr,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    img_barrier(cmd,exposure,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,VK_IMAGE_LAYOUT_GENERAL,a_trw,ga,st_tr,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    img_barrier(cmd,outimg,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,VK_IMAGE_LAYOUT_GENERAL,a_trw,ga,st_tr,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    mem_barrier(cmd,VK_ACCESS_TRANSFER_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT,st_tr,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    // descriptors
    SetWriter sw; sw.set=dset;
    sw.img(0,hist.view,VK_IMAGE_LAYOUT_GENERAL);
    sw.img(1,vmv.view,VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    sw.img(2,vdep.view,VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    sw.img(3,vcol.view,VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    sw.img(4,recur.view,VK_IMAGE_LAYOUT_GENERAL);
    sw.img(17,exposure.view,VK_IMAGE_LAYOUT_GENERAL);
    sw.buf(21,weights.b,weights.size,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    sw.simg(131,reproj.view);
    sw.buf(141,scratch.b,scratch.size,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    sw.buf(257,ubo.b,sizeof(L4OptConsts),VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
    sw.commit(dev);
    vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipe_pre);
    vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pl1,0,1,&dset,0,nullptr);
    vkCmdDispatch(cmd,120,68,1);
    mem_barrier(cmd,VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_TRANSFER_READ_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,st_tr);
    img_barrier(cmd,reproj,VK_IMAGE_LAYOUT_GENERAL,VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_TRANSFER_READ_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,st_tr);
    Buf st_scratch=create_buf(pd,dev,SCRATCH_SIZE,VK_BUFFER_USAGE_TRANSFER_DST_BIT,VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,0,true);
    Buf st_reproj=create_buf(pd,dev,(VkDeviceSize)OW*OH*8,VK_BUFFER_USAGE_TRANSFER_DST_BIT,VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,0,true);
    VkBufferCopy c1{}; c1.size=SCRATCH_SIZE; vkCmdCopyBuffer(cmd,scratch.b,st_scratch.b,1,&c1);
    copy_img_to_buf(cmd,reproj,st_reproj);
    VKCHECK(vkEndCommandBuffer(cmd)); double t_rec=now_ms(); submit_wait(); double t_sub=now_ms(); fprintf(stderr,"timing: dev=%.0f res=%.0f record=%.0f submit_wait=%.0f\n",t_dev-t0,t_res-t_dev,t_rec-t_res,t_sub-t_rec);
    // save
    const uint8_t* sb=(const uint8_t*)st_scratch.map;
    std::vector<uint8_t> x0((size_t)W*H*16);
    for(uint32_t y=0;y<H;y++) for(uint32_t x=0;x<W;x++){
      size_t off=16u*(x+1u)+(size_t)PAD_STRIDE*(y+1u);
      memcpy(&x0[((size_t)y*W+x)*16], sb+off, 16);
    }
    write_file(outdir+"/x0.bin",x0.data(),x0.size());
    write_file(outdir+"/reproj.rgba16f",st_reproj.map,(size_t)OW*OH*8);
    write_file(outdir+"/vcol.rgba16f",read_file(inpath).data(),(size_t)W*H*8);
    fprintf(stderr,"pre done: x0 %zu bytes\n",x0.size());
  } else {
    auto vcol_data=read_file(inpath);
    auto reproj_data=read_file(outdir+"/reproj.rgba16f");
    auto x0n=read_file(outdir+"/x0_npu.bin");
    if(vcol_data.size()!=(size_t)W*H*8){ fprintf(stderr,"vcol size\n"); return 11; }
    if(reproj_data.size()!=(size_t)OW*OH*8){ fprintf(stderr,"reproj size %zu\n",reproj_data.size()); return 11; }
    if(x0n.size()!=(size_t)W*H*16){ fprintf(stderr,"x0n size %zu\n",x0n.size()); return 11; }
    std::vector<uint8_t> scr(SCRATCH_SIZE,0);
    for(uint32_t y=0;y<H;y++) for(uint32_t x=0;x<W;x++){
      size_t off=NPU_OUT_BASE+16u*(x+1u)+(size_t)PAD_STRIDE*(y+1u);
      memcpy(&scr[off],&x0n[((size_t)y*W+x)*16],16);
    }
    up_img(vcol,vcol_data.data(),vcol_data.size());
    up_img(reproj,reproj_data.data(),reproj_data.size());
    up_buf(scratch,scr.data(),scr.size());
    clear_img(cmd,hist,0,0,0,0); clear_img(cmd,recur,0,0,0,0); clear_img(cmd,outimg,0,0,0,0); clear_img(cmd,exposure,1,0,0,0);
    // wait: reproj was cleared? no, uploaded. Ensure order: we didn't clear reproj. Good.
    img_barrier(cmd,vcol,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,a_trw,VK_ACCESS_SHADER_READ_BIT,st_tr,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    VkAccessFlags ga=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
    img_barrier(cmd,reproj,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,VK_IMAGE_LAYOUT_GENERAL,a_trw,ga,st_tr,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    img_barrier(cmd,hist,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,VK_IMAGE_LAYOUT_GENERAL,a_trw,ga,st_tr,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    img_barrier(cmd,recur,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,VK_IMAGE_LAYOUT_GENERAL,a_trw,ga,st_tr,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    img_barrier(cmd,exposure,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,VK_IMAGE_LAYOUT_GENERAL,a_trw,ga,st_tr,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    img_barrier(cmd,outimg,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,VK_IMAGE_LAYOUT_GENERAL,a_trw,ga,st_tr,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    mem_barrier(cmd,VK_ACCESS_TRANSFER_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT,st_tr,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    SetWriter sw; sw.set=dset;
    sw.img(3,vcol.view,VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    sw.img(9,reproj.view,VK_IMAGE_LAYOUT_GENERAL);
    sw.img(17,exposure.view,VK_IMAGE_LAYOUT_GENERAL);
    sw.simg(129,hist.view); sw.simg(130,outimg.view); sw.simg(134,recur.view);
    sw.buf(141,scratch.b,scratch.size,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    sw.buf(257,ubo.b,sizeof(L4OptConsts),VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
    sw.commit(dev);
    vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipe_k1);
    vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pl10,0,1,&dset,0,nullptr);
    vkCmdDispatch(cmd,60,34,1);
    mem_barrier(cmd,VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipe_k2);
    vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pl10,0,1,&dset,0,nullptr);
    vkCmdDispatch(cmd,60,34,1);
    mem_barrier(cmd,VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_TRANSFER_READ_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,st_tr);
    img_barrier(cmd,outimg,VK_IMAGE_LAYOUT_GENERAL,VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_TRANSFER_READ_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,st_tr);
    Buf st_out=create_buf(pd,dev,(VkDeviceSize)OW*OH*8,VK_BUFFER_USAGE_TRANSFER_DST_BIT,VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,0,true);
    copy_img_to_buf(cmd,outimg,st_out);
    VKCHECK(vkEndCommandBuffer(cmd)); double t_rec=now_ms(); submit_wait(); double t_sub=now_ms(); fprintf(stderr,"timing: dev=%.0f res=%.0f record=%.0f submit_wait=%.0f\n",t_dev-t0,t_res-t_dev,t_rec-t_res,t_sub-t_rec);
    write_file(outdir+"/out.rgba16f",st_out.map,(size_t)OW*OH*8);
    fprintf(stderr,"post done: out %zu bytes\n",(size_t)OW*OH*8);
  }
  vkDeviceWaitIdle(dev);
  return 0;
}
