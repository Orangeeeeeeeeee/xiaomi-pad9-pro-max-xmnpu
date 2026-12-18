#include <vulkan/vulkan.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
static void pr(const char *e){ printf("  %s\n", e); }
int main(void){
  VkApplicationInfo ai={VK_STRUCTURE_TYPE_APPLICATION_INFO,.pApplicationName="caps",.apiVersion=VK_API_VERSION_1_3};
  VkInstanceCreateInfo ici={VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,.pApplicationInfo=&ai};
  VkInstance inst; VkResult r=vkCreateInstance(&ici,NULL,&inst); if(r){printf("instance fail %d\n",r);return 1;}
  uint32_t n=0; vkEnumeratePhysicalDevices(inst,&n,NULL); VkPhysicalDevice *pds=malloc(sizeof(*pds)*n); vkEnumeratePhysicalDevices(inst,&n,pds);
  for(uint32_t i=0;i<n;i++){
    VkPhysicalDeviceProperties p; vkGetPhysicalDeviceProperties(pds[i],&p);
    printf("GPU[%u]: %s api=%u.%u.%u driver=%u\n",i,p.deviceName,VK_VERSION_MAJOR(p.apiVersion),VK_VERSION_MINOR(p.apiVersion),VK_VERSION_PATCH(p.apiVersion),p.driverVersion);
    uint32_t en=0; vkEnumerateDeviceExtensionProperties(pds[i],NULL,&en,NULL); VkExtensionProperties *ex=malloc(sizeof(*ex)*en); vkEnumerateDeviceExtensionProperties(pds[i],NULL,&en,ex);
    const char *want[]={"VK_KHR_shader_integer_dot_product","VK_KHR_shader_float16_int8","VK_KHR_8bit_storage","VK_KHR_16bit_storage","VK_KHR_compute_shader_derivatives","VK_NV_compute_shader_derivatives","VK_KHR_16bit_storage","VK_EXT_descriptor_buffer","VK_KHR_buffer_device_address","VK_KHR_synchronization2","VK_EXT_subgroup_size_control","VK_KHR_shader_subgroup_uniform_control_flow","VK_ARM_data_graph","VK_KHR_maintenance5","VK_EXT_external_memory_dma_buf","VK_ANDROID_external_memory_android_hardware_buffer",0};
    printf(" extensions(%u):\n",en); for(int k=0;want[k];k++) for(uint32_t j=0;j<en;j++) if(!strcmp(ex[j].extensionName,want[k])) pr(want[k]);
    VkPhysicalDeviceVulkan12Features f12={VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan13Features f13={VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,.pNext=&f12};
    VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR fder={VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR,.pNext=&f13};
    VkPhysicalDeviceFeatures2 f2={VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,.pNext=&fder};
    vkGetPhysicalDeviceFeatures2(pds[i],&f2);
    printf(" features: shaderFloat16=%d shaderInt8=%d storageBuffer8BitAccess=%d uniformAndStorageBuffer8BitAccess=%d shaderIntegerDotProduct=%d computeDerivativeGroupQuads=%d computeDerivativeGroupLinear=%d\n", f12.shaderFloat16,f12.shaderInt8,f12.storageBuffer8BitAccess,f12.uniformAndStorageBuffer8BitAccess,f13.shaderIntegerDotProduct,fder.computeDerivativeGroupQuads,fder.computeDerivativeGroupLinear);
    printf(" core: shaderStorageImageWriteWithoutFormat=%d\n", f2.features.shaderStorageImageWriteWithoutFormat);
    VkPhysicalDeviceSubgroupProperties sg={VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
    VkPhysicalDeviceProperties2 p2={VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,.pNext=&sg}; vkGetPhysicalDeviceProperties2(pds[i],&p2);
    printf(" subgroup: size=%u ops=0x%x quad=%d\n", sg.subgroupSize,sg.supportedOperations,(sg.supportedOperations&VK_SUBGROUP_FEATURE_QUAD_BIT)!=0);
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pds[i],&mp); printf(" memtypes=%u heaps=%u\n",mp.memoryTypeCount,mp.memoryHeapCount);
    free(ex);
  }
  free(pds); vkDestroyInstance(inst,NULL); return 0;
}
