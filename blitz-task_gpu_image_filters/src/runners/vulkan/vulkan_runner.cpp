/**
 * @file vulkan_runner.cpp
 * @brief Vulkan runner of gpu_image_filters.
 *
 * The images live in device local storage buffers. Uploads and downloads go through persistently mapped staging
 * buffers (the readback one host cached where the device offers it) and a buffer copy on the compute queue, so one
 * command buffer carries upload, the five filter passes and download. Intermediate images are fp16 packed into
 * uvec2 (packHalf2x16), which needs no 16 bit storage feature. RunResult.path is "vulkan(<device API version>)".
 */
#include "vulkan_runner.hpp"

#include <vulkan/vulkan.h>

#include <bench/vk_utils.hpp>
#include <cstdint>
#include <cstring>
#include <gpgpu/vendor.hpp>
#include <memory>
#include <string>

#include "blur_h.spv.inl"
#include "blur_v.spv.inl"
#include "decode.spv.inl"
#include "denoise.spv.inl"
#include "finish.spv.inl"

namespace bench {

namespace {

constexpr std::uint32_t kTile = 16;     // local_size of common.glsl (FK_TILE)
constexpr std::uint32_t kBindings = 5;  // in8, img_a, img_b, img_c, out8 (common.glsl)
constexpr int kPasses = 5;

struct PushConstants {
  std::int32_t w;
  std::int32_t h;
};

struct VulkanFilterContext : gpu_image_filters::FilterContext {
  gpgpu::vendor::VulkanInstanceFns vki{};
  gpgpu::vendor::VulkanDeviceFns vkd{};
  VkInstance inst{VK_NULL_HANDLE};
  VkDevice dev{VK_NULL_HANDLE};
  VkQueue queue{VK_NULL_HANDLE};

  VkBufferAlloc in8{}, out8{}, a{}, b{}, c{}, upload{}, download{};
  void* upload_map{nullptr};
  void* download_map{nullptr};

  VkShaderModule shaders[kPasses]{};
  VkPipeline pipes[kPasses]{};
  VkDescriptorSetLayout dsl{VK_NULL_HANDLE};
  VkPipelineLayout layout{VK_NULL_HANDLE};
  VkDescriptorPool dpool{VK_NULL_HANDLE};
  VkDescriptorSet dset{VK_NULL_HANDLE};
  VkCommandPool cpool{VK_NULL_HANDLE};
  VkCommandBuffer cb{VK_NULL_HANDLE};

  ~VulkanFilterContext() override {
    if (dev) {
      if (queue) vkd.vkQueueWaitIdle(queue);
      if (cpool) vkd.vkDestroyCommandPool(dev, cpool, nullptr);
      if (dpool) vkd.vkDestroyDescriptorPool(dev, dpool, nullptr);
      for (VkPipeline p : pipes)
        if (p) vkd.vkDestroyPipeline(dev, p, nullptr);
      for (VkShaderModule m : shaders)
        if (m) vkd.vkDestroyShaderModule(dev, m, nullptr);
      if (layout) vkd.vkDestroyPipelineLayout(dev, layout, nullptr);
      if (dsl) vkd.vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
      if (upload_map) vkd.vkUnmapMemory(dev, upload.mem);
      if (download_map) vkd.vkUnmapMemory(dev, download.mem);
      for (VkBufferAlloc* buf : {&in8, &out8, &a, &b, &c, &upload, &download}) destroy_buffer(vkd, dev, *buf);
      vkd.vkDestroyDevice(dev, nullptr);
    }
    if (inst) vki.vkDestroyInstance(inst, nullptr);
  }

  void barrier(VkPipelineStageFlags src_stage, VkAccessFlags src, VkPipelineStageFlags dst_stage, VkAccessFlags dst) {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = src;
    mb.dstAccessMask = dst;
    vkd.vkCmdPipelineBarrier(cb, src_stage, dst_stage, 0, 1, &mb, 0, nullptr, 0, nullptr);
  }

  bool process(const gpu_image_filters::Image& src, std::uint32_t* dst, std::string& error) override {
    const VkDeviceSize bytes = src.pixel_count() * sizeof(std::uint32_t);
    std::memcpy(upload_map, src.pixels.data(), static_cast<std::size_t>(bytes));

    vkd.vkResetCommandBuffer(cb, 0);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkd.vkBeginCommandBuffer(cb, &bi);

    const VkBufferCopy region{0, 0, bytes};
    vkd.vkCmdCopyBuffer(cb, upload.buf, in8.buf, 1, &region);
    barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_READ_BIT);

    vkd.vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &dset, 0, nullptr);
    const PushConstants pc{src.width, src.height};
    vkd.vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    const std::uint32_t gx = (static_cast<std::uint32_t>(src.width) + kTile - 1) / kTile;
    const std::uint32_t gy = (static_cast<std::uint32_t>(src.height) + kTile - 1) / kTile;
    for (int p = 0; p < kPasses; ++p) {
      if (p > 0) {
        barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
      }
      vkd.vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipes[p]);
      vkd.vkCmdDispatch(cb, gx, gy, 1);
    }

    barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_TRANSFER_READ_BIT);
    vkd.vkCmdCopyBuffer(cb, out8.buf, download.buf, 1, &region);
    barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT,
            VK_ACCESS_HOST_READ_BIT);
    vkd.vkEndCommandBuffer(cb);

    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    if (vkd.vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS || vkd.vkQueueWaitIdle(queue) != VK_SUCCESS) {
      error = "queue submission failed";
      return false;
    }
    std::memcpy(dst, download_map, static_cast<std::size_t>(bytes));
    return true;
  }
};

}  // namespace

bool make_gpu_image_filters_vulkan(const gpgpu::Setup& setup, std::size_t max_pixels,
                                   gpu_image_filters::FilterContextPtr& out, std::string& error) {
  using namespace gpu_image_filters_shader;
  const gpgpu::vendor::VulkanFns* vk = gpgpu::vendor::vulkan();
  if (!vk) {
    error = "Vulkan loader unavailable";
    return false;
  }
  auto ctx = std::make_unique<VulkanFilterContext>();
  gpgpu::vendor::VulkanInstanceFns& vki = ctx->vki;
  gpgpu::vendor::VulkanDeviceFns& vkd = ctx->vkd;
  ctx->device_id = setup.device.id();
  ctx->max_pixels = max_pixels;

  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  app.pApplicationName = "gpu_image_filters";
  app.apiVersion = VK_API_VERSION_1_1;
  VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ici.pApplicationInfo = &app;
  if (vk->vkCreateInstance(&ici, nullptr, &ctx->inst) != VK_SUCCESS) {
    error = "vkCreateInstance failed";
    return false;
  }
  if (!gpgpu::vendor::load_instance_fns(*vk, ctx->inst, vki)) {
    if (vki.vkDestroyInstance) vki.vkDestroyInstance(ctx->inst, nullptr);
    ctx->inst = VK_NULL_HANDLE;
    error = "Vulkan instance entry points unavailable";
    return false;
  }
  VkPhysicalDevice pd = gpgpu::vendor::find_vulkan_device(vki, ctx->inst, setup.device);
  if (!pd) {
    error = "no Vulkan device matched " + setup.device.id();
    return false;
  }
  VkPhysicalDeviceProperties props{};
  vki.vkGetPhysicalDeviceProperties(pd, &props);
  ctx->path = "vulkan(" + std::to_string(VK_API_VERSION_MAJOR(props.apiVersion)) + "." +
              std::to_string(VK_API_VERSION_MINOR(props.apiVersion)) + "." +
              std::to_string(VK_API_VERSION_PATCH(props.apiVersion)) + ")";

  const std::uint32_t qfam = find_queue_family(vki, pd, VK_QUEUE_COMPUTE_BIT);
  if (qfam == UINT32_MAX) {
    error = "no compute queue family";
    return false;
  }
  const float prio = 1.0f;
  VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
  qci.queueFamilyIndex = qfam;
  qci.queueCount = 1;
  qci.pQueuePriorities = &prio;
  VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
  dci.queueCreateInfoCount = 1;
  dci.pQueueCreateInfos = &qci;
  if (vki.vkCreateDevice(pd, &dci, nullptr, &ctx->dev) != VK_SUCCESS) {
    error = "vkCreateDevice failed";
    return false;
  }
  if (!gpgpu::vendor::load_device_fns(vki, ctx->dev, vkd)) {
    if (vkd.vkDestroyDevice) vkd.vkDestroyDevice(ctx->dev, nullptr);
    ctx->dev = VK_NULL_HANDLE;
    error = "Vulkan device entry points unavailable";
    return false;
  }
  vkd.vkGetDeviceQueue(ctx->dev, qfam, 0, &ctx->queue);

  VkPhysicalDeviceMemoryProperties mp{};
  vki.vkGetPhysicalDeviceMemoryProperties(pd, &mp);
  const VkDeviceSize px = max_pixels;
  const VkBufferUsageFlags storage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
  const VkMemoryPropertyFlags local = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
  const VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  bool ok = create_buffer(vkd, ctx->dev, mp, px * 4, storage | VK_BUFFER_USAGE_TRANSFER_DST_BIT, local, ctx->in8) &&
            create_buffer(vkd, ctx->dev, mp, px * 4, storage | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, local, ctx->out8) &&
            create_buffer(vkd, ctx->dev, mp, px * 8, storage, local, ctx->a) &&
            create_buffer(vkd, ctx->dev, mp, px * 8, storage, local, ctx->b) &&
            create_buffer(vkd, ctx->dev, mp, px * 8, storage, local, ctx->c) &&
            create_buffer(vkd, ctx->dev, mp, px * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host, ctx->upload);
  if (ok && !create_buffer(vkd, ctx->dev, mp, px * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                           host | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, ctx->download)) {
    destroy_buffer(vkd, ctx->dev, ctx->download);
    ok = create_buffer(vkd, ctx->dev, mp, px * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host, ctx->download);
  }
  if (!ok || vkd.vkMapMemory(ctx->dev, ctx->upload.mem, 0, VK_WHOLE_SIZE, 0, &ctx->upload_map) != VK_SUCCESS ||
      vkd.vkMapMemory(ctx->dev, ctx->download.mem, 0, VK_WHOLE_SIZE, 0, &ctx->download_map) != VK_SUCCESS) {
    error = "cannot allocate the image buffers";
    return false;
  }

  VkDescriptorSetLayoutBinding binds[kBindings]{};
  for (std::uint32_t i = 0; i < kBindings; ++i) {
    binds[i].binding = i;
    binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    binds[i].descriptorCount = 1;
    binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  }
  VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  dslci.bindingCount = kBindings;
  dslci.pBindings = binds;
  const VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushConstants)};
  VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  plci.setLayoutCount = 1;
  plci.pSetLayouts = &ctx->dsl;
  plci.pushConstantRangeCount = 1;
  plci.pPushConstantRanges = &pcr;
  if (vkd.vkCreateDescriptorSetLayout(ctx->dev, &dslci, nullptr, &ctx->dsl) != VK_SUCCESS ||
      vkd.vkCreatePipelineLayout(ctx->dev, &plci, nullptr, &ctx->layout) != VK_SUCCESS) {
    error = "cannot create the pipeline layout";
    return false;
  }

  const unsigned char* spv[kPasses] = {k_decode_spv_bytes, k_denoise_spv_bytes, k_blur_h_spv_bytes, k_blur_v_spv_bytes,
                                       k_finish_spv_bytes};
  const unsigned int spv_len[kPasses] = {k_decode_spv_bytes_len, k_denoise_spv_bytes_len, k_blur_h_spv_bytes_len,
                                         k_blur_v_spv_bytes_len, k_finish_spv_bytes_len};
  for (int p = 0; p < kPasses; ++p) {
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = spv_len[p];
    smci.pCode = reinterpret_cast<const std::uint32_t*>(spv[p]);
    if (vkd.vkCreateShaderModule(ctx->dev, &smci, nullptr, &ctx->shaders[p]) != VK_SUCCESS) {
      error = "vkCreateShaderModule failed";
      return false;
    }
    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = ctx->shaders[p];
    cpci.stage.pName = "main";
    cpci.layout = ctx->layout;
    if (vkd.vkCreateComputePipelines(ctx->dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &ctx->pipes[p]) != VK_SUCCESS) {
      error = "vkCreateComputePipelines failed";
      return false;
    }
  }

  const VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kBindings};
  VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  dpci.maxSets = 1;
  dpci.poolSizeCount = 1;
  dpci.pPoolSizes = &pool_size;
  if (vkd.vkCreateDescriptorPool(ctx->dev, &dpci, nullptr, &ctx->dpool) != VK_SUCCESS) {
    error = "cannot allocate the descriptor set";
    return false;
  }
  VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  dsai.descriptorPool = ctx->dpool;
  dsai.descriptorSetCount = 1;
  dsai.pSetLayouts = &ctx->dsl;
  if (vkd.vkAllocateDescriptorSets(ctx->dev, &dsai, &ctx->dset) != VK_SUCCESS) {
    error = "cannot allocate the descriptor set";
    return false;
  }
  const VkBuffer bound[kBindings] = {ctx->in8.buf, ctx->a.buf, ctx->b.buf, ctx->c.buf, ctx->out8.buf};
  VkDescriptorBufferInfo infos[kBindings];
  VkWriteDescriptorSet writes[kBindings]{};
  for (std::uint32_t i = 0; i < kBindings; ++i) {
    infos[i] = {bound[i], 0, VK_WHOLE_SIZE};
    writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[i].dstSet = ctx->dset;
    writes[i].dstBinding = i;
    writes[i].descriptorCount = 1;
    writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[i].pBufferInfo = &infos[i];
  }
  vkd.vkUpdateDescriptorSets(ctx->dev, kBindings, writes, 0, nullptr);

  VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  cpci.queueFamilyIndex = qfam;
  if (vkd.vkCreateCommandPool(ctx->dev, &cpci, nullptr, &ctx->cpool) != VK_SUCCESS) {
    error = "cannot allocate the command buffer";
    return false;
  }
  VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  cbai.commandPool = ctx->cpool;
  cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cbai.commandBufferCount = 1;
  if (vkd.vkAllocateCommandBuffers(ctx->dev, &cbai, &ctx->cb) != VK_SUCCESS) {
    error = "cannot allocate the command buffer";
    return false;
  }

  out = std::move(ctx);
  return true;
}

}  // namespace bench
