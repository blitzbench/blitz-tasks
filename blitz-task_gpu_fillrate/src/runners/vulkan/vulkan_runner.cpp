/**
 * @file vulkan_runner.cpp
 * @brief Vulkan fill rate runner.
 *
 * Each frame is one render pass over a device local RGBA8 color attachment: the load op clears it and one instanced
 * draw of a full screen triangle lays kLayers blended layers on top. All frames of a batch go into one command buffer
 * bracketed by timestamps, so the score is device time only. Successive render passes write the same attachment, the
 * external subpass dependency orders them. After the timed batch the target is copied to the host and checked.
 */

#include "vulkan_runner.hpp"

#include <vulkan/vulkan.h>

#include <bench/config.hpp>
#include <bench/vk_utils.hpp>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "fill_params.hpp"
#include "fillrate_fs.spv.inl"
#include "fillrate_vs.spv.inl"

namespace gpu_fillrate {

namespace {

using Clock = std::chrono::steady_clock;

constexpr VkFormat kFormat = VK_FORMAT_R8G8B8A8_UNORM;

// Device entry points beyond gpgpu::vendor's compute table.
struct ExtraFns {
  PFN_vkCreateImage vkCreateImage;
  PFN_vkDestroyImage vkDestroyImage;
  PFN_vkGetImageMemoryRequirements vkGetImageMemoryRequirements;
  PFN_vkBindImageMemory vkBindImageMemory;
  PFN_vkCreateImageView vkCreateImageView;
  PFN_vkDestroyImageView vkDestroyImageView;
  PFN_vkCreateSampler vkCreateSampler;
  PFN_vkDestroySampler vkDestroySampler;
  PFN_vkCreateRenderPass vkCreateRenderPass;
  PFN_vkDestroyRenderPass vkDestroyRenderPass;
  PFN_vkCreateFramebuffer vkCreateFramebuffer;
  PFN_vkDestroyFramebuffer vkDestroyFramebuffer;
  PFN_vkCreateGraphicsPipelines vkCreateGraphicsPipelines;
  PFN_vkCmdBeginRenderPass vkCmdBeginRenderPass;
  PFN_vkCmdEndRenderPass vkCmdEndRenderPass;
  PFN_vkCmdDraw vkCmdDraw;
  PFN_vkCmdCopyBufferToImage vkCmdCopyBufferToImage;
  PFN_vkCmdCopyImageToBuffer vkCmdCopyImageToBuffer;
};

template <typename T>
bool load(const bench::VulkanInstanceFns& vki, VkDevice dev, const char* name, T& fn) {
  fn = reinterpret_cast<T>(vki.vkGetDeviceProcAddr(dev, name));
  return fn != nullptr;
}

bool load_extra(const bench::VulkanInstanceFns& vki, VkDevice dev, ExtraFns& e) {
  return load(vki, dev, "vkCreateImage", e.vkCreateImage) && load(vki, dev, "vkDestroyImage", e.vkDestroyImage) &&
         load(vki, dev, "vkGetImageMemoryRequirements", e.vkGetImageMemoryRequirements) &&
         load(vki, dev, "vkBindImageMemory", e.vkBindImageMemory) &&
         load(vki, dev, "vkCreateImageView", e.vkCreateImageView) &&
         load(vki, dev, "vkDestroyImageView", e.vkDestroyImageView) &&
         load(vki, dev, "vkCreateSampler", e.vkCreateSampler) &&
         load(vki, dev, "vkDestroySampler", e.vkDestroySampler) &&
         load(vki, dev, "vkCreateRenderPass", e.vkCreateRenderPass) &&
         load(vki, dev, "vkDestroyRenderPass", e.vkDestroyRenderPass) &&
         load(vki, dev, "vkCreateFramebuffer", e.vkCreateFramebuffer) &&
         load(vki, dev, "vkDestroyFramebuffer", e.vkDestroyFramebuffer) &&
         load(vki, dev, "vkCreateGraphicsPipelines", e.vkCreateGraphicsPipelines) &&
         load(vki, dev, "vkCmdBeginRenderPass", e.vkCmdBeginRenderPass) &&
         load(vki, dev, "vkCmdEndRenderPass", e.vkCmdEndRenderPass) && load(vki, dev, "vkCmdDraw", e.vkCmdDraw) &&
         load(vki, dev, "vkCmdCopyBufferToImage", e.vkCmdCopyBufferToImage) &&
         load(vki, dev, "vkCmdCopyImageToBuffer", e.vkCmdCopyImageToBuffer);
}

struct Image {
  VkImage image{VK_NULL_HANDLE};
  VkDeviceMemory mem{VK_NULL_HANDLE};
  VkImageView view{VK_NULL_HANDLE};
};

// Owns every Vulkan object of one run; the destructor releases whatever was created.
class Context {
 public:
  Context() = default;
  Context(const Context&) = delete;
  Context& operator=(const Context&) = delete;

  ~Context() {
    if (dev) {
      if (queue) vkd.vkQueueWaitIdle(queue);
      if (qpool) vkd.vkDestroyQueryPool(dev, qpool, nullptr);
      if (cpool) vkd.vkDestroyCommandPool(dev, cpool, nullptr);
      if (pipeline) vkd.vkDestroyPipeline(dev, pipeline, nullptr);
      if (vs) vkd.vkDestroyShaderModule(dev, vs, nullptr);
      if (fs) vkd.vkDestroyShaderModule(dev, fs, nullptr);
      if (playout) vkd.vkDestroyPipelineLayout(dev, playout, nullptr);
      if (dpool) vkd.vkDestroyDescriptorPool(dev, dpool, nullptr);
      if (dsl) vkd.vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
      if (framebuffer) ext.vkDestroyFramebuffer(dev, framebuffer, nullptr);
      if (render_pass) ext.vkDestroyRenderPass(dev, render_pass, nullptr);
      if (sampler) ext.vkDestroySampler(dev, sampler, nullptr);
      for (Image* i : {&target, &texture}) {
        if (i->view) ext.vkDestroyImageView(dev, i->view, nullptr);
        if (i->image) ext.vkDestroyImage(dev, i->image, nullptr);
        if (i->mem) vkd.vkFreeMemory(dev, i->mem, nullptr);
      }
      bench::destroy_buffer(vkd, dev, layers);
      bench::destroy_buffer(vkd, dev, staging);
      vkd.vkDestroyDevice(dev, nullptr);
    }
    if (inst) vki.vkDestroyInstance(inst, nullptr);
  }

  bool make_image(std::uint32_t w, std::uint32_t h, VkImageUsageFlags usage, Image& out) {
    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = kFormat;
    ici.extent = {w, h, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = usage;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (ext.vkCreateImage(dev, &ici, nullptr, &out.image) != VK_SUCCESS) return false;
    VkMemoryRequirements req{};
    ext.vkGetImageMemoryRequirements(dev, out.image, &req);
    const std::uint32_t type =
        bench::find_memory_type(mem_props, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (type == UINT32_MAX) return false;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = type;
    if (vkd.vkAllocateMemory(dev, &ai, nullptr, &out.mem) != VK_SUCCESS) return false;
    if (ext.vkBindImageMemory(dev, out.image, out.mem, 0) != VK_SUCCESS) return false;
    VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vci.image = out.image;
    vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vci.format = kFormat;
    vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    return ext.vkCreateImageView(dev, &vci, nullptr, &out.view) == VK_SUCCESS;
  }

  VkShaderModule make_shader(const unsigned char* spv, std::size_t len) {
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = len;
    smci.pCode = reinterpret_cast<const std::uint32_t*>(spv);
    VkShaderModule m = VK_NULL_HANDLE;
    vkd.vkCreateShaderModule(dev, &smci, nullptr, &m);
    return m;
  }

  VkCommandBuffer begin() {
    vkd.vkResetCommandBuffer(cb, 0);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkd.vkBeginCommandBuffer(cb, &bi);
    return cb;
  }

  bool submit() {
    vkd.vkEndCommandBuffer(cb);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    if (vkd.vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS) return false;
    return vkd.vkQueueWaitIdle(queue) == VK_SUCCESS;
  }

  void image_barrier(VkImage image, VkImageLayout from, VkImageLayout to, VkPipelineStageFlags src_stage,
                     VkAccessFlags src_access, VkPipelineStageFlags dst_stage, VkAccessFlags dst_access) {
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.srcAccessMask = src_access;
    b.dstAccessMask = dst_access;
    b.oldLayout = from;
    b.newLayout = to;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = image;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkd.vkCmdPipelineBarrier(cb, src_stage, dst_stage, 0, 0, nullptr, 0, nullptr, 1, &b);
  }

  bench::VulkanInstanceFns vki{};
  bench::VulkanDeviceFns vkd{};
  ExtraFns ext{};
  VkInstance inst{VK_NULL_HANDLE};
  VkPhysicalDevice pd{VK_NULL_HANDLE};
  VkPhysicalDeviceMemoryProperties mem_props{};
  VkDevice dev{VK_NULL_HANDLE};
  VkQueue queue{VK_NULL_HANDLE};
  Image target;
  Image texture;
  bench::VkBufferAlloc staging;
  bench::VkBufferAlloc layers;
  VkSampler sampler{VK_NULL_HANDLE};
  VkRenderPass render_pass{VK_NULL_HANDLE};
  VkFramebuffer framebuffer{VK_NULL_HANDLE};
  VkDescriptorSetLayout dsl{VK_NULL_HANDLE};
  VkDescriptorPool dpool{VK_NULL_HANDLE};
  VkDescriptorSet dset{VK_NULL_HANDLE};
  VkPipelineLayout playout{VK_NULL_HANDLE};
  VkShaderModule vs{VK_NULL_HANDLE};
  VkShaderModule fs{VK_NULL_HANDLE};
  VkPipeline pipeline{VK_NULL_HANDLE};
  VkCommandPool cpool{VK_NULL_HANDLE};
  VkCommandBuffer cb{VK_NULL_HANDLE};
  VkQueryPool qpool{VK_NULL_HANDLE};
};

bool create_render_pass(Context& c) {
  VkAttachmentDescription att{};
  att.format = kFormat;
  att.samples = VK_SAMPLE_COUNT_1_BIT;
  att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
  att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
  att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
  att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
  att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  att.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
  VkAttachmentReference ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
  VkSubpassDescription sub{};
  sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
  sub.colorAttachmentCount = 1;
  sub.pColorAttachments = &ref;
  // Orders the clear of a frame after the blending of the previous one on the same attachment.
  VkSubpassDependency dep{};
  dep.srcSubpass = VK_SUBPASS_EXTERNAL;
  dep.dstSubpass = 0;
  dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
  dep.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
  dep.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
  dep.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
  VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
  rpci.attachmentCount = 1;
  rpci.pAttachments = &att;
  rpci.subpassCount = 1;
  rpci.pSubpasses = &sub;
  rpci.dependencyCount = 1;
  rpci.pDependencies = &dep;
  if (c.ext.vkCreateRenderPass(c.dev, &rpci, nullptr, &c.render_pass) != VK_SUCCESS) return false;
  VkFramebufferCreateInfo fci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
  fci.renderPass = c.render_pass;
  fci.attachmentCount = 1;
  fci.pAttachments = &c.target.view;
  fci.width = kWidth;
  fci.height = kHeight;
  fci.layers = 1;
  return c.ext.vkCreateFramebuffer(c.dev, &fci, nullptr, &c.framebuffer) == VK_SUCCESS;
}

bool create_pipeline(Context& c) {
  using namespace gpu_fillrate_shader;
  VkDescriptorSetLayoutBinding binds[2]{};
  binds[0] = {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
  binds[1] = {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
  VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  dslci.bindingCount = 2;
  dslci.pBindings = binds;
  if (c.vkd.vkCreateDescriptorSetLayout(c.dev, &dslci, nullptr, &c.dsl) != VK_SUCCESS) return false;

  VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  plci.setLayoutCount = 1;
  plci.pSetLayouts = &c.dsl;
  if (c.vkd.vkCreatePipelineLayout(c.dev, &plci, nullptr, &c.playout) != VK_SUCCESS) return false;

  c.vs = c.make_shader(k_fillrate_vs_spv_bytes, k_fillrate_vs_spv_bytes_len);
  c.fs = c.make_shader(k_fillrate_fs_spv_bytes, k_fillrate_fs_spv_bytes_len);
  if (!c.vs || !c.fs) return false;
  VkPipelineShaderStageCreateInfo stages[2]{};
  stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
  stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
  stages[0].module = c.vs;
  stages[0].pName = "main";
  stages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
  stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
  stages[1].module = c.fs;
  stages[1].pName = "main";

  VkPipelineVertexInputStateCreateInfo vin{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
  VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
  ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
  const VkViewport viewport{0.0f, 0.0f, static_cast<float>(kWidth), static_cast<float>(kHeight), 0.0f, 1.0f};
  const VkRect2D scissor{{0, 0}, {kWidth, kHeight}};
  VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
  vp.viewportCount = 1;
  vp.pViewports = &viewport;
  vp.scissorCount = 1;
  vp.pScissors = &scissor;
  VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
  rs.polygonMode = VK_POLYGON_MODE_FILL;
  rs.cullMode = VK_CULL_MODE_NONE;
  rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
  rs.lineWidth = 1.0f;
  VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
  ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
  VkPipelineColorBlendAttachmentState blend{};
  blend.blendEnable = VK_TRUE;
  blend.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
  blend.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
  blend.colorBlendOp = VK_BLEND_OP_ADD;
  blend.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
  blend.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
  blend.alphaBlendOp = VK_BLEND_OP_ADD;
  blend.colorWriteMask =
      VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
  VkPipelineColorBlendStateCreateInfo cbs{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
  cbs.attachmentCount = 1;
  cbs.pAttachments = &blend;

  VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
  gpci.stageCount = 2;
  gpci.pStages = stages;
  gpci.pVertexInputState = &vin;
  gpci.pInputAssemblyState = &ia;
  gpci.pViewportState = &vp;
  gpci.pRasterizationState = &rs;
  gpci.pMultisampleState = &ms;
  gpci.pColorBlendState = &cbs;
  gpci.layout = c.playout;
  gpci.renderPass = c.render_pass;
  gpci.subpass = 0;
  return c.ext.vkCreateGraphicsPipelines(c.dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &c.pipeline) == VK_SUCCESS;
}

// Uploads the texture and the layer table and binds both to the descriptor set.
bool upload_inputs(Context& c) {
  const std::vector<std::uint8_t> tex = make_texture();
  const std::array<Layer, kLayers> layer_table = make_layers();
  const VkDeviceSize target_bytes = static_cast<VkDeviceSize>(kWidth) * kHeight * 4;

  // The staging buffer later receives the finished frame, so it is sized for the target.
  constexpr VkMemoryPropertyFlags host =
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  if (!bench::create_buffer(c.vkd, c.dev, c.mem_props, target_bytes,
                            VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, host, c.staging) ||
      !bench::create_buffer(c.vkd, c.dev, c.mem_props, sizeof(layer_table), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, host,
                            c.layers))
    return false;

  void* mapped = nullptr;
  if (c.vkd.vkMapMemory(c.dev, c.layers.mem, 0, sizeof(layer_table), 0, &mapped) != VK_SUCCESS) return false;
  std::memcpy(mapped, layer_table.data(), sizeof(layer_table));
  c.vkd.vkUnmapMemory(c.dev, c.layers.mem);
  if (c.vkd.vkMapMemory(c.dev, c.staging.mem, 0, tex.size(), 0, &mapped) != VK_SUCCESS) return false;
  std::memcpy(mapped, tex.data(), tex.size());
  c.vkd.vkUnmapMemory(c.dev, c.staging.mem);

  VkCommandBuffer cb = c.begin();
  c.image_barrier(c.texture.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                  VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
  VkBufferImageCopy region{};
  region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
  region.imageExtent = {kTexSize, kTexSize, 1};
  c.ext.vkCmdCopyBufferToImage(cb, c.staging.buf, c.texture.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
  c.image_barrier(c.texture.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                  VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                  VK_ACCESS_SHADER_READ_BIT);
  if (!c.submit()) return false;

  VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
  sci.magFilter = VK_FILTER_LINEAR;
  sci.minFilter = VK_FILTER_LINEAR;
  sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
  sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
  sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
  sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
  sci.maxLod = 0.0f;
  if (c.ext.vkCreateSampler(c.dev, &sci, nullptr, &c.sampler) != VK_SUCCESS) return false;

  const VkDescriptorPoolSize sizes[2] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1},
                                         {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1}};
  VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  dpci.maxSets = 1;
  dpci.poolSizeCount = 2;
  dpci.pPoolSizes = sizes;
  if (c.vkd.vkCreateDescriptorPool(c.dev, &dpci, nullptr, &c.dpool) != VK_SUCCESS) return false;
  VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  dsai.descriptorPool = c.dpool;
  dsai.descriptorSetCount = 1;
  dsai.pSetLayouts = &c.dsl;
  if (c.vkd.vkAllocateDescriptorSets(c.dev, &dsai, &c.dset) != VK_SUCCESS) return false;
  const VkDescriptorImageInfo dii{c.sampler, c.texture.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
  const VkDescriptorBufferInfo dbi{c.layers.buf, 0, VK_WHOLE_SIZE};
  VkWriteDescriptorSet wr[2]{};
  for (std::uint32_t i = 0; i < 2; ++i) {
    wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    wr[i].dstSet = c.dset;
    wr[i].dstBinding = i;
    wr[i].descriptorCount = 1;
  }
  wr[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  wr[0].pImageInfo = &dii;
  wr[1].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
  wr[1].pBufferInfo = &dbi;
  c.vkd.vkUpdateDescriptorSets(c.dev, 2, wr, 0, nullptr);
  return true;
}

}  // namespace

bench::RunResult run_fillrate_vulkan(const gpgpu::Setup& setup) {
  bench::RunResult r;
  r.score_unit = "mpixels/s";
  r.path = "raster(rgba8 blend)";

  const gpgpu::vendor::VulkanFns* vk = gpgpu::vendor::vulkan();
  if (!vk) {
    r.error = "Vulkan loader unavailable";
    return r;
  }

  Context c;
  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  app.pApplicationName = "gpu_fillrate";
  app.apiVersion = VK_API_VERSION_1_1;
  VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ici.pApplicationInfo = &app;
  if (vk->vkCreateInstance(&ici, nullptr, &c.inst) != VK_SUCCESS) {
    r.error = "vkCreateInstance failed";
    return r;
  }
  if (!gpgpu::vendor::load_instance_fns(*vk, c.inst, c.vki)) {
    r.error = "Vulkan instance entry points unavailable";
    return r;
  }
  c.pd = gpgpu::vendor::find_vulkan_device(c.vki, c.inst, setup.device);
  if (!c.pd) {
    r.error = "no Vulkan device matched " + setup.device.id();
    return r;
  }

  VkPhysicalDeviceProperties props{};
  c.vki.vkGetPhysicalDeviceProperties(c.pd, &props);
  c.vki.vkGetPhysicalDeviceMemoryProperties(c.pd, &c.mem_props);

  const std::uint32_t qfam = bench::find_queue_family(c.vki, c.pd, VK_QUEUE_GRAPHICS_BIT);
  if (qfam == UINT32_MAX) {
    r.supported = false;
    r.path = "unsupported(no graphics queue)";
    return r;
  }
  std::uint32_t nfam = 0;
  c.vki.vkGetPhysicalDeviceQueueFamilyProperties(c.pd, &nfam, nullptr);
  std::vector<VkQueueFamilyProperties> fams(nfam);
  c.vki.vkGetPhysicalDeviceQueueFamilyProperties(c.pd, &nfam, fams.data());
  const bool timestamps = fams[qfam].timestampValidBits != 0 && props.limits.timestampPeriod > 0.0f;

  const float prio = 1.0f;
  VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
  qci.queueFamilyIndex = qfam;
  qci.queueCount = 1;
  qci.pQueuePriorities = &prio;
  VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
  dci.queueCreateInfoCount = 1;
  dci.pQueueCreateInfos = &qci;
  if (c.vki.vkCreateDevice(c.pd, &dci, nullptr, &c.dev) != VK_SUCCESS) {
    r.error = "vkCreateDevice failed";
    return r;
  }
  if (!gpgpu::vendor::load_device_fns(c.vki, c.dev, c.vkd) || !load_extra(c.vki, c.dev, c.ext)) {
    r.error = "Vulkan device entry points unavailable";
    return r;
  }
  c.vkd.vkGetDeviceQueue(c.dev, qfam, 0, &c.queue);

  VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  cpci.queueFamilyIndex = qfam;
  cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  if (c.vkd.vkCreateCommandPool(c.dev, &cpci, nullptr, &c.cpool) != VK_SUCCESS) {
    r.error = "vkCreateCommandPool failed";
    return r;
  }
  VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  cbai.commandPool = c.cpool;
  cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cbai.commandBufferCount = 1;
  if (c.vkd.vkAllocateCommandBuffers(c.dev, &cbai, &c.cb) != VK_SUCCESS) {
    r.error = "vkAllocateCommandBuffers failed";
    return r;
  }

  if (!c.make_image(kWidth, kHeight, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, c.target) ||
      !c.make_image(kTexSize, kTexSize, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, c.texture)) {
    r.error = "image allocation failed";
    return r;
  }
  if (!create_render_pass(c)) {
    r.error = "render pass creation failed";
    return r;
  }
  if (!create_pipeline(c)) {
    r.error = "graphics pipeline creation failed";
    return r;
  }
  if (!upload_inputs(c)) {
    r.error = "texture upload failed";
    return r;
  }
  if (timestamps) c.qpool = bench::create_timestamp_pool(c.vkd, c.dev, 2);

  VkClearValue clear{};
  for (int i = 0; i < 4; ++i) clear.color.float32[i] = static_cast<float>(kClearBytes[i]) / 255.0f;

  // Renders `frames` frames in one submission and returns their device time in seconds.
  auto render = [&](int frames) -> double {
    VkCommandBuffer cb = c.begin();
    if (c.qpool) {
      c.vkd.vkCmdResetQueryPool(cb, c.qpool, 0, 2);
      c.vkd.vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, c.qpool, 0);
    }
    VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    rpbi.renderPass = c.render_pass;
    rpbi.framebuffer = c.framebuffer;
    rpbi.renderArea = {{0, 0}, {kWidth, kHeight}};
    rpbi.clearValueCount = 1;
    rpbi.pClearValues = &clear;
    for (int f = 0; f < frames; ++f) {
      c.ext.vkCmdBeginRenderPass(cb, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
      c.vkd.vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, c.pipeline);
      c.vkd.vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, c.playout, 0, 1, &c.dset, 0, nullptr);
      c.ext.vkCmdDraw(cb, 3, kLayers, 0, 0);
      c.ext.vkCmdEndRenderPass(cb);
    }
    if (c.qpool) c.vkd.vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, c.qpool, 1);
    const Clock::time_point t0 = Clock::now();
    if (!c.submit()) return -1.0;
    const double host_secs = std::chrono::duration<double>(Clock::now() - t0).count();
    double secs = 0.0;
    if (c.qpool && bench::read_timestamp_span(c.vkd, c.dev, c.qpool, props.limits.timestampPeriod, secs)) return secs;
    return host_secs;
  };

  for (int w = 0; w < bench::kWarmups; ++w) {
    if (render(1) < 0.0) {
      r.error = "queue submission failed";
      return r;
    }
  }
  const double t_once = render(1);
  const int frames = bench::calibrate_repeats(t_once, bench::kComputeTargetSeconds, bench::kComputeRepCap);
  const double secs = render(frames);
  if (t_once < 0.0 || secs <= 0.0) {
    r.error = "queue submission failed";
    return r;
  }

  // Copy the last frame to the host and check it against the reference.
  VkCommandBuffer cb = c.begin();
  c.image_barrier(c.target.image, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                  VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                  VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
  VkBufferImageCopy region{};
  region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
  region.imageExtent = {kWidth, kHeight, 1};
  c.ext.vkCmdCopyImageToBuffer(cb, c.target.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, c.staging.buf, 1, &region);
  VkMemoryBarrier to_host{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  to_host.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  to_host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
  c.vkd.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &to_host, 0,
                             nullptr, 0, nullptr);
  if (!c.submit()) {
    r.error = "frame read back failed";
    return r;
  }
  void* mapped = nullptr;
  if (c.vkd.vkMapMemory(c.dev, c.staging.mem, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS) {
    r.error = "vkMapMemory failed";
    return r;
  }
  const bool ok = check_frame(static_cast<const std::uint8_t*>(mapped), static_cast<std::size_t>(kWidth) * 4, r.error);
  c.vkd.vkUnmapMemory(c.dev, c.staging.mem);
  if (!ok) return r;

  r.work = kPixelsPerFrame * static_cast<std::uint64_t>(frames);
  r.measured = std::chrono::duration<double>{secs};
  r.timings.kernel_compute = r.measured;
  r.score = static_cast<double>(r.work) / secs / 1.0e6;
  r.correct = true;
  r.info = {{"resolution", std::to_string(kWidth) + "x" + std::to_string(kHeight)},
            {"layers", std::to_string(kLayers)},
            {"frames", std::to_string(frames)},
            {"timing", c.qpool ? "gpu timestamps" : "host clock"}};
  return r;
}

}  // namespace gpu_fillrate
