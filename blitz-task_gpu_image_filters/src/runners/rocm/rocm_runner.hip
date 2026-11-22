/**
 * @file rocm_runner.hip
 * @brief ROCm (HIP) runner of gpu_image_filters.
 *
 * Plain hipMemcpy from and to the pageable host image, like an application that hands the GPU its own buffers.
 * RunResult.path is "hip(<gcnArchName>)".
 */
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <gpgpu/vendor.hpp>
#include <memory>
#include <string>

#include "rocm_runner.hpp"

namespace {
#include "filter_device.cuh"
}  // namespace

namespace bench {

namespace {

struct HipFilterContext : gpu_image_filters::FilterContext {
  int device{-1};
  unsigned int* in8{nullptr};
  unsigned int* out8{nullptr};
  __half* a{nullptr};
  __half* b{nullptr};
  __half* c{nullptr};

  ~HipFilterContext() override {
    if (device < 0) return;
    (void)hipSetDevice(device);
    (void)hipFree(in8);
    (void)hipFree(out8);
    (void)hipFree(a);
    (void)hipFree(b);
    (void)hipFree(c);
  }

  bool process(const gpu_image_filters::Image& src, std::uint32_t* dst, std::string& error) override {
    const int w = src.width, h = src.height;
    const std::size_t bytes = src.pixel_count() * sizeof(std::uint32_t);
    (void)hipSetDevice(device);
    if (hipMemcpy(in8, src.pixels.data(), bytes, hipMemcpyHostToDevice) != hipSuccess) {
      error = "upload failed";
      return false;
    }
    const dim3 block(FK_TILE, FK_TILE);
    const dim3 grid((w + FK_TILE - 1) / FK_TILE, (h + FK_TILE - 1) / FK_TILE);
    fk_decode<<<grid, block>>>(in8, a, w, h);
    fk_denoise<<<grid, block>>>(a, b, w, h);
    fk_blur<<<grid, block>>>(b, c, w, h, 1);
    fk_blur<<<grid, block>>>(c, a, w, h, 0);
    fk_finish<<<grid, block>>>(b, a, out8, w, h);
    const hipError_t launch = hipGetLastError();
    if (launch != hipSuccess) {
      error = std::string("kernel launch failed: ") + hipGetErrorString(launch);
      return false;
    }
    const hipError_t copy = hipMemcpy(dst, out8, bytes, hipMemcpyDeviceToHost);
    if (copy != hipSuccess) {
      error = std::string("filter chain or download failed: ") + hipGetErrorString(copy);
      return false;
    }
    return true;
  }
};

}  // namespace

bool make_gpu_image_filters_rocm(const gpgpu::Setup& setup, std::size_t max_pixels,
                                 gpu_image_filters::FilterContextPtr& out, std::string& error) {
  auto ctx = std::make_unique<HipFilterContext>();
  ctx->device_id = setup.device.id();
  ctx->max_pixels = max_pixels;
  const int device = gpgpu::vendor::find_hip_device(setup.device).value_or(-1);
  if (device < 0) {
    error = "no HIP device matched " + setup.device.id();
    return false;
  }
  if (hipSetDevice(device) != hipSuccess) {
    error = "hipSetDevice failed";
    return false;
  }
  ctx->device = device;

  hipDeviceProp_t prop{};
  (void)hipGetDeviceProperties(&prop, device);
  ctx->path = std::string("hip(") + prop.gcnArchName + ")";

  const std::size_t px = max_pixels;
  if (hipMalloc(&ctx->in8, px * 4) != hipSuccess || hipMalloc(&ctx->out8, px * 4) != hipSuccess ||
      hipMalloc(&ctx->a, px * 8) != hipSuccess || hipMalloc(&ctx->b, px * 8) != hipSuccess ||
      hipMalloc(&ctx->c, px * 8) != hipSuccess) {
    error = "cannot allocate the image buffers";
    return false;
  }
  out = std::move(ctx);
  return true;
}

}  // namespace bench
