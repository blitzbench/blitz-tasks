/**
 * @file cuda_runner.cu
 * @brief CUDA runner of gpu_image_filters.
 *
 * Plain cudaMemcpy from and to the pageable host image, like an application that hands the GPU its own buffers.
 * RunResult.path is "cuda(sm_<major><minor>)".
 */
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <gpgpu/vendor.hpp>
#include <memory>
#include <string>

#include "cuda_runner.hpp"

namespace {
#include "filter_device.cuh"
}  // namespace

namespace bench {

namespace {

struct CudaFilterContext : gpu_image_filters::FilterContext {
  int device{-1};
  unsigned int* in8{nullptr};
  unsigned int* out8{nullptr};
  __half* a{nullptr};
  __half* b{nullptr};
  __half* c{nullptr};

  ~CudaFilterContext() override {
    if (device < 0) return;
    (void)cudaSetDevice(device);
    (void)cudaFree(in8);
    (void)cudaFree(out8);
    (void)cudaFree(a);
    (void)cudaFree(b);
    (void)cudaFree(c);
  }

  bool process(const gpu_image_filters::Image& src, std::uint32_t* dst, std::string& error) override {
    const int w = src.width, h = src.height;
    const std::size_t bytes = src.pixel_count() * sizeof(std::uint32_t);
    (void)cudaSetDevice(device);
    if (cudaMemcpy(in8, src.pixels.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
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
    const cudaError_t launch = cudaGetLastError();
    if (launch != cudaSuccess) {
      error = std::string("kernel launch failed: ") + cudaGetErrorString(launch);
      return false;
    }
    const cudaError_t copy = cudaMemcpy(dst, out8, bytes, cudaMemcpyDeviceToHost);
    if (copy != cudaSuccess) {
      error = std::string("filter chain or download failed: ") + cudaGetErrorString(copy);
      return false;
    }
    return true;
  }
};

}  // namespace

bool make_gpu_image_filters_cuda(const gpgpu::Setup& setup, std::size_t max_pixels,
                                 gpu_image_filters::FilterContextPtr& out, std::string& error) {
  auto ctx = std::make_unique<CudaFilterContext>();
  ctx->device_id = setup.device.id();
  ctx->max_pixels = max_pixels;
  const int device = gpgpu::vendor::find_cuda_device(setup.device).value_or(-1);
  if (device < 0) {
    error = "no CUDA device matched " + setup.device.id();
    return false;
  }
  if (cudaSetDevice(device) != cudaSuccess) {
    error = "cudaSetDevice failed";
    return false;
  }
  ctx->device = device;

  cudaDeviceProp prop{};
  (void)cudaGetDeviceProperties(&prop, device);
  ctx->path = "cuda(sm_" + std::to_string(prop.major) + std::to_string(prop.minor) + ")";

  const std::size_t px = max_pixels;
  if (cudaMalloc(&ctx->in8, px * 4) != cudaSuccess || cudaMalloc(&ctx->out8, px * 4) != cudaSuccess ||
      cudaMalloc(&ctx->a, px * 8) != cudaSuccess || cudaMalloc(&ctx->b, px * 8) != cudaSuccess ||
      cudaMalloc(&ctx->c, px * 8) != cudaSuccess) {
    error = "cannot allocate the image buffers";
    return false;
  }
  out = std::move(ctx);
  return true;
}

}  // namespace bench
