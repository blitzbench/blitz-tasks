/**
 * @file opencl_runner.cpp
 * @brief OpenCL runner of gpu_image_filters.
 *
 * The program is assembled from the shared kernel headers (filter_sources.inl, generated at configure time) between
 * an OpenCL prelude and the kernel entry points. Intermediate images are held as half and converted with
 * vload_half4 / vstore_half4, which are core OpenCL, so no cl_khr_fp16 is needed. RunResult.path is
 * "opencl(<device OpenCL version>)".
 */
#include "opencl_runner.hpp"

#include <CL/cl.h>

#include <bench/cl_utils.hpp>
#include <cstdint>
#include <gpgpu/vendor.hpp>
#include <memory>
#include <string>

#include "filter_sources.inl"

namespace bench {

namespace {

constexpr std::size_t kTile = 16;

const char* const kPrelude = R"CLC(
#define FK_FN
#define FK_GLOBAL __global
#define FK_HALF half
)CLC";

const char* const kAccessors = R"CLC(
FkRgba fk_load(__global const half* p, int i) {
  const float4 v = vload_half4(i, p);
  FkRgba c;
  c.r = v.x;
  c.g = v.y;
  c.b = v.z;
  c.a = v.w;
  return c;
}

void fk_store(__global half* p, int i, FkRgba c) { vstore_half4((float4)(c.r, c.g, c.b, c.a), i, p); }
)CLC";

const char* const kEntryPoints = R"CLC(
#define FK_PIXEL_OR_RETURN               \
  const int x = (int)get_global_id(0);   \
  const int y = (int)get_global_id(1);   \
  if (x >= w || y >= h) return

__kernel void fk_decode(__global const unsigned int* src, __global half* dst, int w, int h) {
  FK_PIXEL_OR_RETURN;
  fk_decode_px(src, dst, w, x, y);
}

__kernel void fk_denoise(__global const half* src, __global half* dst, int w, int h) {
  FK_PIXEL_OR_RETURN;
  fk_denoise_px(src, dst, w, h, x, y);
}

__kernel void fk_blur(__global const half* src, __global half* dst, int w, int h, int horizontal) {
  FK_PIXEL_OR_RETURN;
  fk_blur_px(src, dst, w, h, x, y, horizontal);
}

__kernel void fk_finish(__global const half* sharp, __global const half* blurred, __global unsigned int* dst,
                        int w, int h) {
  FK_PIXEL_OR_RETURN;
  fk_finish_px(sharp, blurred, dst, w, x, y);
}
)CLC";

struct OpenClFilterContext : gpu_image_filters::FilterContext {
  gpgpu::vendor::OpenClFns cl{};
  cl_context ctx{nullptr};
  cl_command_queue queue{nullptr};
  cl_program program{nullptr};
  cl_kernel decode{nullptr}, denoise{nullptr}, blur{nullptr}, finish{nullptr};
  cl_mem in8{nullptr}, out8{nullptr}, a{nullptr}, b{nullptr}, c{nullptr};

  ~OpenClFilterContext() override {
    for (cl_kernel k : {decode, denoise, blur, finish})
      if (k) cl.clReleaseKernel(k);
    if (program) cl.clReleaseProgram(program);
    for (cl_mem m : {in8, out8, a, b, c})
      if (m) cl.clReleaseMemObject(m);
    if (queue) cl.clReleaseCommandQueue(queue);
    if (ctx) cl.clReleaseContext(ctx);
  }

  bool launch(cl_kernel kernel, int w, int h) {
    const std::size_t global[2] = {(w + kTile - 1) / kTile * kTile, (h + kTile - 1) / kTile * kTile};
    const std::size_t local[2] = {kTile, kTile};
    return cl.clEnqueueNDRangeKernel(queue, kernel, 2, nullptr, global, local, 0, nullptr, nullptr) == CL_SUCCESS;
  }

  bool process(const gpu_image_filters::Image& src, std::uint32_t* dst, std::string& error) override {
    const int w = src.width, h = src.height;
    const std::size_t bytes = src.pixel_count() * sizeof(std::uint32_t);
    if (cl.clEnqueueWriteBuffer(queue, in8, CL_FALSE, 0, bytes, src.pixels.data(), 0, nullptr, nullptr) != CL_SUCCESS) {
      error = "upload failed";
      return false;
    }

    auto set = [this](cl_kernel k, cl_uint index, const auto& value) {
      cl.clSetKernelArg(k, index, sizeof(value), &value);
    };
    const int horizontal = 1, vertical = 0;
    set(decode, 0, in8), set(decode, 1, a), set(decode, 2, w), set(decode, 3, h);
    set(denoise, 0, a), set(denoise, 1, b), set(denoise, 2, w), set(denoise, 3, h);
    set(finish, 0, b), set(finish, 1, a), set(finish, 2, out8), set(finish, 3, w), set(finish, 4, h);
    set(blur, 2, w), set(blur, 3, h);

    bool ok = launch(decode, w, h) && launch(denoise, w, h);
    set(blur, 0, b), set(blur, 1, c), set(blur, 4, horizontal);
    ok = ok && launch(blur, w, h);
    // The argument values are captured at enqueue time, so the kernel object can be reused for the second pass.
    set(blur, 0, c), set(blur, 1, a), set(blur, 4, vertical);
    ok = ok && launch(blur, w, h) && launch(finish, w, h);
    if (!ok) {
      error = "kernel launch failed";
      return false;
    }

    const cl_int read = cl.clEnqueueReadBuffer(queue, out8, CL_TRUE, 0, bytes, dst, 0, nullptr, nullptr);
    if (read != CL_SUCCESS) {
      error = "filter chain or download failed, err=" + std::to_string(read);
      return false;
    }
    return true;
  }
};

}  // namespace

bool make_gpu_image_filters_opencl(const gpgpu::Setup& setup, std::size_t max_pixels,
                                   gpu_image_filters::FilterContextPtr& out, std::string& error) {
  const gpgpu::vendor::OpenClFns* fns = gpgpu::vendor::opencl();
  if (!fns) {
    error = "OpenCL loader unavailable";
    return false;
  }
  auto ctx = std::make_unique<OpenClFilterContext>();
  const gpgpu::vendor::OpenClFns& cl = ctx->cl = *fns;
  ctx->device_id = setup.device.id();
  ctx->max_pixels = max_pixels;

  cl_device_id dev = gpgpu::vendor::find_opencl_device(cl, setup.device);
  if (!dev) {
    error = "no OpenCL device matched " + setup.device.name();
    return false;
  }
  ctx->path = "opencl(" + cl_info_string(cl, dev, CL_DEVICE_VERSION) + ")";

  cl_int err = CL_SUCCESS;
  ctx->ctx = cl.clCreateContext(nullptr, 1, &dev, nullptr, nullptr, &err);
  if (!ctx->ctx) {
    error = "clCreateContext err=" + std::to_string(err);
    return false;
  }
  ctx->queue = cl.clCreateCommandQueueWithProperties(ctx->ctx, dev, nullptr, &err);
  if (!ctx->queue) {
    error = "clCreateCommandQueueWithProperties err=" + std::to_string(err);
    return false;
  }

  const std::string source = std::string(kPrelude) + gpu_image_filters_src::kFilterMath + kAccessors +
                             gpu_image_filters_src::kFilterKernels + kEntryPoints;
  std::string log;
  ctx->program = build_program_with_log(cl, ctx->ctx, dev, source.c_str(), nullptr, log);
  if (!ctx->program) {
    error = "OpenCL build failed: " + log;
    return false;
  }
  ctx->decode = cl.clCreateKernel(ctx->program, "fk_decode", &err);
  ctx->denoise = cl.clCreateKernel(ctx->program, "fk_denoise", &err);
  ctx->blur = cl.clCreateKernel(ctx->program, "fk_blur", &err);
  ctx->finish = cl.clCreateKernel(ctx->program, "fk_finish", &err);
  if (!ctx->decode || !ctx->denoise || !ctx->blur || !ctx->finish) {
    error = "clCreateKernel err=" + std::to_string(err);
    return false;
  }

  auto alloc = [&](std::size_t bytes) { return cl.clCreateBuffer(ctx->ctx, CL_MEM_READ_WRITE, bytes, nullptr, &err); };
  ctx->in8 = alloc(max_pixels * 4);
  ctx->out8 = alloc(max_pixels * 4);
  ctx->a = alloc(max_pixels * 8);
  ctx->b = alloc(max_pixels * 8);
  ctx->c = alloc(max_pixels * 8);
  if (!ctx->in8 || !ctx->out8 || !ctx->a || !ctx->b || !ctx->c) {
    error = "cannot allocate the image buffers";
    return false;
  }
  out = std::move(ctx);
  return true;
}

}  // namespace bench
