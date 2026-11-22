/*
 * CUDA / HIP kernels of the filter chain. Included by the CUDA and the ROCm runner after <cuda_fp16.h> or
 * <hip/hip_fp16.h>, inside an anonymous namespace so the two runners never share a kernel symbol.
 */
#define FK_FN __device__ inline
#define FK_GLOBAL
#define FK_HALF __half
#include "filter_math.h"

__device__ inline FkRgba fk_load(const __half* p, int i) {
  const __half2* q = reinterpret_cast<const __half2*>(p) + 2 * i;
  const float2 rg = __half22float2(q[0]);
  const float2 ba = __half22float2(q[1]);
  FkRgba c;
  c.r = rg.x;
  c.g = rg.y;
  c.b = ba.x;
  c.a = ba.y;
  return c;
}

__device__ inline void fk_store(__half* p, int i, FkRgba c) {
  __half2* q = reinterpret_cast<__half2*>(p) + 2 * i;
  q[0] = __floats2half2_rn(c.r, c.g);
  q[1] = __floats2half2_rn(c.b, c.a);
}

#include "filter_kernels.h"

#define FK_PIXEL_OR_RETURN                             \
  const int x = blockIdx.x * blockDim.x + threadIdx.x; \
  const int y = blockIdx.y * blockDim.y + threadIdx.y; \
  if (x >= w || y >= h) return

__global__ void fk_decode(const unsigned int* src, __half* dst, int w, int h) {
  FK_PIXEL_OR_RETURN;
  fk_decode_px(src, dst, w, x, y);
}

__global__ void fk_denoise(const __half* src, __half* dst, int w, int h) {
  FK_PIXEL_OR_RETURN;
  fk_denoise_px(src, dst, w, h, x, y);
}

__global__ void fk_blur(const __half* src, __half* dst, int w, int h, int horizontal) {
  FK_PIXEL_OR_RETURN;
  fk_blur_px(src, dst, w, h, x, y, horizontal);
}

__global__ void fk_finish(const __half* sharp, const __half* blurred, unsigned int* dst, int w, int h) {
  FK_PIXEL_OR_RETURN;
  fk_finish_px(sharp, blurred, dst, w, x, y);
}
