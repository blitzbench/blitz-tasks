/**
 * @file metal_runner.mm
 * @brief Metal runner of gpu_image_filters.
 *
 * The library is compiled at runtime from the shared kernel headers (filter_sources.inl) between a Metal prelude and
 * the kernel entry points. The 8 bit input and output images are shared storage buffers the host copies into and out
 * of, the fp16 intermediates are private to the GPU. RunResult.path is "metal(<device name>)".
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metal_runner.hpp"

#include <gpgpu/vendor.hpp>

#include <cstdint>
#include <cstring>
#include <memory>
#include <string>

#include "filter_sources.inl"

namespace bench {

namespace {

constexpr NSUInteger kTile = 16;

const char* const kPrelude = R"MSL(
#include <metal_stdlib>
using namespace metal;

#define FK_FN inline
#define FK_GLOBAL device
#define FK_HALF half
)MSL";

const char* const kAccessors = R"MSL(
inline FkRgba fk_load(device const half* p, int i) {
  FkRgba c;
  c.r = float(p[4 * i]);
  c.g = float(p[4 * i + 1]);
  c.b = float(p[4 * i + 2]);
  c.a = float(p[4 * i + 3]);
  return c;
}

inline void fk_store(device half* p, int i, FkRgba c) {
  p[4 * i] = half(c.r);
  p[4 * i + 1] = half(c.g);
  p[4 * i + 2] = half(c.b);
  p[4 * i + 3] = half(c.a);
}
)MSL";

const char* const kEntryPoints = R"MSL(
struct FkDims {
  int w;
  int h;
  int horizontal;
};

#define FK_PIXEL_OR_RETURN          \
  const int x = int(gid.x);         \
  const int y = int(gid.y);         \
  if (x >= d.w || y >= d.h) return

kernel void fk_decode(device const unsigned int* src [[buffer(0)]], device half* dst [[buffer(1)]],
                      constant FkDims& d [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  FK_PIXEL_OR_RETURN;
  fk_decode_px(src, dst, d.w, x, y);
}

kernel void fk_denoise(device const half* src [[buffer(0)]], device half* dst [[buffer(1)]],
                       constant FkDims& d [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  FK_PIXEL_OR_RETURN;
  fk_denoise_px(src, dst, d.w, d.h, x, y);
}

kernel void fk_blur(device const half* src [[buffer(0)]], device half* dst [[buffer(1)]],
                    constant FkDims& d [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  FK_PIXEL_OR_RETURN;
  fk_blur_px(src, dst, d.w, d.h, x, y, d.horizontal);
}

kernel void fk_finish(device const half* sharp [[buffer(0)]], device const half* blurred [[buffer(1)]],
                      device unsigned int* dst [[buffer(2)]], constant FkDims& d [[buffer(3)]],
                      uint2 gid [[thread_position_in_grid]]) {
  FK_PIXEL_OR_RETURN;
  fk_finish_px(sharp, blurred, dst, d.w, x, y);
}
)MSL";

struct FkDims {
  std::int32_t w;
  std::int32_t h;
  std::int32_t horizontal;
};

struct MetalFilterContext : gpu_image_filters::FilterContext {
  id<MTLDevice> device{nil};
  id<MTLCommandQueue> queue{nil};
  id<MTLComputePipelineState> decode{nil}, denoise{nil}, blur{nil}, finish{nil};
  id<MTLBuffer> in8{nil}, out8{nil}, a{nil}, b{nil}, c{nil};

  // This file is compiled without ARC: the context owns one reference to every handle above and releases it here.
  ~MetalFilterContext() override {
    [decode release];
    [denoise release];
    [blur release];
    [finish release];
    [in8 release];
    [out8 release];
    [a release];
    [b release];
    [c release];
    [queue release];
    [device release];
  }

  bool process(const gpu_image_filters::Image& src, std::uint32_t* dst, std::string& error) override {
    const std::size_t bytes = src.pixel_count() * sizeof(std::uint32_t);
    @autoreleasepool {
      std::memcpy([in8 contents], src.pixels.data(), bytes);

      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      const MTLSize groups = MTLSizeMake((static_cast<NSUInteger>(src.width) + kTile - 1) / kTile,
                                         (static_cast<NSUInteger>(src.height) + kTile - 1) / kTile, 1);
      const MTLSize group = MTLSizeMake(kTile, kTile, 1);
      FkDims dims{src.width, src.height, 1};

      auto pass = [&](id<MTLComputePipelineState> pipe, id<MTLBuffer> in, id<MTLBuffer> out) {
        [enc setComputePipelineState:pipe];
        [enc setBuffer:in offset:0 atIndex:0];
        [enc setBuffer:out offset:0 atIndex:1];
        [enc setBytes:&dims length:sizeof(dims) atIndex:2];
        [enc dispatchThreadgroups:groups threadsPerThreadgroup:group];
      };
      pass(decode, in8, a);
      pass(denoise, a, b);
      pass(blur, b, c);
      dims.horizontal = 0;
      pass(blur, c, a);
      [enc setComputePipelineState:finish];
      [enc setBuffer:b offset:0 atIndex:0];
      [enc setBuffer:a offset:0 atIndex:1];
      [enc setBuffer:out8 offset:0 atIndex:2];
      [enc setBytes:&dims length:sizeof(dims) atIndex:3];
      [enc dispatchThreadgroups:groups threadsPerThreadgroup:group];
      [enc endEncoding];

      [cb commit];
      [cb waitUntilCompleted];
      if ([cb status] != MTLCommandBufferStatusCompleted) {
        error = "command buffer failed";
        if ([cb error]) error += std::string(": ") + [[[cb error] localizedDescription] UTF8String];
        return false;
      }
      std::memcpy(dst, [out8 contents], bytes);
    }
    return true;
  }
};

}  // namespace

bool make_gpu_image_filters_metal(const gpgpu::Setup& setup, std::size_t max_pixels,
                                  gpu_image_filters::FilterContextPtr& out, std::string& error) {
  auto ctx = std::make_unique<MetalFilterContext>();
  ctx->device_id = setup.device.id();
  ctx->max_pixels = max_pixels;

  @autoreleasepool {
    // find_metal_device returns the device autoreleased; the context keeps it beyond the pool.
    ctx->device = [gpgpu::vendor::find_metal_device(setup.device) retain];
    if (!ctx->device) {
      error = "no Metal device matched " + setup.device.id();
      return false;
    }
    ctx->path = std::string("metal(") + [[ctx->device name] UTF8String] + ")";
    ctx->queue = [ctx->device newCommandQueue];
    if (!ctx->queue) {
      error = "newCommandQueue failed";
      return false;
    }

    const std::string source = std::string(kPrelude) + gpu_image_filters_src::kFilterMath + kAccessors +
                               gpu_image_filters_src::kFilterKernels + kEntryPoints;
    NSError* err = nil;
    id<MTLLibrary> lib = [ctx->device newLibraryWithSource:[NSString stringWithUTF8String:source.c_str()]
                                                   options:nil
                                                     error:&err];
    if (!lib) {
      error = std::string("Metal library compile failed: ") + (err ? [[err localizedDescription] UTF8String] : "");
      return false;
    }
    auto make_pipeline = [&](NSString* name) -> id<MTLComputePipelineState> {
      id<MTLFunction> fn = [lib newFunctionWithName:name];
      if (!fn) return nil;
      id<MTLComputePipelineState> pipe = [ctx->device newComputePipelineStateWithFunction:fn error:&err];
      [fn release];
      return pipe;
    };
    ctx->decode = make_pipeline(@"fk_decode");
    ctx->denoise = make_pipeline(@"fk_denoise");
    ctx->blur = make_pipeline(@"fk_blur");
    ctx->finish = make_pipeline(@"fk_finish");
    [lib release];
    if (!ctx->decode || !ctx->denoise || !ctx->blur || !ctx->finish) {
      error = "newComputePipelineState failed";
      return false;
    }
  }

  const NSUInteger px = max_pixels;
  ctx->in8 = [ctx->device newBufferWithLength:px * 4 options:MTLResourceStorageModeShared];
  ctx->out8 = [ctx->device newBufferWithLength:px * 4 options:MTLResourceStorageModeShared];
  ctx->a = [ctx->device newBufferWithLength:px * 8 options:MTLResourceStorageModePrivate];
  ctx->b = [ctx->device newBufferWithLength:px * 8 options:MTLResourceStorageModePrivate];
  ctx->c = [ctx->device newBufferWithLength:px * 8 options:MTLResourceStorageModePrivate];
  if (!ctx->in8 || !ctx->out8 || !ctx->a || !ctx->b || !ctx->c) {
    error = "cannot allocate the image buffers";
    return false;
  }
  out = std::move(ctx);
  return true;
}

}  // namespace bench
