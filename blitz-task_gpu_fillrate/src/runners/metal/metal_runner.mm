/**
 * @file metal_runner.mm
 * @brief Metal fill rate runner (macOS only).
 *
 * Mirrors the Vulkan runner: each frame is one render pass over a private RGBA8 target that clears it and draws
 * kLayers instanced full screen triangles with alpha blending. All frames of a batch share one command buffer, timed
 * with MTLCommandBuffer GPU{Start,End}Time. The last frame is blitted to a shared buffer and checked.
 */

#if defined(__APPLE__)

#include "metal_runner.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <bench/config.hpp>
#include <chrono>
#include <cstdint>
#include <gpgpu/vendor.hpp>
#include <string>
#include <vector>

#include "fill_params.hpp"

namespace gpu_fillrate {

namespace {

// Same stages as shaders/fillrate_vs.vert and shaders/fillrate_fs.frag.
NSString* const kSource = @
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"struct Layer { float4 tint; float4 offset; };\n"
"struct VOut { float4 pos [[position]]; uint layer [[flat]]; };\n"
"vertex VOut fill_vs(uint vid [[vertex_id]], uint iid [[instance_id]]) {\n"
"    float2 p = float2((vid << 1) & 2, vid & 2);\n"
"    VOut o;\n"
"    o.pos = float4(p * 2.0 - 1.0, 0.0, 1.0);\n"
"    o.layer = iid;\n"
"    return o;\n"
"}\n"
"fragment float4 fill_fs(VOut in [[stage_in]],\n"
"                        texture2d<float> tex [[texture(0)]],\n"
"                        sampler smp [[sampler(0)]],\n"
"                        constant Layer* layers [[buffer(0)]]) {\n"
"    Layer l = layers[in.layer];\n"
"    float2 uv = (in.pos.xy + l.offset.xy) * l.offset.zw;\n"
"    return tex.sample(smp, uv) * l.tint;\n"
"}\n";

std::string describe(NSError* err) { return err ? [[err localizedDescription] UTF8String] : "unknown"; }

}  // namespace

bench::RunResult run_fillrate_metal(const gpgpu::Setup& setup) {
  bench::RunResult r;
  r.score_unit = "mpixels/s";
  r.path = "raster(rgba8 blend)";

  @autoreleasepool {
    id<MTLDevice> device = gpgpu::vendor::find_metal_device(setup.device);
    if (!device) {
      r.error = "no Metal device matched " + setup.device.id();
      return r;
    }
    id<MTLCommandQueue> queue = [device newCommandQueue];
    if (!queue) {
      r.error = "newCommandQueue failed";
      return r;
    }

    NSError* err = nil;
    id<MTLLibrary> lib = [device newLibraryWithSource:kSource options:nil error:&err];
    if (!lib) {
      r.error = "newLibraryWithSource: " + describe(err);
      return r;
    }
    MTLRenderPipelineDescriptor* pd = [[MTLRenderPipelineDescriptor alloc] init];
    pd.vertexFunction = [lib newFunctionWithName:@"fill_vs"];
    pd.fragmentFunction = [lib newFunctionWithName:@"fill_fs"];
    MTLRenderPipelineColorAttachmentDescriptor* ca = pd.colorAttachments[0];
    ca.pixelFormat = MTLPixelFormatRGBA8Unorm;
    ca.blendingEnabled = YES;
    ca.rgbBlendOperation = MTLBlendOperationAdd;
    ca.alphaBlendOperation = MTLBlendOperationAdd;
    ca.sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
    ca.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    ca.sourceAlphaBlendFactor = MTLBlendFactorOne;
    ca.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    id<MTLRenderPipelineState> pso = [device newRenderPipelineStateWithDescriptor:pd error:&err];
    if (!pso) {
      r.error = "newRenderPipelineState: " + describe(err);
      return r;
    }

    MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                  width:kWidth
                                                                                 height:kHeight
                                                                              mipmapped:NO];
    td.storageMode = MTLStorageModePrivate;
    td.usage = MTLTextureUsageRenderTarget;
    id<MTLTexture> target = [device newTextureWithDescriptor:td];

    const std::vector<std::uint8_t> pixels = make_texture();
    MTLTextureDescriptor* sd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                  width:kTexSize
                                                                                 height:kTexSize
                                                                              mipmapped:NO];
    sd.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> texture = [device newTextureWithDescriptor:sd];

    const std::array<Layer, kLayers> layer_table = make_layers();
    id<MTLBuffer> layers = [device newBufferWithBytes:layer_table.data()
                                               length:sizeof(layer_table)
                                              options:MTLResourceStorageModeShared];
    const NSUInteger row_bytes = static_cast<NSUInteger>(kWidth) * 4;
    id<MTLBuffer> readback = [device newBufferWithLength:row_bytes * kHeight options:MTLResourceStorageModeShared];
    if (!target || !texture || !layers || !readback) {
      r.error = "resource allocation failed";
      return r;
    }
    [texture replaceRegion:MTLRegionMake2D(0, 0, kTexSize, kTexSize)
               mipmapLevel:0
                 withBytes:pixels.data()
               bytesPerRow:kTexSize * 4];

    MTLSamplerDescriptor* smd = [[MTLSamplerDescriptor alloc] init];
    smd.minFilter = MTLSamplerMinMagFilterLinear;
    smd.magFilter = MTLSamplerMinMagFilterLinear;
    smd.sAddressMode = MTLSamplerAddressModeRepeat;
    smd.tAddressMode = MTLSamplerAddressModeRepeat;
    id<MTLSamplerState> sampler = [device newSamplerStateWithDescriptor:smd];

    MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = target;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    rp.colorAttachments[0].clearColor = MTLClearColorMake(kClearBytes[0] / 255.0, kClearBytes[1] / 255.0,
                                                          kClearBytes[2] / 255.0, kClearBytes[3] / 255.0);

    // Renders `frames` frames in one command buffer and returns their device time in seconds.
    auto render = [&](int frames) -> double {
      id<MTLCommandBuffer> cmd = [queue commandBuffer];
      for (int f = 0; f < frames; ++f) {
        id<MTLRenderCommandEncoder> enc = [cmd renderCommandEncoderWithDescriptor:rp];
        [enc setRenderPipelineState:pso];
        [enc setFragmentTexture:texture atIndex:0];
        [enc setFragmentSamplerState:sampler atIndex:0];
        [enc setFragmentBuffer:layers offset:0 atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:kLayers];
        [enc endEncoding];
      }
      [cmd commit];
      [cmd waitUntilCompleted];
      if (cmd.status != MTLCommandBufferStatusCompleted) return -1.0;
      return cmd.GPUEndTime - cmd.GPUStartTime;
    };

    for (int w = 0; w < bench::kWarmups; ++w) render(1);
    const double t_once = render(1);
    const int frames = bench::calibrate_repeats(t_once, bench::kComputeTargetSeconds, bench::kComputeRepCap);
    const double secs = render(frames);
    if (t_once < 0.0 || secs <= 0.0) {
      r.error = "command buffer failed";
      return r;
    }

    id<MTLCommandBuffer> cmd = [queue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
    [blit copyFromTexture:target
                     sourceSlice:0
                     sourceLevel:0
                    sourceOrigin:MTLOriginMake(0, 0, 0)
                      sourceSize:MTLSizeMake(kWidth, kHeight, 1)
                        toBuffer:readback
               destinationOffset:0
          destinationBytesPerRow:row_bytes
        destinationBytesPerImage:row_bytes * kHeight];
    [blit endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    if (!check_frame(static_cast<const std::uint8_t*>([readback contents]), row_bytes, r.error)) return r;

    r.work = kPixelsPerFrame * static_cast<std::uint64_t>(frames);
    r.measured = std::chrono::duration<double>{secs};
    r.timings.kernel_compute = r.measured;
    r.score = static_cast<double>(r.work) / secs / 1.0e6;
    r.correct = true;
    r.info = {{"resolution", std::to_string(kWidth) + "x" + std::to_string(kHeight)},
              {"layers", std::to_string(kLayers)},
              {"frames", std::to_string(frames)},
              {"timing", "gpu timestamps"}};
  }
  return r;
}

}  // namespace gpu_fillrate

#endif  // __APPLE__
