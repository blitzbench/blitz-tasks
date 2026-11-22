// Bindings, push constants and fp16 packing shared by the filter shaders. Pixel (x, y) of a w x h image is element
// y * w + x of its buffer; reads outside the image clamp to the edge.

#define FK_FN
#define FK_GLSL
#include "../kernels/filter_math.h"

layout(local_size_x = FK_TILE, local_size_y = FK_TILE) in;

layout(push_constant) uniform Dims {
  int w;
  int h;
} dims;

// 8 bit RGBA, R in the lowest byte.
layout(std430, binding = 0) buffer In8 { uint in8[]; };
// Linear light RGBA as four fp16 values.
layout(std430, binding = 1) buffer ImgA { uvec2 img_a[]; };
layout(std430, binding = 2) buffer ImgB { uvec2 img_b[]; };
layout(std430, binding = 3) buffer ImgC { uvec2 img_c[]; };
layout(std430, binding = 4) buffer Out8 { uint out8[]; };

FkRgba fk_unpack(uvec2 v) {
  vec2 rg = unpackHalf2x16(v.x);
  vec2 ba = unpackHalf2x16(v.y);
  FkRgba c;
  c.r = rg.x;
  c.g = rg.y;
  c.b = ba.x;
  c.a = ba.y;
  return c;
}

uvec2 fk_pack(FkRgba c) { return uvec2(packHalf2x16(vec2(c.r, c.g)), packHalf2x16(vec2(c.b, c.a))); }

int fk_clampi(int v, int hi) { return clamp(v, 0, hi); }
