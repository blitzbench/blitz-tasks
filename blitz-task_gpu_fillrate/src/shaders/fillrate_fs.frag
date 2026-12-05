#version 450

struct Layer {
  vec4 tint;
  vec4 offset;  // xy: texel offset, zw: 1 / texture size
};

layout(set = 0, binding = 0) uniform sampler2D u_tex;
layout(set = 0, binding = 1, std140) uniform Layers { Layer layers[16]; };

layout(location = 0) flat in int v_layer;
layout(location = 0) out vec4 o_color;

void main() {
  const Layer l = layers[v_layer];
  // gl_FragCoord is the pixel center, so every sample lands on a texel center.
  const vec2 uv = (gl_FragCoord.xy + l.offset.xy) * l.offset.zw;
  o_color = texture(u_tex, uv) * l.tint;
}
