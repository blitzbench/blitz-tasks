#version 450

// One oversized triangle covers the whole target; the instance index selects the layer.
layout(location = 0) flat out int v_layer;

void main() {
  const vec2 p = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
  v_layer = gl_InstanceIndex;
}
