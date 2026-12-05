#pragma once

/**
 * @file fill_params.hpp
 * @brief Frame layout, texture, per layer parameters and the CPU reference of the blend chain, shared by every runner.
 *
 * A frame clears a kWidth x kHeight RGBA8 target and draws kLayers full screen triangles over it. Each layer samples
 * the kTexSize x kTexSize texture bilinearly with a per layer texel offset, multiplies it with the layer tint and
 * blends the result with (src alpha, one minus src alpha). The sample positions hit texel centers exactly, so the
 * filtered value equals one texel and the reference only has to replay the blending.
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace gpu_fillrate {

inline constexpr std::uint32_t kWidth = 3840;
inline constexpr std::uint32_t kHeight = 2160;
// Must match the array size in shaders/fillrate_fs.frag and the Metal source.
inline constexpr std::uint32_t kLayers = 16;
inline constexpr std::uint32_t kTexSize = 256;

inline constexpr std::uint64_t kPixelsPerFrame = static_cast<std::uint64_t>(kWidth) * kHeight * kLayers;

// Clear color in exact 8 bit steps so the converted value is unambiguous.
inline constexpr std::array<std::uint8_t, 4> kClearBytes{32, 48, 64, 255};

inline constexpr std::uint32_t kCheckPixels = 4096;
// Blend rounding is implementation defined (the source may be quantized before blending). Each layer can add one
// step of error and the error of earlier layers shrinks by (1 - alpha) with alpha >= 0.37, which bounds the drift
// below three steps.
inline constexpr int kTolerance = 4;

/** @brief One layer as the shaders read it (std140 compatible). */
struct Layer {
  float tint[4];    ///< rgb multiplier and alpha
  float offset[4];  ///< xy: texel offset, zw: 1 / texture size
};

inline std::uint32_t mix32(std::uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352dU;
  x ^= x >> 15;
  x *= 0x846ca68bU;
  x ^= x >> 16;
  return x;
}

/**
 * @brief Texture content, RGBA8 rows from top to bottom.
 * @return kTexSize * kTexSize * 4 bytes
 */
inline std::vector<std::uint8_t> make_texture() {
  std::vector<std::uint8_t> tex(static_cast<std::size_t>(kTexSize) * kTexSize * 4);
  for (std::uint32_t i = 0; i < kTexSize * kTexSize; ++i) {
    const std::uint32_t h = mix32(i * 0x9e3779b9U + 0x1234567U);
    tex[i * 4 + 0] = static_cast<std::uint8_t>(h);
    tex[i * 4 + 1] = static_cast<std::uint8_t>(h >> 8);
    tex[i * 4 + 2] = static_cast<std::uint8_t>(h >> 16);
    tex[i * 4 + 3] = static_cast<std::uint8_t>(160 + (h >> 24) % 96);
  }
  return tex;
}

/**
 * @brief Per layer tint and texel offset.
 * @return kLayers entries in draw order
 */
inline std::array<Layer, kLayers> make_layers() {
  std::array<Layer, kLayers> layers{};
  auto unit = [](std::uint32_t h) { return static_cast<float>(h & 0xffffU) / 65535.0f; };
  for (std::uint32_t l = 0; l < kLayers; ++l) {
    Layer& layer = layers[l];
    for (std::uint32_t c = 0; c < 3; ++c) layer.tint[c] = 0.5f + 0.5f * unit(mix32(l * 8 + c + 1));
    layer.tint[3] = 0.6f + 0.3f * unit(mix32(l * 8 + 4));
    layer.offset[0] = static_cast<float>(mix32(l * 8 + 5) % kTexSize);
    layer.offset[1] = static_cast<float>(mix32(l * 8 + 6) % kTexSize);
    layer.offset[2] = 1.0f / static_cast<float>(kTexSize);
    layer.offset[3] = 1.0f / static_cast<float>(kTexSize);
  }
  return layers;
}

/**
 * @brief Expected RGBA8 value of one pixel after a frame.
 * @param x column, 0 is left
 * @param y row, 0 is top
 * @param tex texture from make_texture()
 * @param layers layers from make_layers()
 * @return expected bytes
 */
inline std::array<std::uint8_t, 4> reference_pixel(std::uint32_t x, std::uint32_t y,
                                                   const std::vector<std::uint8_t>& tex,
                                                   const std::array<Layer, kLayers>& layers) {
  std::array<std::uint8_t, 4> dst = kClearBytes;
  for (const Layer& layer : layers) {
    const std::uint32_t tx = (x + static_cast<std::uint32_t>(layer.offset[0])) % kTexSize;
    const std::uint32_t ty = (y + static_cast<std::uint32_t>(layer.offset[1])) % kTexSize;
    const std::uint8_t* t = &tex[(static_cast<std::size_t>(ty) * kTexSize + tx) * 4];
    float src[4];
    for (int c = 0; c < 4; ++c) src[c] = std::clamp(static_cast<float>(t[c]) / 255.0f * layer.tint[c], 0.0f, 1.0f);
    const float a = src[3];
    for (int c = 0; c < 4; ++c) {
      const float d = static_cast<float>(dst[c]) / 255.0f;
      const float v = (c < 3 ? src[c] * a : a) + d * (1.0f - a);
      dst[c] = static_cast<std::uint8_t>(std::lround(std::clamp(v, 0.0f, 1.0f) * 255.0f));
    }
  }
  return dst;
}

/**
 * @brief Compares kCheckPixels pixels of a finished frame (including the corners) against the reference.
 * @param rgba frame, kWidth * kHeight * 4 bytes, rows from top to bottom
 * @param row_pitch bytes between two rows
 * @param error receives the first mismatch
 * @return true when every checked pixel is within kTolerance
 */
inline bool check_frame(const std::uint8_t* rgba, std::size_t row_pitch, std::string& error) {
  const std::vector<std::uint8_t> tex = make_texture();
  const std::array<Layer, kLayers> layers = make_layers();
  for (std::uint32_t i = 0; i < kCheckPixels; ++i) {
    std::uint32_t x = mix32(i * 3 + 7) % kWidth;
    std::uint32_t y = mix32(i * 5 + 11) % kHeight;
    if (i < 4) {
      x = (i & 1) ? kWidth - 1 : 0;
      y = (i & 2) ? kHeight - 1 : 0;
    }
    const std::array<std::uint8_t, 4> want = reference_pixel(x, y, tex, layers);
    const std::uint8_t* got = rgba + static_cast<std::size_t>(y) * row_pitch + static_cast<std::size_t>(x) * 4;
    for (int c = 0; c < 4; ++c) {
      if (std::abs(static_cast<int>(got[c]) - static_cast<int>(want[c])) > kTolerance) {
        char b[192];
        std::snprintf(b, sizeof(b), "pixel (%u, %u) mismatch: got %u %u %u %u, expected %u %u %u %u", x, y, got[0],
                      got[1], got[2], got[3], want[0], want[1], want[2], want[3]);
        error = b;
        return false;
      }
    }
  }
  return true;
}

}  // namespace gpu_fillrate
