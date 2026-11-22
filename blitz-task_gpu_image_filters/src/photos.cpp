#include "photos.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#include <stb_image.h>

using std::exp;
using std::pow;

#define FK_FN inline
#include "kernels/filter_math.h"

namespace gpu_image_filters {

namespace {

const char* const kPhotoFiles[] = {
    "meadow_2_13.jpg",
    "wide_street_01_DSC_4329.jpg",
    "freight_station_DSC_0174.jpg",
};

constexpr int kTileSize = 32;
// Largest per channel difference to the CPU reference. GPUs differ from the host in exp / pow and in how they round
// to fp16, which moves an 8 bit output value by one or two steps at most.
constexpr int kTolerance = 3;

// Rounds to the nearest fp16 value (ties to even), as the GPU does when it stores an intermediate image.
float round_half(float f) {
  std::uint32_t x;
  std::memcpy(&x, &f, sizeof(x));
  const std::uint32_t sign = x & 0x80000000u;
  x ^= sign;
  if (x >= 0x477ff000u) {
    x = 0x477fe000u;  // largest finite half
  } else if (x < 0x38800000u) {
    float a;
    std::memcpy(&a, &x, sizeof(a));
    a = std::nearbyint(a * 16777216.0f) / 16777216.0f;  // fp16 subnormals are multiples of 2^-24
    std::memcpy(&x, &a, sizeof(x));
  } else {
    x += 0xfffu + ((x >> 13) & 1u);
    x &= ~0x1fffu;
  }
  x |= sign;
  float out;
  std::memcpy(&out, &x, sizeof(out));
  return out;
}

FkRgba round_half(FkRgba c) { return {round_half(c.r), round_half(c.g), round_half(c.b), round_half(c.a)}; }

/// One stage of the chain over a rectangle [x0, x1) x [y0, y1) of the image.
struct Plane {
  int x0, y0, x1, y1;
  std::vector<FkRgba> px;

  Plane(int ax0, int ay0, int ax1, int ay1)
      : x0(ax0), y0(ay0), x1(ax1), y1(ay1), px(static_cast<std::size_t>(ax1 - ax0) * (ay1 - ay0)) {}
  FkRgba& at(int x, int y) { return px[static_cast<std::size_t>(y - y0) * (x1 - x0) + (x - x0)]; }
  [[nodiscard]] const FkRgba& at(int x, int y) const {
    return px[static_cast<std::size_t>(y - y0) * (x1 - x0) + (x - x0)];
  }
};

int clampi(int v, int lo, int hi) { return std::min(std::max(v, lo), hi); }

// Mirrors filter_kernels.h for the pixels of one tile, from the stages of the surrounding window.
std::vector<std::uint32_t> reference_tile(const Image& img, int tx, int ty) {
  const int w = img.width, h = img.height;
  const int bx0 = std::max(tx - FK_BLUR_RADIUS, 0), bx1 = std::min(tx + kTileSize + FK_BLUR_RADIUS, w);
  const int by0 = std::max(ty - FK_BLUR_RADIUS, 0), by1 = std::min(ty + kTileSize + FK_BLUR_RADIUS, h);
  const int dx0 = std::max(bx0 - FK_DENOISE_RADIUS, 0), dx1 = std::min(bx1 + FK_DENOISE_RADIUS, w);
  const int dy0 = std::max(by0 - FK_DENOISE_RADIUS, 0), dy1 = std::min(by1 + FK_DENOISE_RADIUS, h);

  Plane decoded(dx0, dy0, dx1, dy1);
  for (int y = dy0; y < dy1; ++y) {
    for (int x = dx0; x < dx1; ++x) {
      const std::uint32_t p = img.pixels[static_cast<std::size_t>(y) * w + x];
      FkRgba c;
      c.r = fk_srgb_to_linear(float(p & 255u) * (1.0f / 255.0f));
      c.g = fk_srgb_to_linear(float((p >> 8) & 255u) * (1.0f / 255.0f));
      c.b = fk_srgb_to_linear(float((p >> 16) & 255u) * (1.0f / 255.0f));
      c.a = float(p >> 24) * (1.0f / 255.0f);
      decoded.at(x, y) = round_half(c);
    }
  }

  Plane denoised(bx0, by0, bx1, by1);
  for (int y = by0; y < by1; ++y) {
    for (int x = bx0; x < bx1; ++x) {
      const FkRgba c = decoded.at(x, y);
      float sr = 0.0f, sg = 0.0f, sb = 0.0f, sw = 0.0f;
      for (int ky = -FK_DENOISE_RADIUS; ky <= FK_DENOISE_RADIUS; ++ky) {
        for (int kx = -FK_DENOISE_RADIUS; kx <= FK_DENOISE_RADIUS; ++kx) {
          const FkRgba q = decoded.at(clampi(x + kx, 0, w - 1), clampi(y + ky, 0, h - 1));
          const float dr = q.r - c.r, dg = q.g - c.g, db = q.b - c.b;
          const float wt = std::exp(-float(kx * kx + ky * ky) * FK_DENOISE_INV_2_SIGMA_S2 -
                                    (dr * dr + dg * dg + db * db) * FK_DENOISE_INV_2_SIGMA_R2);
          sr += wt * q.r;
          sg += wt * q.g;
          sb += wt * q.b;
          sw += wt;
        }
      }
      denoised.at(x, y) = round_half(FkRgba{sr / sw, sg / sw, sb / sw, c.a});
    }
  }

  auto blur = [&](const Plane& src, Plane& dst, bool horizontal) {
    for (int y = dst.y0; y < dst.y1; ++y) {
      for (int x = dst.x0; x < dst.x1; ++x) {
        float sr = 0.0f, sg = 0.0f, sb = 0.0f, sa = 0.0f, sw = 0.0f;
        for (int k = -FK_BLUR_RADIUS; k <= FK_BLUR_RADIUS; ++k) {
          const FkRgba q = horizontal ? src.at(clampi(x + k, 0, w - 1), y) : src.at(x, clampi(y + k, 0, h - 1));
          const float wt = std::exp(-float(k * k) * FK_BLUR_INV_2_SIGMA2);
          sr += wt * q.r;
          sg += wt * q.g;
          sb += wt * q.b;
          sa += wt * q.a;
          sw += wt;
        }
        dst.at(x, y) = round_half(FkRgba{sr / sw, sg / sw, sb / sw, sa / sw});
      }
    }
  };
  Plane blurred_h(tx, by0, tx + kTileSize, by1);
  blur(denoised, blurred_h, true);
  Plane blurred(tx, ty, tx + kTileSize, ty + kTileSize);
  blur(blurred_h, blurred, false);

  std::vector<std::uint32_t> out;
  out.reserve(static_cast<std::size_t>(kTileSize) * kTileSize);
  for (int y = ty; y < ty + kTileSize; ++y) {
    for (int x = tx; x < tx + kTileSize; ++x) {
      const FkRgba c = fk_sharpen_tone(denoised.at(x, y), blurred.at(x, y));
      const auto r = static_cast<std::uint32_t>(fk_linear_to_srgb(c.r) * 255.0f + 0.5f);
      const auto g = static_cast<std::uint32_t>(fk_linear_to_srgb(c.g) * 255.0f + 0.5f);
      const auto b = static_cast<std::uint32_t>(fk_linear_to_srgb(c.b) * 255.0f + 0.5f);
      const auto a = static_cast<std::uint32_t>(fk_clamp01(c.a) * 255.0f + 0.5f);
      out.push_back(r | (g << 8) | (b << 16) | (a << 24));
    }
  }
  return out;
}

}  // namespace

bool load_photos(const std::string& dir, PhotoSet& out, std::string& error) {
  out = {};
  for (const char* file : kPhotoFiles) {
    const std::string path = dir + "/" + file;
    int w = 0, h = 0, channels = 0;
    unsigned char* rgba = stbi_load(path.c_str(), &w, &h, &channels, 4);
    if (!rgba) {
      error = "cannot decode " + path + ": " + stbi_failure_reason();
      return false;
    }
    if (w < kTileSize || h < kTileSize) {
      stbi_image_free(rgba);
      error = path + " is smaller than a reference tile";
      return false;
    }
    Photo photo;
    photo.image.name = file;
    photo.image.width = w;
    photo.image.height = h;
    photo.image.pixels.resize(static_cast<std::size_t>(w) * h);
    for (std::size_t i = 0; i < photo.image.pixels.size(); ++i) {
      const unsigned char* p = rgba + 4 * i;
      photo.image.pixels[i] =
          std::uint32_t(p[0]) | (std::uint32_t(p[1]) << 8) | (std::uint32_t(p[2]) << 16) | (std::uint32_t(p[3]) << 24);
    }
    stbi_image_free(rgba);

    // Both corners exercise the edge clamping, the other two tiles sit inside the image.
    const int corners[4][2] = {{0, 0},
                               {w - kTileSize, h - kTileSize},
                               {(w - kTileSize) / 2, (h - kTileSize) / 2},
                               {(w - kTileSize) / 5, (3 * (h - kTileSize)) / 4}};
    for (const auto& c : corners) {
      photo.reference.push_back({c[0], c[1], reference_tile(photo.image, c[0], c[1])});
    }

    out.max_pixels = std::max(out.max_pixels, photo.image.pixel_count());
    out.total_pixels += photo.image.pixel_count();
    out.photos.push_back(std::move(photo));
  }
  return true;
}

bool check_output(const Photo& photo, const std::uint32_t* output, std::string& error) {
  const int w = photo.image.width;
  for (const ReferenceTile& tile : photo.reference) {
    for (int y = 0; y < kTileSize; ++y) {
      for (int x = 0; x < kTileSize; ++x) {
        const std::uint32_t want = tile.pixels[static_cast<std::size_t>(y) * kTileSize + x];
        const std::uint32_t got = output[static_cast<std::size_t>(tile.y0 + y) * w + tile.x0 + x];
        for (int shift = 0; shift < 32; shift += 8) {
          const int a = int((want >> shift) & 255u), b = int((got >> shift) & 255u);
          if (std::abs(a - b) > kTolerance) {
            char buf[160];
            std::snprintf(buf, sizeof(buf), "%s: pixel (%d,%d) is 0x%08x, expected 0x%08x", photo.image.name.c_str(),
                          tile.x0 + x, tile.y0 + y, got, want);
            error = buf;
            return false;
          }
        }
      }
    }
  }
  return true;
}

}  // namespace gpu_image_filters
