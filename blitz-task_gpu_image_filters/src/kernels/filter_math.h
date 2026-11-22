/*
 * Per pixel math of the filter chain, shared verbatim by every backend (CUDA, HIP, OpenCL C, Metal, GLSL) and the
 * CPU reference. It therefore sticks to the common subset of those languages: no casts, no typedefs in GLSL, no
 * library calls other than exp and pow, and float literals with an f suffix.
 *
 * The including code defines FK_FN, the qualifier for helper functions (empty where none is needed), and FK_GLSL
 * when it is a shader.
 */
#ifndef BLITZ_GPU_IMAGE_FILTERS_FILTER_MATH_H
#define BLITZ_GPU_IMAGE_FILTERS_FILTER_MATH_H

#define FK_TILE 16

#define FK_DENOISE_RADIUS 3
#define FK_DENOISE_INV_2_SIGMA_S2 0.125f /* sigma_s = 2 px */
#define FK_DENOISE_INV_2_SIGMA_R2 200.0f /* sigma_r = 0.05 in linear light */

#define FK_BLUR_RADIUS 8
#define FK_BLUR_INV_2_SIGMA2 0.0555556f /* sigma = 3 px */

#define FK_SHARPEN_AMOUNT 0.7f
#define FK_EXPOSURE 1.3f
#define FK_SATURATION 1.12f

#ifdef FK_GLSL
struct FkRgba {
  float r;
  float g;
  float b;
  float a;
};
#else
typedef struct FkRgba {
  float r;
  float g;
  float b;
  float a;
} FkRgba;
#endif

FK_FN float fk_clamp01(float x) { return x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x); }

FK_FN float fk_srgb_to_linear(float c) {
  return c <= 0.04045f ? c * (1.0f / 12.92f) : pow((c + 0.055f) * (1.0f / 1.055f), 2.4f);
}

FK_FN float fk_linear_to_srgb(float c) {
  c = fk_clamp01(c);
  return c <= 0.0031308f ? c * 12.92f : 1.055f * pow(c, 1.0f / 2.4f) - 0.055f;
}

/* Narkowicz's fit of the ACES filmic curve. */
FK_FN float fk_filmic(float x) { return fk_clamp01((x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f)); }

/* Unsharp mask, exposure, filmic curve and saturation, in linear light. */
FK_FN FkRgba fk_sharpen_tone(FkRgba sharp, FkRgba blurred) {
  FkRgba c;
  c.r = sharp.r + FK_SHARPEN_AMOUNT * (sharp.r - blurred.r);
  c.g = sharp.g + FK_SHARPEN_AMOUNT * (sharp.g - blurred.g);
  c.b = sharp.b + FK_SHARPEN_AMOUNT * (sharp.b - blurred.b);
  c.r = fk_filmic(FK_EXPOSURE * (c.r < 0.0f ? 0.0f : c.r));
  c.g = fk_filmic(FK_EXPOSURE * (c.g < 0.0f ? 0.0f : c.g));
  c.b = fk_filmic(FK_EXPOSURE * (c.b < 0.0f ? 0.0f : c.b));
  float luma = 0.2126f * c.r + 0.7152f * c.g + 0.0722f * c.b;
  c.r = luma + FK_SATURATION * (c.r - luma);
  c.g = luma + FK_SATURATION * (c.g - luma);
  c.b = luma + FK_SATURATION * (c.b - luma);
  c.a = sharp.a;
  return c;
}

#endif
