/*
 * Kernel bodies of the filter chain for the C-like backends (CUDA, HIP, OpenCL C, Metal). Each backend wraps every
 * fk_*_px function in a kernel that derives (x, y) from its thread id and returns for threads outside the image.
 *
 * The including code provides, after filter_math.h:
 *   FK_GLOBAL                        address space qualifier of the image buffers
 *   FK_HALF                          16 bit float storage type, four per pixel (RGBA)
 *   FkRgba fk_load(p, i)             reads pixel i of a FK_HALF buffer
 *   void fk_store(p, i, FkRgba c)    writes pixel i of a FK_HALF buffer
 *
 * 8 bit images are one unsigned int per pixel with R in the lowest byte. Reads outside the image clamp to the edge.
 */
#ifndef BLITZ_GPU_IMAGE_FILTERS_FILTER_KERNELS_H
#define BLITZ_GPU_IMAGE_FILTERS_FILTER_KERNELS_H

FK_FN int fk_clampi(int v, int hi) { return v < 0 ? 0 : (v > hi ? hi : v); }

FK_FN void fk_decode_px(FK_GLOBAL const unsigned int* src, FK_GLOBAL FK_HALF* dst, int w, int x, int y) {
  const int i = y * w + x;
  const unsigned int p = src[i];
  FkRgba c;
  c.r = fk_srgb_to_linear((float)(p & 255u) * (1.0f / 255.0f));
  c.g = fk_srgb_to_linear((float)((p >> 8) & 255u) * (1.0f / 255.0f));
  c.b = fk_srgb_to_linear((float)((p >> 16) & 255u) * (1.0f / 255.0f));
  c.a = (float)(p >> 24) * (1.0f / 255.0f);
  fk_store(dst, i, c);
}

/* Edge preserving noise reduction: bilateral filter over a (2r+1)^2 window. */
FK_FN void fk_denoise_px(FK_GLOBAL const FK_HALF* src, FK_GLOBAL FK_HALF* dst, int w, int h, int x, int y) {
  const FkRgba c = fk_load(src, y * w + x);
  float sr = 0.0f, sg = 0.0f, sb = 0.0f, sw = 0.0f;
  for (int dy = -FK_DENOISE_RADIUS; dy <= FK_DENOISE_RADIUS; ++dy) {
    const int row = fk_clampi(y + dy, h - 1) * w;
    for (int dx = -FK_DENOISE_RADIUS; dx <= FK_DENOISE_RADIUS; ++dx) {
      const FkRgba q = fk_load(src, row + fk_clampi(x + dx, w - 1));
      const float dr = q.r - c.r, dg = q.g - c.g, db = q.b - c.b;
      const float wt = exp(-(float)(dx * dx + dy * dy) * FK_DENOISE_INV_2_SIGMA_S2 -
                           (dr * dr + dg * dg + db * db) * FK_DENOISE_INV_2_SIGMA_R2);
      sr += wt * q.r;
      sg += wt * q.g;
      sb += wt * q.b;
      sw += wt;
    }
  }
  FkRgba o;
  o.r = sr / sw;
  o.g = sg / sw;
  o.b = sb / sw;
  o.a = c.a;
  fk_store(dst, y * w + x, o);
}

/* One pass of the separable Gaussian blur, along x for horizontal != 0, along y otherwise. */
FK_FN void fk_blur_px(FK_GLOBAL const FK_HALF* src, FK_GLOBAL FK_HALF* dst, int w, int h, int x, int y,
                      int horizontal) {
  float sr = 0.0f, sg = 0.0f, sb = 0.0f, sa = 0.0f, sw = 0.0f;
  for (int k = -FK_BLUR_RADIUS; k <= FK_BLUR_RADIUS; ++k) {
    const int i = horizontal ? y * w + fk_clampi(x + k, w - 1) : fk_clampi(y + k, h - 1) * w + x;
    const FkRgba q = fk_load(src, i);
    const float wt = exp(-(float)(k * k) * FK_BLUR_INV_2_SIGMA2);
    sr += wt * q.r;
    sg += wt * q.g;
    sb += wt * q.b;
    sa += wt * q.a;
    sw += wt;
  }
  FkRgba o;
  o.r = sr / sw;
  o.g = sg / sw;
  o.b = sb / sw;
  o.a = sa / sw;
  fk_store(dst, y * w + x, o);
}

/* Unsharp mask against the blurred copy, tone adjustment and sRGB encoding. */
FK_FN void fk_finish_px(FK_GLOBAL const FK_HALF* sharp, FK_GLOBAL const FK_HALF* blurred, FK_GLOBAL unsigned int* dst,
                        int w, int x, int y) {
  const int i = y * w + x;
  const FkRgba c = fk_sharpen_tone(fk_load(sharp, i), fk_load(blurred, i));
  const unsigned int r = (unsigned int)(fk_linear_to_srgb(c.r) * 255.0f + 0.5f);
  const unsigned int g = (unsigned int)(fk_linear_to_srgb(c.g) * 255.0f + 0.5f);
  const unsigned int b = (unsigned int)(fk_linear_to_srgb(c.b) * 255.0f + 0.5f);
  const unsigned int a = (unsigned int)(fk_clamp01(c.a) * 255.0f + 0.5f);
  dst[i] = r | (g << 8) | (b << 16) | (a << 24);
}

#endif
