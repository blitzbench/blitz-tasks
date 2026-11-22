// One pass of the separable Gaussian blur from FK_SRC to FK_DST, along x if FK_HORIZONTAL is 1.
void main() {
  const int x = int(gl_GlobalInvocationID.x), y = int(gl_GlobalInvocationID.y);
  const int w = dims.w, h = dims.h;
  if (x >= w || y >= h) return;
  float sr = 0.0f, sg = 0.0f, sb = 0.0f, sa = 0.0f, sw = 0.0f;
  for (int k = -FK_BLUR_RADIUS; k <= FK_BLUR_RADIUS; ++k) {
#if FK_HORIZONTAL
    const int i = y * w + fk_clampi(x + k, w - 1);
#else
    const int i = fk_clampi(y + k, h - 1) * w + x;
#endif
    const FkRgba q = fk_unpack(FK_SRC[i]);
    const float wt = exp(-float(k * k) * FK_BLUR_INV_2_SIGMA2);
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
  FK_DST[y * w + x] = fk_pack(o);
}
