#pragma once

#include <cmath>

namespace cpu_pointcloud {

struct Vec3f {
  float x, y, z;
};

struct Vec3 {
  double x, y, z;
};

inline Vec3 operator+(const Vec3& a, const Vec3& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 operator-(const Vec3& a, const Vec3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 operator*(double s, const Vec3& a) { return {s * a.x, s * a.y, s * a.z}; }
inline double dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(const Vec3& a, const Vec3& b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline double norm(const Vec3& a) { return std::sqrt(dot(a, a)); }
inline Vec3 normalized(const Vec3& a) {
  const double n = norm(a);
  return n > 0.0 ? (1.0 / n) * a : Vec3{0.0, 0.0, 1.0};
}
inline Vec3 to_d(const Vec3f& v) { return {v.x, v.y, v.z}; }
inline Vec3f to_f(const Vec3& v) { return {float(v.x), float(v.y), float(v.z)}; }

struct Mat3 {
  double m[3][3];

  static Mat3 identity() { return {{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}}; }

  Vec3 operator*(const Vec3& v) const {
    return {m[0][0] * v.x + m[0][1] * v.y + m[0][2] * v.z, m[1][0] * v.x + m[1][1] * v.y + m[1][2] * v.z,
            m[2][0] * v.x + m[2][1] * v.y + m[2][2] * v.z};
  }

  Mat3 operator*(const Mat3& b) const {
    Mat3 r{};
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) r.m[i][j] = m[i][0] * b.m[0][j] + m[i][1] * b.m[1][j] + m[i][2] * b.m[2][j];
    return r;
  }

  [[nodiscard]] Mat3 transposed() const {
    Mat3 r{};
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) r.m[i][j] = m[j][i];
    return r;
  }
};

/// Rotation about the axis `w` by the angle |w| (Rodrigues).
inline Mat3 exp_so3(const Vec3& w) {
  const double theta = norm(w);
  if (theta < 1e-12) return Mat3::identity();
  const Vec3 k = (1.0 / theta) * w;
  const double s = std::sin(theta), c = std::cos(theta), v = 1.0 - c;
  return {{{c + k.x * k.x * v, k.x * k.y * v - k.z * s, k.x * k.z * v + k.y * s},
           {k.y * k.x * v + k.z * s, c + k.y * k.y * v, k.y * k.z * v - k.x * s},
           {k.z * k.x * v - k.y * s, k.z * k.y * v + k.x * s, c + k.z * k.z * v}}};
}

inline Mat3 rotation_rpy(double roll, double pitch, double yaw) {
  return exp_so3({0, 0, yaw}) * exp_so3({0, pitch, 0}) * exp_so3({roll, 0, 0});
}

/// Angle of the rotation R, in radians.
inline double rotation_angle(const Mat3& r) {
  const double c = 0.5 * (r.m[0][0] + r.m[1][1] + r.m[2][2] - 1.0);
  return std::acos(c > 1.0 ? 1.0 : (c < -1.0 ? -1.0 : c));
}

/// Rigid transform p -> R p + t.
struct Pose {
  Mat3 r = Mat3::identity();
  Vec3 t{0, 0, 0};

  Vec3 operator*(const Vec3& p) const { return r * p + t; }
  Pose operator*(const Pose& b) const { return {r * b.r, r * b.t + t}; }
};

}  // namespace cpu_pointcloud
