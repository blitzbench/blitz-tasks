#include "pipeline.hpp"

#include <algorithm>
#include <cmath>

namespace cpu_pointcloud {

namespace {

constexpr float kMinRange = 2.5f;  // drops returns from the vehicle itself
constexpr float kMaxRange = 80.0f;
constexpr double kVoxelSize = 0.2;
constexpr int kNormalNeighbours = 12;
constexpr double kMaxSurfaceVariation = 0.06;
constexpr double kMaxCorrespondence = 1.0;
constexpr double kMinCorrespondence = 0.25;
constexpr double kCorrespondenceDecay = 0.8;
constexpr double kMinNormalDot = 0.8;
constexpr double kRobustScale = 0.05;
constexpr std::size_t kMinInliers = 100;
constexpr std::uint64_t kEmptyKey = ~std::uint64_t{0};

std::uint64_t voxel_key(const Vec3f& p) {
  constexpr double inv = 1.0 / kVoxelSize;
  constexpr std::int64_t bias = std::int64_t{1} << 20;
  const auto ix = static_cast<std::uint64_t>(static_cast<std::int64_t>(std::floor(p.x * inv)) + bias);
  const auto iy = static_cast<std::uint64_t>(static_cast<std::int64_t>(std::floor(p.y * inv)) + bias);
  const auto iz = static_cast<std::uint64_t>(static_cast<std::int64_t>(std::floor(p.z * inv)) + bias);
  return (ix & 0x1fffff) | ((iy & 0x1fffff) << 21) | ((iz & 0x1fffff) << 42);
}

std::uint64_t hash(std::uint64_t k) {
  k ^= k >> 33;
  k *= 0xff51afd7ed558ccdull;
  k ^= k >> 33;
  return k;
}

// Eigenvector of the smallest eigenvalue of a symmetric 3x3 matrix (cyclic Jacobi), plus the surface variation
// lambda_min / trace.
Vec3 smallest_eigenvector(double a[3][3], double& variation) {
  double v[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  for (int sweep = 0; sweep < 8; ++sweep) {
    const double off = a[0][1] * a[0][1] + a[0][2] * a[0][2] + a[1][2] * a[1][2];
    if (off < 1e-24) break;
    for (int p = 0; p < 2; ++p) {
      for (int q = p + 1; q < 3; ++q) {
        if (std::abs(a[p][q]) < 1e-30) continue;
        const double theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
        const double t = (theta >= 0 ? 1.0 : -1.0) / (std::abs(theta) + std::sqrt(theta * theta + 1.0));
        const double c = 1.0 / std::sqrt(t * t + 1.0), s = t * c;
        for (int k = 0; k < 3; ++k) {
          const double akp = a[k][p], akq = a[k][q];
          a[k][p] = c * akp - s * akq;
          a[k][q] = s * akp + c * akq;
        }
        for (int k = 0; k < 3; ++k) {
          const double apk = a[p][k], aqk = a[q][k];
          a[p][k] = c * apk - s * aqk;
          a[q][k] = s * apk + c * aqk;
        }
        for (int k = 0; k < 3; ++k) {
          const double vkp = v[k][p], vkq = v[k][q];
          v[k][p] = c * vkp - s * vkq;
          v[k][q] = s * vkp + c * vkq;
        }
      }
    }
  }
  int m = 0;
  for (int i = 1; i < 3; ++i)
    if (a[i][i] < a[m][m]) m = i;
  const double trace = a[0][0] + a[1][1] + a[2][2];
  variation = trace > 0.0 ? a[m][m] / trace : 1.0;
  return {v[0][m], v[1][m], v[2][m]};
}

// Solves the symmetric positive definite system A x = b in place (Cholesky). Returns false if A is singular.
bool solve6(double a[6][6], double b[6], double x[6]) {
  for (int j = 0; j < 6; ++j) {
    double d = a[j][j];
    for (int k = 0; k < j; ++k) d -= a[j][k] * a[j][k];
    if (d <= 1e-12) return false;
    a[j][j] = std::sqrt(d);
    for (int i = j + 1; i < 6; ++i) {
      double s = a[i][j];
      for (int k = 0; k < j; ++k) s -= a[i][k] * a[j][k];
      a[i][j] = s / a[j][j];
    }
  }
  double y[6];
  for (int i = 0; i < 6; ++i) {
    double s = b[i];
    for (int k = 0; k < i; ++k) s -= a[i][k] * y[k];
    y[i] = s / a[i][i];
  }
  for (int i = 5; i >= 0; --i) {
    double s = y[i];
    for (int k = i + 1; k < 6; ++k) s -= a[k][i] * x[k];
    x[i] = s / a[i][i];
  }
  return true;
}

}  // namespace

void Map::build(const std::vector<Vec3f>& points, const std::vector<Vec3f>& point_normals, int parallel_depth) {
  tree.build(points.data(), points.size(), parallel_depth);
  normals.resize(points.size());
  for (std::size_t s = 0; s < points.size(); ++s) normals[s] = point_normals[tree.index(static_cast<std::uint32_t>(s))];
}

void ScanAligner::downsample(const std::vector<Vec3f>& scan) {
  std::size_t capacity = 1024;
  while (capacity < 2 * scan.size()) capacity <<= 1;
  table_keys_.assign(capacity, kEmptyKey);
  table_slots_.resize(capacity);
  sums_.clear();

  const std::size_t mask = capacity - 1;
  for (const Vec3f& p : scan) {
    const float r2 = p.x * p.x + p.y * p.y + p.z * p.z;
    if (r2 < kMinRange * kMinRange || r2 > kMaxRange * kMaxRange) continue;
    const std::uint64_t key = voxel_key(p);
    std::size_t i = hash(key) & mask;
    while (table_keys_[i] != kEmptyKey && table_keys_[i] != key) i = (i + 1) & mask;
    if (table_keys_[i] == kEmptyKey) {
      table_keys_[i] = key;
      table_slots_[i] = static_cast<std::uint32_t>(sums_.size());
      sums_.push_back({0.0, 0.0, 0.0, 0});
    }
    VoxelSum& v = sums_[table_slots_[i]];
    v.x += p.x;
    v.y += p.y;
    v.z += p.z;
    ++v.count;
  }

  points_.resize(sums_.size());
  for (std::size_t i = 0; i < sums_.size(); ++i) {
    const double inv = 1.0 / sums_[i].count;
    points_[i] = {float(sums_[i].x * inv), float(sums_[i].y * inv), float(sums_[i].z * inv)};
  }
}

void ScanAligner::estimate_normals() {
  tree_.build(points_.data(), points_.size());
  src_points_.clear();
  src_normals_.clear();

  std::uint32_t slots[kNormalNeighbours];
  float dist2[kNormalNeighbours];
  for (const Vec3f& p : points_) {
    const int k = tree_.knn(p, kNormalNeighbours, slots, dist2);
    if (k < 5) continue;
    double cx = 0, cy = 0, cz = 0;
    for (int i = 0; i < k; ++i) {
      const Vec3f& q = tree_.point(slots[i]);
      cx += q.x, cy += q.y, cz += q.z;
    }
    cx /= k, cy /= k, cz /= k;
    double cov[3][3] = {};
    for (int i = 0; i < k; ++i) {
      const Vec3f& q = tree_.point(slots[i]);
      const double d[3] = {q.x - cx, q.y - cy, q.z - cz};
      for (int r = 0; r < 3; ++r)
        for (int c = r; c < 3; ++c) cov[r][c] += d[r] * d[c];
    }
    cov[1][0] = cov[0][1], cov[2][0] = cov[0][2], cov[2][1] = cov[1][2];

    double variation;
    Vec3 n = smallest_eigenvector(cov, variation);
    if (variation > kMaxSurfaceVariation) continue;
    // Orient towards the sensor, which sits at the origin of the scan frame.
    if (dot(n, to_d(p)) > 0.0) n = -1.0 * n;
    src_points_.push_back(p);
    src_normals_.push_back(to_f(normalized(n)));
  }
}

Pose ScanAligner::align(const std::vector<Vec3f>& scan, const Pose& guess, const Map& map, AlignStats& stats) {
  downsample(scan);
  estimate_normals();
  stats.input_points = scan.size();
  stats.voxels = points_.size();
  stats.planar_points = src_points_.size();
  stats.nn_queries = 0;

  Pose pose = guess;
  double max_dist = kMaxCorrespondence;
  for (int iter = 0; iter < kIcpIterations; ++iter) {
    double h[6][6] = {};
    double g[6] = {};
    std::size_t inliers = 0;
    const float max_dist2 = float(max_dist * max_dist);

    for (std::size_t i = 0; i < src_points_.size(); ++i) {
      const Vec3 pw = pose * to_d(src_points_[i]);
      float d2;
      const std::int64_t slot = map.tree.nearest(to_f(pw), max_dist2, &d2);
      if (slot < 0) continue;
      const Vec3 nm = to_d(map.normals[slot]);
      if (dot(pose.r * to_d(src_normals_[i]), nm) < kMinNormalDot) continue;

      const double r = dot(nm, pw - to_d(map.tree.point(static_cast<std::uint32_t>(slot))));
      const double s = kRobustScale * kRobustScale / (kRobustScale * kRobustScale + r * r);
      const double w = s * s;  // Geman-McClure
      const Vec3 a = cross(pw - pose.t, nm);
      const double j[6] = {a.x, a.y, a.z, nm.x, nm.y, nm.z};
      for (int row = 0; row < 6; ++row) {
        g[row] -= w * j[row] * r;
        for (int col = 0; col <= row; ++col) h[row][col] += w * j[row] * j[col];
      }
      ++inliers;
    }
    stats.nn_queries += src_points_.size();
    stats.inliers = inliers;
    max_dist = std::max(kMinCorrespondence, max_dist * kCorrespondenceDecay);
    if (inliers < kMinInliers) continue;

    for (int row = 0; row < 6; ++row)
      for (int col = row + 1; col < 6; ++col) h[row][col] = h[col][row];
    double x[6];
    if (!solve6(h, g, x)) continue;
    // The rotation increment is applied about the current sensor position, which keeps the update well conditioned
    // far away from the map origin.
    pose.r = exp_so3({x[0], x[1], x[2]}) * pose.r;
    pose.t = pose.t + Vec3{x[3], x[4], x[5]};
  }
  return pose;
}

}  // namespace cpu_pointcloud
