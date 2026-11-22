#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "geometry.hpp"

namespace cpu_pointcloud {

/**
 * Static 3D k-d tree with median splits along the widest axis. The points are copied in tree order so a leaf is one
 * contiguous run, index() maps a tree slot back to the caller's point index.
 */
class KdTree {
 public:
  static constexpr int kMaxK = 32;

  /// `parallel_depth` > 0 builds the top levels of the tree on separate threads.
  void build(const Vec3f* points, std::size_t n, int parallel_depth = 0);

  /// Fills the k nearest tree slots sorted by distance and returns how many were found (fewer if n < k).
  int knn(const Vec3f& q, int k, std::uint32_t* slots, float* dist2) const;

  /// Nearest tree slot within sqrt(max_dist2), or -1.
  std::int64_t nearest(const Vec3f& q, float max_dist2, float* dist2) const;

  [[nodiscard]] const Vec3f& point(std::uint32_t slot) const { return points_[slot]; }
  [[nodiscard]] std::uint32_t index(std::uint32_t slot) const { return index_[slot]; }
  [[nodiscard]] std::size_t size() const { return points_.size(); }
  [[nodiscard]] std::size_t memory_bytes() const;

 private:
  static constexpr std::uint32_t kLeafSize = 8;

  // Pre-order layout. Inner node (count == 0): left child follows it directly, right child at `first`.
  // Leaf: tree slots [first, first + count).
  struct Node {
    float split;
    std::uint32_t first;
    std::uint32_t count;
    std::uint32_t axis;
  };

  void build_range(std::uint32_t node, std::uint32_t begin, std::uint32_t end, int parallel_depth);

  const Vec3f* src_ = nullptr;
  std::vector<Node> nodes_;
  std::vector<Vec3f> points_;
  std::vector<std::uint32_t> index_;
};

}  // namespace cpu_pointcloud
