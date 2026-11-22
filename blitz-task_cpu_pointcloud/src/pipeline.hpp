#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "geometry.hpp"
#include "kdtree.hpp"

namespace cpu_pointcloud {

/// Reference map the scans are localised against. `normals` is indexed by tree slot.
struct Map {
  KdTree tree;
  std::vector<Vec3f> normals;

  /// Builds the tree over `points` and reorders `normals` (indexed like `points`) to tree order.
  void build(const std::vector<Vec3f>& points, const std::vector<Vec3f>& point_normals, int parallel_depth);
};

struct AlignStats {
  std::size_t input_points = 0;
  std::size_t voxels = 0;
  std::size_t planar_points = 0;
  std::size_t inliers = 0;  // correspondences of the last ICP iteration
  std::uint64_t nn_queries = 0;
};

/**
 * Localisation front end for one scan: range crop and voxel grid downsampling, normal estimation from the k nearest
 * neighbours in the downsampled cloud, then point-to-plane ICP against the map. One instance per thread, the working
 * buffers are kept between scans.
 */
class ScanAligner {
 public:
  // No early exit on convergence: every machine does exactly the same amount of work per scan.
  static constexpr int kIcpIterations = 20;

  /// Aligns `scan` (sensor frame) to `map`, starting from `guess`, and returns the sensor pose in the map frame.
  Pose align(const std::vector<Vec3f>& scan, const Pose& guess, const Map& map, AlignStats& stats);

 private:
  void downsample(const std::vector<Vec3f>& scan);
  void estimate_normals();

  struct VoxelSum {
    double x, y, z;
    std::uint32_t count;
  };

  std::vector<std::uint64_t> table_keys_;
  std::vector<std::uint32_t> table_slots_;
  std::vector<VoxelSum> sums_;
  std::vector<Vec3f> points_;
  KdTree tree_;
  std::vector<Vec3f> src_points_;
  std::vector<Vec3f> src_normals_;
};

}  // namespace cpu_pointcloud
