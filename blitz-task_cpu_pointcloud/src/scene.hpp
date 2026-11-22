#pragma once

#include <cstdint>
#include <vector>

#include "geometry.hpp"

namespace cpu_pointcloud {

/// Closed-form solid of the street scene. Boxes stand on the ground, cylinders are vertical.
struct Primitive {
  enum class Kind : std::uint8_t { Box, Cylinder, Sphere };
  Kind kind;
  Vec3 center;
  double yaw = 0.0;
  Vec3 half{0, 0, 0};  // box half extents, cylinder (radius, -, half height), sphere (radius, -, -)
  double bound = 0.0;  // bounding sphere radius around `center`
};

/**
 * Procedural street corridor: ground plane, a winding road lined with buildings, parked cars, street lights and trees.
 * Generated from a fixed seed, so every run sees exactly the same world.
 */
class Scene {
 public:
  Scene();

  /// Pose of the lidar at arc length `s` along the road (sensor frame: x forward, z up).
  [[nodiscard]] Pose sensor_pose(double s) const;

  /// Length of the drivable part of the road in metres.
  [[nodiscard]] double route_length() const { return kRouteLength; }

  /**
   * Simulates one revolution of a 128 beam spinning lidar at `pose` and returns the returns in the sensor frame.
   * Range noise is deterministic per (scan_id, beam, azimuth).
   */
  void scan(const Pose& pose, std::uint64_t scan_id, std::vector<Vec3f>& out) const;

  /// Samples every visible surface at roughly `spacing` metres, with exact surface normals.
  void sample_map(double spacing, std::vector<Vec3f>& points, std::vector<Vec3f>& normals) const;

  [[nodiscard]] std::size_t primitive_count() const { return prims_.size(); }

  static constexpr int kBeams = 128;
  static constexpr int kAzimuthSteps = 1024;
  static constexpr double kMaxRange = 100.0;

 private:
  static constexpr double kRouteLength = 480.0;

  [[nodiscard]] double road_y(double x) const;
  [[nodiscard]] double road_heading(double x) const;
  void generate();

  std::vector<Primitive> prims_;
};

}  // namespace cpu_pointcloud
