#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace cpu_slam_ba {

/// Rectified stereo pair with shared intrinsics, the right camera sits `baseline` metres along the left x axis.
struct StereoCamera {
  double fx, fy, cx, cy;
  double baseline;
  int width, height;
};

/// Keyframe pose as world to left camera transform: angle-axis rotation followed by the translation.
using Pose = std::array<double, 6>;
using Point = std::array<double, 3>;

/// One feature measurement of a landmark in the left (camera 0) or right (camera 1) image of a keyframe.
struct Observation {
  std::uint32_t keyframe;
  std::uint32_t landmark;
  std::uint8_t camera;
  bool outlier;  ///< a wrong match, generated on purpose to exercise the robust loss
  double u, v;
};

/// A stereo SLAM map as the tracking front end hands it to global bundle adjustment, together with the ground truth.
struct SlamMap {
  StereoCamera camera;
  std::vector<Pose> poses_true;
  std::vector<Pose> poses_init;
  std::vector<Point> points_true;
  std::vector<Point> points_init;
  std::vector<Observation> observations;  ///< sorted by landmark, then keyframe, then camera
};

/**
 * @brief Generates the fixed benchmark map from a constant seed.
 *
 * A stereo rig is carried twice around a corridor that loops around a building core. Landmarks are spread over the
 * corridor walls, floor and ceiling and are observed where the rig sees them unoccluded and at a reasonable angle.
 * Measurements carry 1 px noise and a share of them are wrong matches. Keyframe poses start from a tracking estimate
 * with smooth drift and jitter, landmarks from stereo triangulation of their first observation.
 */
SlamMap generate_map();

/// Pinhole projection of a world point into the given camera of a keyframe. Returns false behind the camera.
bool project(const StereoCamera& cam, const Pose& pose, const Point& p, int camera, double& u, double& v);

}  // namespace cpu_slam_ba
