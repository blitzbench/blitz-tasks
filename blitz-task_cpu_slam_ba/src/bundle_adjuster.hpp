#pragma once

#include <memory>
#include <string>
#include <vector>

#include "slam_map.hpp"

namespace ceres {
class LossFunction;
}

namespace cpu_slam_ba {

/// Where the time of one solve went and how the minimizer ran, taken from Ceres' summary.
struct SolveStats {
  double build_seconds = 0.0;
  double preprocessor_seconds = 0.0;
  double jacobian_seconds = 0.0;
  double residual_seconds = 0.0;
  double linear_solver_seconds = 0.0;
  double total_seconds = 0.0;
  int iterations = 0;
  int rejected_steps = 0;
  double initial_cost = 0.0;
  double final_cost = 0.0;
};

/// Accuracy of the refined map against the ground truth.
struct MapQuality {
  double reprojection_rms_px;  ///< over the correct matches, per image coordinate
  double position_rms_m;       ///< keyframe positions
  double rotation_rms_deg;     ///< keyframe orientations
};

/**
 * @class BundleAdjuster
 * @brief Global bundle adjustment of a SlamMap with Ceres.
 *
 * Each landmark measurement is a 2D reprojection residual on the keyframe pose (6 parameters) and the landmark
 * (3 parameters) under a Huber loss. The landmarks are eliminated first (sparse Schur complement), the reduced camera
 * system is factorized with Eigen's sparse Cholesky and the first keyframe is held fixed.
 */
class BundleAdjuster {
 public:
  /**
   * @param map map to refine, must outlive the adjuster
   * @param threads worker threads for Ceres
   */
  BundleAdjuster(const SlamMap& map, int threads);
  ~BundleAdjuster();

  /**
   * @brief Resets the map to its initial estimate, builds the problem and solves it.
   * @param stats receives the timing and minimizer statistics
   * @param error receives the reason if Ceres rejected the problem or failed
   * @return true if the solve produced a usable solution
   */
  bool solve(SolveStats& stats, std::string& error);

  /// Compares the current solution with the ground truth.
  [[nodiscard]] MapQuality quality() const;

  /// Number of fixed iterations of every solve.
  [[nodiscard]] static int iterations();

 private:
  const SlamMap& map_;
  int threads_;
  std::vector<Pose> poses_;
  std::vector<Point> points_;
  std::unique_ptr<ceres::LossFunction> loss_;
};

}  // namespace cpu_slam_ba
