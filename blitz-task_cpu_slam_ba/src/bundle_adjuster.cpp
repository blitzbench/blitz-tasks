#include "bundle_adjuster.hpp"

#include <ceres/ceres.h>
#include <ceres/rotation.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>

namespace cpu_slam_ba {

namespace {

// Every solve runs exactly this many Levenberg-Marquardt iterations (the convergence tolerances are off), so the
// amount of work does not depend on rounding differences between machines and thread counts.
constexpr int kIterations = 15;

// Huber threshold at the 95 % chi-square bound for two degrees of freedom with 1 px measurement noise.
constexpr double kHuberDelta = 2.4477;

class ReprojectionError {
 public:
  ReprojectionError(const StereoCamera& cam, int camera, double u, double v)
      : fx_(cam.fx), fy_(cam.fy), cx_(cam.cx), cy_(cam.cy), offset_(camera == 1 ? cam.baseline : 0.0), u_(u), v_(v) {}

  template <typename T>
  bool operator()(const T* pose, const T* point, T* residual) const {
    T p[3];
    ceres::AngleAxisRotatePoint(pose, point, p);
    p[0] += pose[3] - offset_;
    p[1] += pose[4];
    p[2] += pose[5];
    residual[0] = fx_ * p[0] / p[2] + cx_ - u_;
    residual[1] = fy_ * p[1] / p[2] + cy_ - v_;
    return true;
  }

 private:
  double fx_, fy_, cx_, cy_, offset_, u_, v_;
};

double rotation_angle_between(const Pose& a, const Pose& b) {
  double ra[9], rb[9];
  ceres::AngleAxisToRotationMatrix(a.data(), ra);
  ceres::AngleAxisToRotationMatrix(b.data(), rb);
  double trace = 0.0;
  for (int i = 0; i < 9; ++i) trace += ra[i] * rb[i];
  return std::acos(std::max(-1.0, std::min(1.0, 0.5 * (trace - 1.0))));
}

Point camera_center(const Pose& pose) {
  const double inv[3] = {-pose[0], -pose[1], -pose[2]};
  Point c;
  ceres::AngleAxisRotatePoint(inv, &pose[3], c.data());
  return {-c[0], -c[1], -c[2]};
}

}  // namespace

BundleAdjuster::BundleAdjuster(const SlamMap& map, int threads)
    : map_(map), threads_(threads), loss_(std::make_unique<ceres::HuberLoss>(kHuberDelta)) {}

BundleAdjuster::~BundleAdjuster() = default;

int BundleAdjuster::iterations() { return kIterations; }

bool BundleAdjuster::solve(SolveStats& stats, std::string& error) {
  using Clock = std::chrono::steady_clock;
  const auto t0 = Clock::now();

  poses_ = map_.poses_init;
  points_ = map_.points_init;

  ceres::Problem::Options problem_options;
  problem_options.loss_function_ownership = ceres::DO_NOT_TAKE_OWNERSHIP;
  ceres::Problem problem(problem_options);
  for (const Observation& o : map_.observations) {
    auto* cost = new ceres::AutoDiffCostFunction<ReprojectionError, 2, 6, 3>(
        new ReprojectionError(map_.camera, o.camera, o.u, o.v));
    problem.AddResidualBlock(cost, loss_.get(), poses_[o.keyframe].data(), points_[o.landmark].data());
  }
  problem.SetParameterBlockConstant(poses_[0].data());

  auto ordering = std::make_shared<ceres::ParameterBlockOrdering>();
  for (Point& p : points_) ordering->AddElementToGroup(p.data(), 0);
  for (Pose& p : poses_) ordering->AddElementToGroup(p.data(), 1);

  ceres::Solver::Options options;
  options.linear_solver_type = ceres::SPARSE_SCHUR;
  options.sparse_linear_algebra_library_type = ceres::EIGEN_SPARSE;
  options.trust_region_strategy_type = ceres::LEVENBERG_MARQUARDT;
  options.linear_solver_ordering = ordering;
  options.num_threads = threads_;
  options.max_num_iterations = kIterations;
  options.function_tolerance = 0.0;
  options.gradient_tolerance = 0.0;
  options.parameter_tolerance = 0.0;
  options.logging_type = ceres::SILENT;

  const auto t1 = Clock::now();
  ceres::Solver::Summary summary;
  ceres::Solve(options, &problem, &summary);

  stats.build_seconds = std::chrono::duration<double>(t1 - t0).count();
  stats.preprocessor_seconds = summary.preprocessor_time_in_seconds;
  stats.jacobian_seconds = summary.jacobian_evaluation_time_in_seconds;
  stats.residual_seconds = summary.residual_evaluation_time_in_seconds;
  stats.linear_solver_seconds = summary.linear_solver_time_in_seconds;
  stats.total_seconds = summary.total_time_in_seconds;
  stats.iterations = static_cast<int>(summary.iterations.size()) - 1;
  stats.rejected_steps = summary.num_unsuccessful_steps;
  stats.initial_cost = summary.initial_cost;
  stats.final_cost = summary.final_cost;

  if (!summary.IsSolutionUsable()) {
    error = summary.message;
    return false;
  }
  return true;
}

MapQuality BundleAdjuster::quality() const {
  MapQuality q{};
  double reproj_sq = 0.0;
  std::size_t inliers = 0;
  for (const Observation& o : map_.observations) {
    if (o.outlier) continue;
    double u, v;
    if (!project(map_.camera, poses_[o.keyframe], points_[o.landmark], o.camera, u, v)) {
      reproj_sq = std::numeric_limits<double>::infinity();
      break;
    }
    reproj_sq += (u - o.u) * (u - o.u) + (v - o.v) * (v - o.v);
    ++inliers;
  }
  q.reprojection_rms_px = std::sqrt(reproj_sq / double(2 * inliers));

  double pos_sq = 0.0, rot_sq = 0.0;
  for (std::size_t k = 0; k < poses_.size(); ++k) {
    const Point a = camera_center(poses_[k]);
    const Point b = camera_center(map_.poses_true[k]);
    for (int i = 0; i < 3; ++i) pos_sq += (a[i] - b[i]) * (a[i] - b[i]);
    const double angle = rotation_angle_between(poses_[k], map_.poses_true[k]) * 180.0 / 3.14159265358979323846;
    rot_sq += angle * angle;
  }
  q.position_rms_m = std::sqrt(pos_sq / double(poses_.size()));
  q.rotation_rms_deg = std::sqrt(rot_sq / double(poses_.size()));

  return q;
}

}  // namespace cpu_slam_ba
