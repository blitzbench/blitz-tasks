#include "cpu_slam_ba.hpp"

#include <cpu_topology.h>

#include <chrono>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "bundle_adjuster.hpp"
#include "slam_map.hpp"

extern "C" const char* CPU_SLAM_BA_INFO_JSON;

namespace cpu_slam_ba {

namespace {

constexpr std::uint64_t DEFAULT_BUDGET_MS = 10000;

// A solve counts only if it recovers the map to these bounds. The measurement noise is 1 px, so a converged solution
// sits right at it.
constexpr double kMaxReprojectionRms = 1.1;
constexpr double kMaxPositionRms = 0.025;
constexpr double kMaxRotationRmsDeg = 0.1;

std::string fmt(const char* format, double v) {
  char buf[64];
  std::snprintf(buf, sizeof(buf), format, v);
  return buf;
}

blitz::Metric make_metric(double per_min) {
  blitz::Metric m;
  m.name = "items_per_min";
  m.value = per_min;
  m.unit = "items/min";
  m.direction = BLITZ_DIR_HIGHER_IS_BETTER;
  return m;
}

}  // namespace

CpuSlamBa::CpuSlamBa() : timeout_ms_(DEFAULT_BUDGET_MS) {}

CpuSlamBa::~CpuSlamBa() = default;

std::string_view CpuSlamBa::info_json() const noexcept { return CPU_SLAM_BA_INFO_JSON; }

blitz::Result CpuSlamBa::configure(const blitz::DataConfig& cfg) {
  iterations_ = cfg.iterations;
  return BLITZ_OK;
}

blitz::Result CpuSlamBa::set_timeout(std::uint64_t timeout_ms) {
  timeout_ms_ = timeout_ms;
  return BLITZ_OK;
}

blitz::Result CpuSlamBa::run(const blitz::Callbacks& cb) {
  if (cb.on_status) cb.on_status(BLITZ_STATUS_RUNNING);
  if (cb.on_start) cb.on_start();

  auto fail = [&](blitz::Result code, const std::string& msg) {
    if (cb.on_error) cb.on_error(code, msg);
    if (cb.on_status) cb.on_status(BLITZ_STATUS_FAILED);
    return code;
  };

  if (timeout_ms_ == 0) return fail(BLITZ_ERR_INVALID_CONFIG, "timeout must be > 0");

  const SlamMap map = generate_map();
  const unsigned threads = bench::core_count();
  BundleAdjuster adjuster(map, static_cast<int>(threads));

  using Clock = std::chrono::steady_clock;
  auto seconds = [](Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); };

  SolveStats total, stats;
  std::string error;
  std::uint64_t solves = 0;
  const auto start = Clock::now();
  const auto deadline = start + std::chrono::milliseconds(timeout_ms_);
  auto now = start;
  while (now < deadline && (iterations_ == 0 || solves < iterations_)) {
    if (!adjuster.solve(stats, error)) return fail(BLITZ_ERR_INTERNAL, "bundle adjustment failed: " + error);
    ++solves;
    total.build_seconds += stats.build_seconds;
    total.preprocessor_seconds += stats.preprocessor_seconds;
    total.jacobian_seconds += stats.jacobian_seconds;
    total.residual_seconds += stats.residual_seconds;
    total.linear_solver_seconds += stats.linear_solver_seconds;
    total.total_seconds += stats.total_seconds;
    now = Clock::now();
    if (cb.on_progress) cb.on_progress(make_metric(60.0 * double(solves) / seconds(start, now)));
  }
  const double per_min = 60.0 * double(solves) / seconds(start, now);

  const MapQuality q = adjuster.quality();
  if (!(q.reprojection_rms_px <= kMaxReprojectionRms && q.position_rms_m <= kMaxPositionRms &&
        q.rotation_rms_deg <= kMaxRotationRmsDeg)) {
    return fail(BLITZ_ERR_INTERNAL, "bundle adjustment did not recover the map (reprojection rms " +
                                        fmt("%.2f", q.reprojection_rms_px) + " px, position rms " +
                                        fmt("%.1f", q.position_rms_m * 1e3) + " mm)");
  }

  std::size_t outliers = 0;
  for (const Observation& o : map.observations) outliers += o.outlier ? 1 : 0;
  const double wall = total.build_seconds + total.total_seconds;
  auto share = [&](double t) { return fmt("%.1f", wall > 0.0 ? 100.0 * t / wall : 0.0); };

  std::vector<blitz::Metric> metrics{make_metric(per_min)};
  metrics[0].info = {
      {"threads", std::to_string(threads)},
      {"keyframes", std::to_string(map.poses_true.size())},
      {"landmarks", std::to_string(map.points_true.size())},
      {"observations", std::to_string(map.observations.size())},
      {"outlier_observations", std::to_string(outliers)},
      {"lm_iterations", std::to_string(stats.iterations)},
      {"rejected_steps", std::to_string(stats.rejected_steps)},
      {"initial_cost", fmt("%.6e", stats.initial_cost)},
      {"final_cost", fmt("%.6e", stats.final_cost)},
      {"reprojection_rms_px", fmt("%.3f", q.reprojection_rms_px)},
      {"position_rms_mm", fmt("%.2f", q.position_rms_m * 1e3)},
      {"rotation_rms_deg", fmt("%.4f", q.rotation_rms_deg)},
      {"solves", std::to_string(solves)},
      {"mean_solve_ms", fmt("%.1f", 1e3 * wall / double(solves))},
      {"build_pct", share(total.build_seconds)},
      {"preprocess_pct", share(total.preprocessor_seconds)},
      {"jacobian_pct", share(total.jacobian_seconds)},
      {"residual_pct", share(total.residual_seconds)},
      {"linear_solver_pct", share(total.linear_solver_seconds)},
  };

  if (cb.on_complete) cb.on_complete(metrics);
  if (cb.on_status) cb.on_status(BLITZ_STATUS_COMPLETED);
  return BLITZ_OK;
}

}  // namespace cpu_slam_ba

extern "C" ::BlitzTask* cpu_slam_ba_new(void) { return blitz::make_c_task(std::make_unique<cpu_slam_ba::CpuSlamBa>()); }
