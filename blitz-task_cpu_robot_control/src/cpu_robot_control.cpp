#include "cpu_robot_control.hpp"

#include <bench_harness.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "control_loop.hpp"

extern "C" const char* CPU_ROBOT_CONTROL_INFO_JSON;

namespace cpu_robot_control {

namespace {

constexpr std::uint64_t DEFAULT_BUDGET_MS = 10000;
constexpr auto kProgressInterval = std::chrono::milliseconds(250);
constexpr auto kPeriod = std::chrono::duration_cast<bench::Clock::duration>(std::chrono::microseconds(1000));
constexpr int kWarmupCycles = 1000;
constexpr double kTailQuantile = 0.999;

// A rate counts as held while the 99.9th percentile cycle takes at most this share of the period. The rest goes to
// the fieldbus exchange and state estimation that share the control thread on a real robot.
constexpr double kRealtimeLoad = 0.8;
constexpr int kRatesHz[] = {1000, 2000, 4000};

// Loose bounds: they catch a diverging controller, not millimetres of tracking error.
constexpr double kMaxTrackingError = 0.02;
constexpr double kMaxTrackingRms = 0.01;

/// Coarse running quantile for progress reports (1 % wide log bins from 100 ns), cheap enough for every cycle.
class TailEstimate {
 public:
  void add(double seconds) {
    const double x = std::log(std::max(seconds, kMin) / kMin) / std::log(kStep);
    ++bins_[std::size_t(std::min(int(x), kBins - 1))];
    ++count_;
  }
  [[nodiscard]] double quantile(double p) const {
    const auto target = static_cast<std::uint64_t>(std::ceil(p * double(count_)));
    std::uint64_t seen = 0;
    for (int i = 0; i < kBins; ++i) {
      seen += bins_[std::size_t(i)];
      if (seen >= target) return kMin * std::pow(kStep, i + 1);
    }
    return kMin * std::pow(kStep, kBins);
  }

 private:
  static constexpr double kMin = 1e-7;
  static constexpr double kStep = 1.01;
  static constexpr int kBins = 2000;
  std::array<std::uint32_t, kBins> bins_{};
  std::uint64_t count_ = 0;
};

std::string fmt(const char* format, double v) {
  char buf[64];
  std::snprintf(buf, sizeof(buf), format, v);
  return buf;
}

blitz::Metric make_metric(double ns) {
  blitz::Metric m;
  m.name = "latency";
  m.value = ns;
  m.unit = "ns";
  m.direction = BLITZ_DIR_LOWER_IS_BETTER;
  return m;
}

double quantile_of_sorted(const std::vector<double>& v, double p) {
  const auto idx = static_cast<std::size_t>(std::ceil(p * double(v.size())));
  return v[std::min(v.size(), std::max<std::size_t>(idx, 1)) - 1];
}

}  // namespace

CpuRobotControl::CpuRobotControl() : timeout_ms_(DEFAULT_BUDGET_MS) {}

std::string_view CpuRobotControl::info_json() const noexcept { return CPU_ROBOT_CONTROL_INFO_JSON; }

blitz::Result CpuRobotControl::configure(const blitz::DataConfig& cfg) {
  iterations_ = cfg.iterations;
  return BLITZ_OK;
}

blitz::Result CpuRobotControl::set_timeout(std::uint64_t timeout_ms) {
  timeout_ms_ = timeout_ms;
  return BLITZ_OK;
}

blitz::Result CpuRobotControl::run(const blitz::Callbacks& cb) {
  if (cb.on_status) cb.on_status(BLITZ_STATUS_RUNNING);
  if (cb.on_start) cb.on_start();

  auto fail = [&](blitz::Result code, const std::string& msg) {
    if (cb.on_error) cb.on_error(code, msg);
    if (cb.on_status) cb.on_status(BLITZ_STATUS_FAILED);
    return code;
  };

  if (timeout_ms_ == 0) return fail(BLITZ_ERR_INVALID_CONFIG, "timeout must be > 0");

  std::string error;
  auto loop = ControlLoop::create(error);
  if (!loop) return fail(BLITZ_ERR_INTERNAL, error);

  // Brings the solver's warm start, the caches and the clock up to speed; the measured cycles continue from here.
  for (int i = 0; i < kWarmupCycles; ++i) {
    if (!loop->control(error)) return fail(BLITZ_ERR_INTERNAL, error);
    loop->simulate();
  }

  std::vector<double> cycles;
  cycles.reserve(std::size_t(timeout_ms_) + 16);
  TailEstimate tail;
  std::uint64_t count = 0, overruns = 0;
  double error_sq = 0, error_max = 0;
  bool skip_next = false;

  const bench::TimePoint start = bench::Clock::now();
  const bench::TimePoint deadline = start + std::chrono::milliseconds(timeout_ms_);
  bench::TimePoint next_tick = start;
  bench::TimePoint next_report = start + kProgressInterval;
  while (iterations_ == 0 || count < iterations_) {
    bench::TimePoint t0 = bench::Clock::now();
    while (t0 < next_tick) t0 = bench::Clock::now();
    if (t0 >= deadline) break;

    if (!loop->control(error)) return fail(BLITZ_ERR_INTERNAL, error);
    const bench::TimePoint t1 = bench::Clock::now();
    const double seconds = bench::duration(t0, t1);
    // The cycle after a progress report runs on caches the callback disturbed; it is left out of the statistics.
    if (!skip_next) {
      cycles.push_back(seconds);
      tail.add(seconds);
    }
    skip_next = false;
    if (t1 - t0 > kPeriod) ++overruns;

    loop->simulate();
    if (!loop->within_limits()) return fail(BLITZ_ERR_INTERNAL, "simulated arm left its joint limits");
    const double e = loop->tracking_error();
    error_sq += e * e;
    error_max = std::max(error_max, e);
    ++count;

    next_tick += kPeriod;
    const bench::TimePoint now = bench::Clock::now();
    if (now > next_tick) next_tick = now;
    if (now >= next_report && cb.on_progress) {
      cb.on_progress(make_metric(tail.quantile(kTailQuantile) * 1e9));
      skip_next = true;
      next_report = bench::Clock::now() + kProgressInterval;
    }
  }

  if (cycles.empty()) return fail(BLITZ_ERR_INTERNAL, "no control cycle fit into the time budget");
  const double rms = std::sqrt(error_sq / double(count));
  if (!(error_max <= kMaxTrackingError && rms <= kMaxTrackingRms)) {
    return fail(BLITZ_ERR_INTERNAL, "controller lost the reference (max error " + fmt("%.1f", error_max * 1e3) +
                                        " mm, rms " + fmt("%.2f", rms * 1e3) + " mm)");
  }

  double mean = 0;
  for (double c : cycles) mean += c;
  mean /= double(cycles.size());
  std::sort(cycles.begin(), cycles.end());
  const double p999 = quantile_of_sorted(cycles, kTailQuantile);
  const ProblemSize size = loop->problem_size();

  std::vector<blitz::Metric> metrics{make_metric(p999 * 1e9)};
  metrics[0].info = {
      {"robot", "KUKA LBR iiwa 14 (7 axes)"},
      {"control_rate_hz", "1000"},
      {"mpc_horizon", std::to_string(size.horizon)},
      {"mpc_stage_ms", fmt("%.0f", size.stage_seconds * 1e3)},
      {"qp_variables", std::to_string(size.variables)},
      {"qp_constraints", std::to_string(size.constraints)},
      {"admm_iterations", std::to_string(size.admm_iterations)},
      {"cycles", std::to_string(cycles.size())},
      {"mean_ns", fmt("%.0f", mean * 1e9)},
      {"p50_ns", fmt("%.0f", quantile_of_sorted(cycles, 0.5) * 1e9)},
      {"p99_ns", fmt("%.0f", quantile_of_sorted(cycles, 0.99) * 1e9)},
      {"worst_ns", fmt("%.0f", cycles.back() * 1e9)},
      {"overruns_1khz", std::to_string(overruns)},
      {"tracking_rms_mm", fmt("%.2f", rms * 1e3)},
      {"tracking_max_mm", fmt("%.2f", error_max * 1e3)},
  };
  for (int hz : kRatesHz) {
    const double load = p999 * hz;
    const std::string prefix = "rate_" + std::to_string(hz / 1000) + "khz_";
    metrics[0].info.emplace_back(prefix + "realtime", load <= kRealtimeLoad ? "yes" : "no");
    metrics[0].info.emplace_back(prefix + "load_p999", fmt("%.1f%%", 100.0 * load));
  }

  if (cb.on_complete) cb.on_complete(metrics);
  if (cb.on_status) cb.on_status(BLITZ_STATUS_COMPLETED);
  return BLITZ_OK;
}

}  // namespace cpu_robot_control

extern "C" ::BlitzTask* cpu_robot_control_new(void) {
  return blitz::make_c_task(std::make_unique<cpu_robot_control::CpuRobotControl>());
}
