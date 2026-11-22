#include "cpu_pointcloud.hpp"

#include <bench_harness.h>
#include <cpu_topology.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "pipeline.hpp"
#include "scene.hpp"

extern "C" const char* CPU_POINTCLOUD_INFO_JSON;

namespace cpu_pointcloud {

namespace {

constexpr std::uint64_t DEFAULT_BUDGET_MS = 2000;
constexpr auto kProgressInterval = std::chrono::milliseconds(50);

constexpr int kScanCount = 48;
constexpr double kMapSpacing = 0.25;
constexpr int kMapBuildDepth = 3;
constexpr double kPi = 3.14159265358979323846;

// Initial guesses are off by up to this much, about what a wheel odometry prediction drifts between two scans.
constexpr double kGuessTranslation = 0.3;
constexpr double kGuessYaw = 1.5 * kPi / 180.0;
constexpr double kGuessTilt = 0.3 * kPi / 180.0;

// An aligned scan must land this close to the pose it was simulated from.
constexpr double kMaxTranslationError = 0.05;
constexpr double kMaxRotationError = 0.25 * kPi / 180.0;

double centered(std::uint64_t seed, int i) {
  std::uint64_t x = seed + 0x9e3779b97f4a7c15ull * std::uint64_t(i + 1);
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  x ^= x >> 31;
  return double(x >> 11) * (2.0 / 9007199254740992.0) - 1.0;
}

std::string fmt(const char* format, double v) {
  char buf[64];
  std::snprintf(buf, sizeof(buf), format, v);
  return buf;
}

blitz::Metric make_metric(double fps) {
  blitz::Metric m;
  m.name = "fps";
  m.value = fps;
  m.unit = "fps";
  m.direction = BLITZ_DIR_HIGHER_IS_BETTER;
  return m;
}

template <typename Fn>
void parallel_for(unsigned threads, int count, Fn&& fn) {
  std::atomic<int> next{0};
  std::vector<std::thread> pool;
  pool.reserve(threads);
  for (unsigned t = 0; t < threads; ++t) {
    pool.emplace_back([&] {
      for (int i = next.fetch_add(1); i < count; i = next.fetch_add(1)) fn(i);
    });
  }
  for (auto& th : pool) th.join();
}

struct WorkerStats {
  std::uint64_t scans = 0;
  std::uint64_t nn_queries = 0;
  std::uint64_t input_points = 0;
  std::uint64_t voxels = 0;
  std::uint64_t planar_points = 0;
  double max_translation_error = 0.0;
  double max_rotation_error = 0.0;
};

}  // namespace

CpuPointcloud::CpuPointcloud() : timeout_ms_(DEFAULT_BUDGET_MS) {}

CpuPointcloud::~CpuPointcloud() = default;

std::string_view CpuPointcloud::info_json() const noexcept { return CPU_POINTCLOUD_INFO_JSON; }

blitz::Result CpuPointcloud::configure(const blitz::DataConfig& cfg) {
  iterations_ = cfg.iterations;
  return BLITZ_OK;
}

blitz::Result CpuPointcloud::set_timeout(std::uint64_t timeout_ms) {
  timeout_ms_ = timeout_ms;
  return BLITZ_OK;
}

blitz::Result CpuPointcloud::run(const blitz::Callbacks& cb) {
  if (cb.on_status) cb.on_status(BLITZ_STATUS_RUNNING);
  if (cb.on_start) cb.on_start();

  auto fail = [&](blitz::Result code, const std::string& msg) {
    if (cb.on_error) cb.on_error(code, msg);
    if (cb.on_status) cb.on_status(BLITZ_STATUS_FAILED);
    return code;
  };

  if (timeout_ms_ == 0) {
    return fail(BLITZ_ERR_INVALID_CONFIG, "timeout must be > 0");
  }

  const unsigned threads = bench::core_count();
  const bench::TimePoint setup_start = bench::Clock::now();

  const Scene scene;
  std::vector<Pose> truth(kScanCount), guess(kScanCount);
  const double first = 10.0, step = (scene.route_length() - 2.0 * first) / (kScanCount - 1);
  for (int i = 0; i < kScanCount; ++i) {
    truth[i] = scene.sensor_pose(first + step * i);
    const Vec3 dt{kGuessTranslation * centered(1, i), kGuessTranslation * centered(2, i),
                  0.3 * kGuessTranslation * centered(3, i)};
    const Mat3 dr = rotation_rpy(kGuessTilt * centered(4, i), kGuessTilt * centered(5, i), kGuessYaw * centered(6, i));
    guess[i] = {dr * truth[i].r, truth[i].t + dt};
  }

  std::vector<std::vector<Vec3f>> scans(kScanCount);
  parallel_for(threads, kScanCount, [&](int i) { scene.scan(truth[i], std::uint64_t(i), scans[i]); });

  Map map;
  {
    std::vector<Vec3f> points, normals;
    scene.sample_map(kMapSpacing, points, normals);
    map.build(points, normals, kMapBuildDepth);
  }
  const double setup_ms = bench::duration(setup_start, bench::Clock::now()) * 1e3;

  std::size_t scan_bytes = 0;
  for (const auto& s : scans) scan_bytes += s.size() * sizeof(Vec3f);
  const std::size_t map_bytes = map.tree.memory_bytes() + map.normals.size() * sizeof(Vec3f);

  std::vector<ScanAligner> aligners(threads);
  std::vector<WorkerStats> stats(threads);

  // Warm-up: one scan per thread faults in the working buffers and the hot part of the map.
  {
    std::vector<std::thread> warm;
    for (unsigned t = 0; t < threads; ++t) {
      warm.emplace_back([&, t] {
        const int i = int(t % kScanCount);
        AlignStats s;
        aligners[t].align(scans[i], guess[i], map, s);
      });
    }
    for (auto& w : warm) w.join();
  }

  std::atomic<std::uint64_t> next{0};
  std::atomic<std::uint64_t> completed{0};
  const std::uint64_t max_items = iterations_;

  const bench::TimePoint start = bench::Clock::now();
  const bench::TimePoint deadline = start + std::chrono::milliseconds(timeout_ms_);

  std::vector<std::thread> workers;
  workers.reserve(threads);
  for (unsigned t = 0; t < threads; ++t) {
    workers.emplace_back([&, t] {
      WorkerStats& ws = stats[t];
      AlignStats s;
      while (bench::Clock::now() < deadline) {
        const std::uint64_t n = next.fetch_add(1, std::memory_order_relaxed);
        if (max_items != 0 && n >= max_items) break;
        const int i = int(n % kScanCount);
        const Pose est = aligners[t].align(scans[i], guess[i], map, s);

        ws.max_translation_error = std::max(ws.max_translation_error, norm(est.t - truth[i].t));
        ws.max_rotation_error = std::max(ws.max_rotation_error, rotation_angle(truth[i].r.transposed() * est.r));
        ws.nn_queries += s.nn_queries;
        ws.input_points += s.input_points;
        ws.voxels += s.voxels;
        ws.planar_points += s.planar_points;
        ++ws.scans;
        completed.fetch_add(1, std::memory_order_relaxed);
      }
    });
  }

  // Callbacks fire only from this thread; workers just bump counters.
  auto next_report = start + kProgressInterval;
  while (bench::Clock::now() < deadline) {
    if (max_items != 0 && completed.load(std::memory_order_relaxed) >= max_items) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    const auto now = bench::Clock::now();
    if (cb.on_progress && now >= next_report) {
      const double secs = bench::duration(start, now);
      cb.on_progress(make_metric(secs > 0.0 ? double(completed.load(std::memory_order_relaxed)) / secs : 0.0));
      next_report = now + kProgressInterval;
    }
  }
  for (auto& w : workers) w.join();
  const double secs = bench::duration(start, bench::Clock::now());

  WorkerStats total;
  for (const WorkerStats& ws : stats) {
    total.scans += ws.scans;
    total.nn_queries += ws.nn_queries;
    total.input_points += ws.input_points;
    total.voxels += ws.voxels;
    total.planar_points += ws.planar_points;
    total.max_translation_error = std::max(total.max_translation_error, ws.max_translation_error);
    total.max_rotation_error = std::max(total.max_rotation_error, ws.max_rotation_error);
  }

  if (total.scans == 0) {
    return fail(BLITZ_ERR_INTERNAL, "no scan finished within the time budget");
  }
  if (!(total.max_translation_error < kMaxTranslationError) || !(total.max_rotation_error < kMaxRotationError)) {
    return fail(BLITZ_ERR_INTERNAL, "scan alignment did not converge to the true pose (error " +
                                        fmt("%.3f", total.max_translation_error) + " m, " +
                                        fmt("%.3f", total.max_rotation_error * 180.0 / kPi) + " deg)");
  }

  const double scans_done = double(total.scans);
  std::vector<blitz::Metric> metrics{make_metric(secs > 0.0 ? scans_done / secs : 0.0)};
  metrics[0].info = {
      {"threads", std::to_string(threads)},
      {"scans_aligned", std::to_string(total.scans)},
      {"scan_set", std::to_string(kScanCount)},
      {"points_per_scan", fmt("%.0f", double(total.input_points) / scans_done)},
      {"voxels_per_scan", fmt("%.0f", double(total.voxels) / scans_done)},
      {"icp_points_per_scan", fmt("%.0f", double(total.planar_points) / scans_done)},
      {"icp_iterations", std::to_string(ScanAligner::kIcpIterations)},
      {"map_points", std::to_string(map.tree.size())},
      {"working_set_mib", std::to_string((map_bytes + scan_bytes) >> 20)},
      {"nn_queries_per_sec_m", fmt("%.2f", secs > 0.0 ? double(total.nn_queries) / secs / 1e6 : 0.0)},
      {"max_translation_error_cm", fmt("%.2f", total.max_translation_error * 100.0)},
      {"max_rotation_error_deg", fmt("%.3f", total.max_rotation_error * 180.0 / kPi)},
      {"scene_primitives", std::to_string(scene.primitive_count())},
      {"setup_ms", fmt("%.0f", setup_ms)},
  };

  if (cb.on_complete) cb.on_complete(metrics);
  if (cb.on_status) cb.on_status(BLITZ_STATUS_COMPLETED);
  return BLITZ_OK;
}

}  // namespace cpu_pointcloud

extern "C" ::BlitzTask* cpu_pointcloud_new(void) {
  return blitz::make_c_task(std::make_unique<cpu_pointcloud::CpuPointcloud>());
}
