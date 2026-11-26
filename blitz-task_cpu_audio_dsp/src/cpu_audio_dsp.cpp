#include "cpu_audio_dsp.hpp"

#include <bench_harness.h>
#include <cpu_dispatch.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "engine.hpp"
#include "samples.hpp"

extern "C" const char* CPU_AUDIO_DSP_INFO_JSON;

namespace cpu_audio_dsp {

namespace {

constexpr std::uint64_t DEFAULT_BUDGET_MS = 2000;
constexpr auto kProgressInterval = std::chrono::milliseconds(50);

struct Tier {
  const char* name;
  SessionConfig config;
};

// The scored session is the large tier.
constexpr Tier kTiers[] = {{"small", {8, 4}}, {"medium", {32, 8}}, {"large", {96, 16}}};
constexpr SessionConfig kScoreSession = kTiers[2].config;

constexpr double kDeadlineSeconds = double(kBlockFrames) / kSampleRate;
// A session counts as real time capable while its 99.9th percentile block takes at most this share of the deadline.
// The rest is what a DAW needs for the audio driver, the UI and plugin housekeeping on the same core.
constexpr double kRealtimeLoad = 0.8;
constexpr int kTierWarmupBlocks = 100;
constexpr int kTierBlocks = 1500;
constexpr int kVerifyBlocks = 400;
constexpr int kScoreWarmupBlocks = 200;

bench::Dispatched<KernelsFn> kernel_table() {
  bench::Dispatched<KernelsFn> t;
  t.scalar = &engine_base;
#if BLITZBENCH_ARCH_X86
  t.avx2_fma = &engine_avx2_fma;
  t.avx512 = &engine_avx512;
#elif BLITZBENCH_ARCH_ARM64
  // NEON is the AArch64 baseline, the base TU already uses it.
  t.neon = &engine_base;
#endif
  return t;
}

std::string sample_dir() {
  if (const char* env = std::getenv("BLITZ_AUDIO_DSP_ASSETS")) return env;
#ifdef BLITZ_AUDIO_DSP_ASSETS_DIR
  return BLITZ_AUDIO_DSP_ASSETS_DIR;
#else
  return "assets";
#endif
}

std::string fmt(const char* format, double v) {
  char buf[64];
  std::snprintf(buf, sizeof(buf), format, v);
  return buf;
}

blitz::Metric make_metric(double blocks_per_sec) {
  blitz::Metric m;
  m.name = "throughput_samples";
  m.value = blocks_per_sec;
  m.unit = "ops/s";
  m.direction = BLITZ_DIR_HIGHER_IS_BETTER;
  return m;
}

/// Renders @p blocks blocks of @p config into one interleaved buffer.
std::vector<float> render(const EngineKernels& k, const SessionConfig& config, const SampleSet& set, int blocks) {
  auto engine = k.create(config, set);
  std::vector<float> out(std::size_t(blocks) * kBlockFrames * 2);
  float l[kBlockFrames], r[kBlockFrames];
  for (int b = 0; b < blocks; ++b) {
    engine->process(l, r);
    for (int i = 0; i < kBlockFrames; ++i) {
      out[(std::size_t(b) * kBlockFrames + i) * 2] = l[i];
      out[(std::size_t(b) * kBlockFrames + i) * 2 + 1] = r[i];
    }
  }
  return out;
}

/**
 * @brief Checks the selected tier against the scalar build of the same session.
 *
 * The tiers differ only in vectorization and FMA contraction, so their output agrees up to float rounding, which the
 * compressors and saturators amplify a little. A tier that computes something else is far outside the tolerance.
 */
bool verify(const EngineKernels& k, const SampleSet& set, std::string& error, double& rms_out, double& rel_error) {
  const std::vector<float> got = render(k, kScoreSession, set, kVerifyBlocks);
  const std::vector<float> want = render(*engine_base(), kScoreSession, set, kVerifyBlocks);
  double sum = 0, diff = 0, peak = 0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    if (!std::isfinite(got[i])) {
      error = "session output is not finite";
      return false;
    }
    sum += double(want[i]) * want[i];
    diff += double(got[i] - want[i]) * (got[i] - want[i]);
    peak = std::max(peak, double(std::fabs(got[i])));
  }
  rms_out = std::sqrt(sum / double(got.size()));
  rel_error = std::sqrt(diff / std::max(sum, 1e-30));
  if (rms_out < 1e-3) {
    error = "session output is silent";
    return false;
  }
  if (peak > 0.9) {
    error = "limiter let a peak of " + fmt("%.3f", peak) + " through";
    return false;
  }
  if (rel_error > 1e-2) {
    error = "SIMD tier deviates from the scalar session (relative error " + fmt("%.2e", rel_error) + ")";
    return false;
  }
  return true;
}

struct TierResult {
  double mean_s = 0, p999_s = 0, worst_s = 0;
};

/// Times every block of a fresh session one by one, the way an audio driver would see them.
TierResult measure_tier(const EngineKernels& k, const SessionConfig& config, const SampleSet& set) {
  auto engine = k.create(config, set);
  float l[kBlockFrames], r[kBlockFrames];
  for (int b = 0; b < kTierWarmupBlocks; ++b) engine->process(l, r);
  std::vector<double> times(kTierBlocks);
  for (int b = 0; b < kTierBlocks; ++b) {
    const bench::TimePoint t0 = bench::Clock::now();
    engine->process(l, r);
    times[std::size_t(b)] = bench::duration(t0, bench::Clock::now());
  }
  TierResult res;
  for (double t : times) res.mean_s += t;
  res.mean_s /= double(times.size());
  std::sort(times.begin(), times.end());
  res.p999_s = times[static_cast<std::size_t>(0.999 * double(times.size() - 1))];
  res.worst_s = times.back();
  return res;
}

}  // namespace

CpuAudioDsp::CpuAudioDsp() : timeout_ms_(DEFAULT_BUDGET_MS) {}

CpuAudioDsp::~CpuAudioDsp() = default;

std::string_view CpuAudioDsp::info_json() const noexcept { return CPU_AUDIO_DSP_INFO_JSON; }

blitz::Result CpuAudioDsp::configure(const blitz::DataConfig& cfg) {
  iterations_ = cfg.iterations;
  return BLITZ_OK;
}

blitz::Result CpuAudioDsp::set_timeout(std::uint64_t timeout_ms) {
  timeout_ms_ = timeout_ms;
  return BLITZ_OK;
}

blitz::Result CpuAudioDsp::run(const blitz::Callbacks& cb) {
  if (cb.on_status) cb.on_status(BLITZ_STATUS_RUNNING);
  if (cb.on_start) cb.on_start();

  auto fail = [&](blitz::Result code, const std::string& msg) {
    if (cb.on_error) cb.on_error(code, msg);
    if (cb.on_status) cb.on_status(BLITZ_STATUS_FAILED);
    return code;
  };

  if (timeout_ms_ == 0) return fail(BLITZ_ERR_INVALID_CONFIG, "timeout must be > 0");
  if (!bench::binary_baseline_ok()) {
    return fail(BLITZ_ERR_UNSUPPORTED, "binary was built for a SIMD tier this CPU cannot execute");
  }

  if (!samples_) {
    auto set = std::make_unique<SampleSet>();
    std::string error;
    if (!load_samples(sample_dir(), *set, error)) {
      return fail(BLITZ_ERR_RESOURCE, error + " (set BLITZ_AUDIO_DSP_ASSETS to the directory of the bundled samples)");
    }
    samples_ = std::move(set);
  }
  const SampleSet& set = *samples_;

  bench::SimdTier simd = bench::SimdTier::Scalar;
  const KernelsFn select = kernel_table().best(&simd);
  if (!select) return fail(BLITZ_ERR_UNSUPPORTED, "no audio kernel for this architecture");
  const EngineKernels& k = *select();

  std::string error;
  double out_rms = 0, rel_error = 0;
  if (!verify(k, set, error, out_rms, rel_error)) return fail(BLITZ_ERR_INTERNAL, error);

  auto emit = [&](double blocks_per_sec) {
    if (cb.on_progress) cb.on_progress(make_metric(blocks_per_sec));
  };

  auto engine = k.create(kScoreSession, set);
  float l[kBlockFrames], r[kBlockFrames];
  for (int b = 0; b < kScoreWarmupBlocks; ++b) engine->process(l, r);

  const bench::TimePoint start = bench::Clock::now();
  const bench::TimePoint deadline = start + std::chrono::milliseconds(timeout_ms_);
  bench::TimePoint now = start;
  bench::TimePoint next_report = start + kProgressInterval;
  std::uint64_t blocks = 0;
  while (now < deadline && (iterations_ == 0 || blocks < iterations_)) {
    for (int b = 0; b < 8; ++b) engine->process(l, r);
    blocks += 8;
    now = bench::Clock::now();
    if (now >= next_report) {
      emit(double(blocks) / bench::duration(start, now));
      next_report = now + kProgressInterval;
    }
  }
  const double secs = bench::duration(start, now);
  const double blocks_per_sec = secs > 0.0 ? double(blocks) / secs : 0.0;
  for (int i = 0; i < kBlockFrames; ++i) {
    if (!std::isfinite(l[i]) || !std::isfinite(r[i])) return fail(BLITZ_ERR_INTERNAL, "session output is not finite");
  }

  std::vector<blitz::Metric> metrics{make_metric(blocks_per_sec)};
  metrics[0].info = {
      {"simd_tier", bench::tier_name(simd)},
      {"sample_rate", std::to_string(kSampleRate)},
      {"block_frames", std::to_string(kBlockFrames)},
      {"session_tracks", std::to_string(kScoreSession.tracks)},
      {"session_groups", std::to_string(kScoreSession.groups)},
      {"blocks", std::to_string(blocks)},
      {"realtime_factor", fmt("%.1f", blocks_per_sec * kDeadlineSeconds)},
      {"reference_error", fmt("%.2e", rel_error)},
  };

  // Real time verdicts per session size, from the slowest blocks rather than the average.
  for (const Tier& tier : kTiers) {
    const TierResult res = measure_tier(k, tier.config, set);
    const double load = res.p999_s / kDeadlineSeconds;
    const std::string prefix = std::string("tier_") + tier.name + "_";
    metrics[0].info.emplace_back(prefix + "tracks", std::to_string(tier.config.tracks));
    metrics[0].info.emplace_back(prefix + "realtime", load <= kRealtimeLoad ? "yes" : "no");
    metrics[0].info.emplace_back(prefix + "dsp_load_p999", fmt("%.1f%%", 100.0 * load));
    metrics[0].info.emplace_back(prefix + "mean_ms", fmt("%.3f", res.mean_s * 1e3));
    metrics[0].info.emplace_back(prefix + "worst_ms", fmt("%.3f", res.worst_s * 1e3));
  }
  metrics[0].info.emplace_back("deadline_ms", fmt("%.3f", kDeadlineSeconds * 1e3));

  if (cb.on_complete) cb.on_complete(metrics);
  if (cb.on_status) cb.on_status(BLITZ_STATUS_COMPLETED);
  return BLITZ_OK;
}

}  // namespace cpu_audio_dsp

extern "C" ::BlitzTask* cpu_audio_dsp_new(void) {
  return blitz::make_c_task(std::make_unique<cpu_audio_dsp::CpuAudioDsp>());
}
