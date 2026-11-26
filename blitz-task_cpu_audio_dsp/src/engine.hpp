#pragma once

/**
 * @file engine.hpp
 * @brief Audio session shared by the per-tier kernel TUs of cpu_audio_dsp.
 *
 * A session is a mixer graph like a DAW project: tracks play sample voices through a channel strip (EQ, compressor,
 * oversampled saturation), feed group buses (EQ, compressor) and two send effects (convolution reverb, ping-pong
 * delay), and everything ends in a master bus with EQ and a lookahead limiter. One process() call renders one block
 * of stereo audio on the calling thread.
 *
 * Each tier TU compiles engine_impl.inl and PocketFFT into its own namespace with only that tier's ISA flags (see
 * BlitzKernelTiers.cmake). This header carries no ISA flags and is safe to include anywhere.
 */

#include <platform.h>

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace cpu_audio_dsp {

inline constexpr int kSampleRate = 48000;
/// Frames per block. At 48 kHz a block is due every 2.67 ms, a common low latency DAW setting.
inline constexpr int kBlockFrames = 128;

/// Stereo audio at kSampleRate.
struct Sample {
  std::string name;
  std::vector<float> left;
  std::vector<float> right;
};

/// Everything a session plays: the instrument samples and the reverb impulse response.
struct SampleSet {
  std::vector<Sample> samples;
  Sample impulse_response;
};

struct SessionConfig {
  int tracks = 0;
  int groups = 0;
};

/**
 * @class Engine
 * @brief One running session.
 */
class Engine {
 public:
  virtual ~Engine() = default;
  /// Renders the next block of kBlockFrames frames of the master bus.
  virtual void process(float* left, float* right) = 0;
};

/**
 * @struct EngineKernels
 * @brief Entry points of one SIMD tier.
 */
struct EngineKernels {
  /// Builds a session; @p set must outlive it.
  std::unique_ptr<Engine> (*create)(const SessionConfig& config, const SampleSet& set);
};

/// Returns the entry points of one tier. Used as the dispatch table slot type.
using KernelsFn = const EngineKernels* (*)();

const EngineKernels* engine_base();
#if BLITZBENCH_ARCH_X86
const EngineKernels* engine_avx2_fma();
const EngineKernels* engine_avx512();
#endif

}  // namespace cpu_audio_dsp
