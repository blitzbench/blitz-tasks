#pragma once

#include <blitz_task.h>

#include <blitz_task.hpp>
#include <cstdint>
#include <memory>

namespace cpu_audio_dsp {

struct SampleSet;

/**
 * @class CpuAudioDsp
 * @brief Real time audio mixer session on a single thread.
 *
 * Renders a large mixer session (sample voices, channel strips with EQ, compressor and oversampled saturation, group
 * buses, convolution reverb, delay and a limited master bus) block by block at 48 kHz and 128 frames per block. The
 * SIMD tier is chosen at runtime (cpu_dispatch.h). Reported in blocks rendered per second; the metric info also tells
 * for a small, a medium and a large session whether the slowest blocks still meet the real time deadline.
 */
class CPP_TASK_DEMO_EXPORT CpuAudioDsp : public blitz::Task {
 public:
  CpuAudioDsp();
  ~CpuAudioDsp() override;

  [[nodiscard]] std::string_view info_json() const noexcept override;
  blitz::Result configure(const blitz::DataConfig& cfg) override;
  blitz::Result set_timeout(std::uint64_t timeout_ms) override;
  blitz::Result run(const blitz::Callbacks& cb) override;

 private:
  std::uint64_t timeout_ms_;
  std::uint64_t iterations_{0};
  std::unique_ptr<SampleSet> samples_;
};

}  // namespace cpu_audio_dsp

extern "C" {
/**
 * @brief Creates a cpu_audio_dsp task behind the C task interface.
 * @return new task, owned by the caller
 */
CPP_TASK_DEMO_EXPORT BlitzTask* cpu_audio_dsp_new(void);
}
