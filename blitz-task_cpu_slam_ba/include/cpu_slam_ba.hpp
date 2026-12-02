#pragma once

#include <blitz_task.h>

#include <blitz_task.hpp>
#include <cstdint>

namespace cpu_slam_ba {

/**
 * @class CpuSlamBa
 * @brief Global bundle adjustment of a stereo visual SLAM map on all cores.
 *
 * Generates a fixed stereo SLAM map (two laps of a camera rig around an indoor corridor loop, landmarks on the walls,
 * floor and ceiling, noisy and partly mismatched observations, drifted keyframe poses) and refines all keyframe poses
 * and landmarks with Ceres' sparse Schur Levenberg-Marquardt solver under a Huber loss. Every solve rebuilds the
 * problem from the same initial map. Reported in complete solves per minute.
 */
class CPP_TASK_DEMO_EXPORT CpuSlamBa : public blitz::Task {
 public:
  CpuSlamBa();
  ~CpuSlamBa() override;

  [[nodiscard]] std::string_view info_json() const noexcept override;
  blitz::Result configure(const blitz::DataConfig& cfg) override;
  blitz::Result set_timeout(std::uint64_t timeout_ms) override;
  blitz::Result run(const blitz::Callbacks& cb) override;

 private:
  std::uint64_t timeout_ms_;
  std::uint64_t iterations_{0};
};

}  // namespace cpu_slam_ba

extern "C" {
/**
 * @brief Creates a cpu_slam_ba task behind the C task interface.
 * @return new task, owned by the caller
 */
CPP_TASK_DEMO_EXPORT BlitzTask* cpu_slam_ba_new(void);
}
