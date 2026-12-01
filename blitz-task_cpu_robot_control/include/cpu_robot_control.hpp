#pragma once

#include <blitz_task.h>

#include <blitz_task.hpp>
#include <cstdint>

namespace cpu_robot_control {

/**
 * @class CpuRobotControl
 * @brief Real time control loop of a 7 axis robot arm on a single thread.
 *
 * Runs a KUKA LBR iiwa 14 under model predictive torque control at 1 kHz: every cycle linearizes the arm dynamics
 * with Pinocchio and solves a sparse MPC problem with OSQP, while a simulated arm stands in for the robot. Cycles start
 * on a fixed 1 ms grid (busy waiting in between). Reported as the 99.9th percentile of the controller's cycle time in
 * nanoseconds; the metric info also tells which control rates that tail would hold.
 */
class CPP_TASK_DEMO_EXPORT CpuRobotControl : public blitz::Task {
 public:
  CpuRobotControl();

  [[nodiscard]] std::string_view info_json() const noexcept override;
  blitz::Result configure(const blitz::DataConfig& cfg) override;
  blitz::Result set_timeout(std::uint64_t timeout_ms) override;
  blitz::Result run(const blitz::Callbacks& cb) override;

 private:
  std::uint64_t timeout_ms_;
  std::uint64_t iterations_{0};
};

}  // namespace cpu_robot_control

extern "C" {
/**
 * @brief Creates a cpu_robot_control task behind the C task interface.
 * @return new task, owned by the caller
 */
CPP_TASK_DEMO_EXPORT BlitzTask* cpu_robot_control_new(void);
}
