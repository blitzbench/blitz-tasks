#pragma once

#include <memory>
#include <string>

namespace cpu_robot_control {

/// Period of the control loop, in seconds.
constexpr double kControlPeriod = 1e-3;

/// Size of the optimization problem the controller solves in every cycle.
struct ProblemSize {
  int horizon = 0;
  double stage_seconds = 0;
  int variables = 0;
  int constraints = 0;
  int admm_iterations = 0;
};

/**
 * @brief KUKA LBR iiwa 14 under model predictive torque control, with a simulated arm as the plant.
 *
 * The controller linearizes the arm dynamics around the measured state (Pinocchio, ABA derivatives), builds a sparse
 * MPC problem over a fixed horizon with joint position, velocity and torque limits and solves it with OSQP, warm
 * started from the previous cycle. The tool follows a periodic reference trajectory. The plant carries a payload the
 * controller does not know about and has joint damping, so the controller has to correct for model error.
 */
class ControlLoop {
 public:
  /**
   * @brief Builds the robot models, the reference trajectory and the solver.
   * @param error set when nullptr is returned
   * @return the loop at the start of the trajectory, or nullptr
   */
  static std::unique_ptr<ControlLoop> create(std::string& error);

  virtual ~ControlLoop() = default;

  /// Puts the plant on the start of the reference trajectory and clears the solver's warm start.
  virtual void reset() = 0;

  /**
   * @brief One controller cycle: reads the measured state, linearizes the dynamics, updates and solves the MPC
   *        problem and latches the first torque of the solution as the command.
   * @param error set when false is returned
   * @return false if the solver failed or returned a non finite command
   */
  virtual bool control(std::string& error) = 0;

  /// Advances the simulated arm by one control period under the latched torque command.
  virtual void simulate() = 0;

  /// Distance between the tool and its reference position after the last simulate(), in meters.
  [[nodiscard]] virtual double tracking_error() const = 0;

  /// Whether the simulated arm is inside its joint position and velocity limits.
  [[nodiscard]] virtual bool within_limits() const = 0;

  /// Dimensions of the problem solved per cycle.
  [[nodiscard]] virtual ProblemSize problem_size() const = 0;
};

}  // namespace cpu_robot_control
