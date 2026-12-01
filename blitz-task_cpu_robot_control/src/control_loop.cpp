#include "control_loop.hpp"

#include <osqp.h>

#include <Eigen/SparseCore>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <pinocchio/algorithm/aba-derivatives.hpp>
#include <pinocchio/algorithm/aba.hpp>
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#include <pinocchio/algorithm/rnea.hpp>
#include <pinocchio/multibody.hpp>
#include <pinocchio/spatial.hpp>
#include <vector>

namespace cpu_robot_control {

namespace {

namespace pin = pinocchio;

constexpr int kDof = 7;
constexpr int kNx = 2 * kDof;

using Vec3 = Eigen::Vector3d;
using Vec7 = Eigen::Matrix<double, kDof, 1>;
using Mat7 = Eigen::Matrix<double, kDof, kDof>;
using Mat37 = Eigen::Matrix<double, 3, kDof>;
using SparseMatrix = Eigen::SparseMatrix<double, Eigen::ColMajor, OSQPInt>;

struct LinkSpec {
  double xyz[3], rpy[3];            // joint origin in the parent link
  double mass, com[3], inertia[3];  // principal moments about the center of mass, link axes
  double limit, velocity, effort;   // symmetric joint limits
};

// KUKA LBR iiwa 14 as in iiwa14_no_collision.urdf of Drake's iiwa_description (RobotLocomotion/models).
constexpr double kPi = 3.141592653589793;
constexpr double kHalfPi = 1.570796326794897;
constexpr LinkSpec kIiwa14[kDof] = {
    {{0, 0, 0.1575},
     {0, 0, 0},
     5.76,
     {0, -0.03, 0.12},
     {0.033, 0.0333, 0.0123},
     2.96705972839,
     1.4835298641951802,
     320},
    {{0, 0, 0.2025},
     {kHalfPi, 0, kPi},
     6.35,
     {0.0003, 0.059, 0.042},
     {0.0305, 0.011, 0.0304},
     2.09439510239,
     1.4835298641951802,
     320},
    {{0, 0.2045, 0},
     {kHalfPi, 0, kPi},
     3.5,
     {0, 0.03, 0.13},
     {0.025, 0.0238, 0.0076},
     2.96705972839,
     1.7453292519943295,
     176},
    {{0, 0, 0.2155},
     {kHalfPi, 0, 0},
     3.5,
     {0, 0.067, 0.034},
     {0.017, 0.006, 0.0164},
     2.09439510239,
     1.3089969389957472,
     176},
    {{0, 0.1845, 0},
     {-kHalfPi, kPi, 0},
     3.5,
     {0.0001, 0.021, 0.076},
     {0.01, 0.0087, 0.00449},
     2.96705972839,
     2.2689280275926285,
     110},
    {{0, 0, 0.2155},
     {kHalfPi, 0, 0},
     1.8,
     {0, 0.0006, 0.0004},
     {0.0049, 0.0047, 0.0036},
     2.09439510239,
     2.356194490192345,
     40},
    {{0, 0.081, 0}, {-kHalfPi, kPi, 0}, 1.2, {0, 0, 0.02}, {0.001, 0.001, 0.001}, 3.05432619099, 2.356194490192345, 40},
};
constexpr double kFlange = 0.045;  // tool0 above link 7
// Plant only: joint damping from the URDF and a gripper with part the controller's model leaves out.
constexpr double kJointDamping = 0.5;
constexpr double kPayloadMass = 1.0;
constexpr double kPayloadOffset = 0.08;
constexpr int kSubsteps = 4;

// MPC: stages of kStageTicks control periods, joint state x = (q, v), input u = joint torques.
constexpr int kHorizon = 10;
constexpr int kStageTicks = 20;
constexpr double kStage = kStageTicks * kControlPeriod;
// A fixed iteration count (no termination checks, no rho adaptation) gives every machine the same amount of work.
constexpr int kAdmmIterations = 25;
// Small step size: the warm start already sits close to the optimum, so the iterations mostly polish it.
constexpr double kAdmmRho = 3e-4;
constexpr double kLimitMargin = 0.05;
constexpr double kToolWeight = 2e4;
constexpr double kPostureWeight = 5.0;
constexpr double kVelocityWeight = 0.5;
constexpr double kTorqueWeight = 1e-4;
constexpr double kTerminalScale = 10.0;

// Periodic joint space reference, every joint a whole number of cycles per period.
constexpr int kRefTicks = 8000;
constexpr double kRefCenter[kDof] = {0, 0.6, 0, -1.4, 0, 0.9, 0};
constexpr double kRefAmplitude[kDof] = {0.9, 0.35, 0.6, 0.45, 0.8, 0.45, 1.0};
constexpr int kRefHarmonic[kDof] = {1, 2, 1, 2, 3, 2, 2};
constexpr double kRefPhase[kDof] = {0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0};

constexpr int q_col(int k) { return kNx * k; }
constexpr int v_col(int k) { return kNx * k + kDof; }
constexpr int u_col(int k) { return kNx * (kHorizon + 1) + kDof * k; }
constexpr int kVariables = kNx * (kHorizon + 1) + kDof * kHorizon;
constexpr int kConstraints = kNx * (kHorizon + 1) + kNx * kHorizon + kDof * kHorizon;

pin::Model build_model(bool plant) {
  pin::Model model;
  pin::JointIndex parent = 0;
  for (int i = 0; i < kDof; ++i) {
    const LinkSpec& s = kIiwa14[i];
    const Eigen::Matrix3d rot =
        (Eigen::AngleAxisd(s.rpy[2], Vec3::UnitZ()) * Eigen::AngleAxisd(s.rpy[1], Vec3::UnitY()) *
         Eigen::AngleAxisd(s.rpy[0], Vec3::UnitX()))
            .toRotationMatrix();
    parent = model.addJoint(parent, pin::JointModelRZ(), pin::SE3(rot, Vec3(s.xyz[0], s.xyz[1], s.xyz[2])),
                            "iiwa_joint_" + std::to_string(i + 1));
    const Vec3 moments(s.inertia[0], s.inertia[1], s.inertia[2]);
    model.appendBodyToJoint(parent, pin::Inertia(s.mass, Vec3(s.com[0], s.com[1], s.com[2]), moments.asDiagonal()));
  }
  if (plant) {
    model.appendBodyToJoint(
        parent, pin::Inertia(kPayloadMass, Vec3(0, 0, kFlange + kPayloadOffset), Eigen::Matrix3d::Identity() * 2e-3));
  }
  model.addFrame(
      pin::Frame("tool0", parent, pin::SE3(Eigen::Matrix3d::Identity(), Vec3(0, 0, kFlange)), pin::OP_FRAME));
  return model;
}

struct RefSample {
  Vec7 q, v, tau;
  Vec3 tool;
};

/// Finds the position of every (row, col) entry, in emission order, inside the compressed matrix.
std::vector<OSQPInt> slots_of(const SparseMatrix& m, const std::vector<Eigen::Triplet<double, OSQPInt>>& entries) {
  std::vector<OSQPInt> slots;
  slots.reserve(entries.size());
  for (const auto& e : entries) {
    const OSQPInt* begin = m.innerIndexPtr() + m.outerIndexPtr()[e.col()];
    const OSQPInt* end = m.innerIndexPtr() + m.outerIndexPtr()[e.col() + 1];
    slots.push_back(static_cast<OSQPInt>(std::lower_bound(begin, end, e.row()) - m.innerIndexPtr()));
  }
  return slots;
}

class MpcLoop final : public ControlLoop {
 public:
  MpcLoop()
      : ctrl_model_(build_model(false)),
        plant_model_(build_model(true)),
        ctrl_data_(ctrl_model_),
        plant_data_(plant_model_),
        ctrl_tool_(ctrl_model_.getFrameId("tool0")),
        plant_tool_(plant_model_.getFrameId("tool0")) {}

  ~MpcLoop() override {
    if (solver_) osqp_cleanup(solver_);
  }

  bool setup(std::string& error) {
    build_reference();
    load_state(0);
    linearize();

    std::vector<Eigen::Triplet<double, OSQPInt>> entries;
    auto collect = [&entries](int row, int col, double v) { entries.emplace_back(row, col, v); };
    emit_cost_matrix(collect);
    P_.resize(kVariables, kVariables);
    P_.setFromTriplets(entries.begin(), entries.end());
    P_.makeCompressed();
    p_slots_ = slots_of(P_, entries);

    entries.clear();
    emit_constraints(collect);
    A_.resize(kConstraints, kVariables);
    A_.setFromTriplets(entries.begin(), entries.end());
    A_.makeCompressed();
    a_slots_ = slots_of(A_, entries);

    if (static_cast<Eigen::Index>(p_slots_.size()) != P_.nonZeros() ||
        static_cast<Eigen::Index>(a_slots_.size()) != A_.nonZeros()) {
      error = "MPC matrices have duplicate entries";
      return false;
    }

    cost_.setZero(kVariables);
    lower_.setZero(kConstraints);
    upper_.setZero(kConstraints);
    int r = kNx * (kHorizon + 1) + kNx * kHorizon;
    for (int k = 1; k <= kHorizon; ++k) {
      for (int i = 0; i < kDof; ++i) {
        const LinkSpec& s = kIiwa14[i];
        const int rq = kNx * (kHorizon + 1) + kNx * (k - 1) + i;
        lower_[rq] = -s.limit + kLimitMargin;
        upper_[rq] = s.limit - kLimitMargin;
        lower_[rq + kDof] = -s.velocity;
        upper_[rq + kDof] = s.velocity;
      }
    }
    for (int k = 0; k < kHorizon; ++k) {
      for (int i = 0; i < kDof; ++i, ++r) {
        lower_[r] = -kIiwa14[i].effort;
        upper_[r] = kIiwa14[i].effort;
      }
    }
    fill_vectors();

    OSQPCscMatrix p_csc{}, a_csc{};
    OSQPCscMatrix_set_data(&p_csc, kVariables, kVariables, P_.nonZeros(), P_.valuePtr(), P_.innerIndexPtr(),
                           P_.outerIndexPtr());
    OSQPCscMatrix_set_data(&a_csc, kConstraints, kVariables, A_.nonZeros(), A_.valuePtr(), A_.innerIndexPtr(),
                           A_.outerIndexPtr());
    OSQPSettings settings;
    osqp_set_default_settings(&settings);
    settings.verbose = 0;
    settings.warm_starting = 1;
    settings.polishing = 0;
    settings.adaptive_rho = OSQP_ADAPTIVE_RHO_UPDATE_DISABLED;
    settings.check_termination = 0;
    settings.max_iter = kAdmmIterations;
    settings.rho = kAdmmRho;
    const OSQPInt status = osqp_setup(&solver_, &p_csc, cost_.data(), &a_csc, lower_.data(), upper_.data(),
                                      kConstraints, kVariables, &settings);
    if (status != 0) {
      error = std::string("OSQP setup failed: ") + osqp_error_message(status);
      return false;
    }
    px_.assign(P_.valuePtr(), P_.valuePtr() + P_.nonZeros());
    ax_.assign(A_.valuePtr(), A_.valuePtr() + A_.nonZeros());
    reset();
    return true;
  }

  void reset() override {
    load_state(0);
    // Warm start from the reference so the first cycles already solve a sensible problem.
    Eigen::VectorXd guess = Eigen::VectorXd::Zero(kVariables);
    for (int k = 0; k <= kHorizon; ++k) {
      const RefSample& s = ref_[std::size_t(k * kStageTicks % kRefTicks)];
      guess.segment<kDof>(q_col(k)) = s.q;
      guess.segment<kDof>(v_col(k)) = s.v;
      if (k < kHorizon) guess.segment<kDof>(u_col(k)) = s.tau;
    }
    osqp_warm_start(solver_, guess.data(), nullptr);
  }

  bool control(std::string& error) override {
    linearize();
    std::size_t t = 0;
    emit_cost_matrix([&](int, int, double v) { px_[std::size_t(p_slots_[t++])] = v; });
    t = 0;
    emit_constraints([&](int, int, double v) { ax_[std::size_t(a_slots_[t++])] = v; });
    fill_vectors();

    if (osqp_update_data_vec(solver_, cost_.data(), lower_.data(), upper_.data()) != 0 ||
        osqp_update_data_mat(solver_, px_.data(), nullptr, OSQPInt(px_.size()), ax_.data(), nullptr,
                             OSQPInt(ax_.size())) != 0) {
      error = "OSQP rejected the problem update";
      return false;
    }
    osqp_solve(solver_);
    const OSQPInt status = solver_->info->status_val;
    if (status != OSQP_SOLVED && status != OSQP_MAX_ITER_REACHED && status != OSQP_SOLVED_INACCURATE) {
      error = std::string("OSQP failed: ") + solver_->info->status;
      return false;
    }
    const OSQPFloat* z = solver_->solution->x;
    for (int i = 0; i < kDof; ++i) {
      const double u = z[u_col(0) + i];
      if (!std::isfinite(u)) {
        error = "controller produced a non finite torque";
        return false;
      }
      command_[i] = std::clamp(u, -kIiwa14[i].effort, kIiwa14[i].effort);
    }
    return true;
  }

  void simulate() override {
    const double dt = kControlPeriod / kSubsteps;
    for (int s = 0; s < kSubsteps; ++s) {
      const Vec7 tau = command_ - kJointDamping * v_;
      pin::aba(plant_model_, plant_data_, q_, v_, tau);
      v_ += dt * plant_data_.ddq;
      q_ += dt * v_;
    }
    ++tick_;
    pin::forwardKinematics(plant_model_, plant_data_, q_);
    const Vec3 tool = pin::updateFramePlacement(plant_model_, plant_data_, plant_tool_).translation();
    error_ = (tool - ref_at(0).tool).norm();
  }

  [[nodiscard]] double tracking_error() const override { return error_; }

  [[nodiscard]] bool within_limits() const override {
    for (int i = 0; i < kDof; ++i) {
      if (std::fabs(q_[i]) > kIiwa14[i].limit || std::fabs(v_[i]) > 1.05 * kIiwa14[i].velocity) return false;
    }
    return true;
  }

  [[nodiscard]] ProblemSize problem_size() const override {
    return {kHorizon, kStage, kVariables, kConstraints, kAdmmIterations};
  }

 private:
  void build_reference() {
    ref_.resize(kRefTicks);
    const double period = kRefTicks * kControlPeriod;
    for (int t = 0; t < kRefTicks; ++t) {
      Vec7 acc;
      RefSample& s = ref_[std::size_t(t)];
      for (int i = 0; i < kDof; ++i) {
        const double w = 2.0 * kPi * kRefHarmonic[i] / period;
        const double phase = w * t * kControlPeriod + kRefPhase[i];
        s.q[i] = kRefCenter[i] + kRefAmplitude[i] * std::sin(phase);
        s.v[i] = kRefAmplitude[i] * w * std::cos(phase);
        acc[i] = -kRefAmplitude[i] * w * w * std::sin(phase);
      }
      s.tau = pin::rnea(ctrl_model_, ctrl_data_, s.q, s.v, acc);
      pin::forwardKinematics(ctrl_model_, ctrl_data_, s.q);
      s.tool = pin::updateFramePlacement(ctrl_model_, ctrl_data_, ctrl_tool_).translation();
    }
  }

  const RefSample& ref_at(int stage_ticks) const {
    return ref_[std::size_t((tick_ + std::uint64_t(stage_ticks)) % kRefTicks)];
  }

  void load_state(std::uint64_t tick) {
    tick_ = tick;
    q_ = ref_at(0).q;
    v_ = ref_at(0).v;
    command_ = ref_at(0).tau;
    error_ = 0;
  }

  /// Dynamics derivatives and tool Jacobian at the measured state and the last command.
  void linearize() {
    q_bar_ = q_;
    v_bar_ = v_;
    u_bar_ = command_;
    pin::computeABADerivatives(ctrl_model_, ctrl_data_, q_bar_, v_bar_, u_bar_);
    a_bar_ = ctrl_data_.ddq;
    dq_ = ctrl_data_.ddq_dq;
    dv_ = ctrl_data_.ddq_dv;
    minv_ = ctrl_data_.Minv;
    minv_.triangularView<Eigen::StrictlyLower>() = minv_.transpose();

    Eigen::Matrix<double, 6, kDof> jac;
    jac.setZero();
    pin::computeFrameJacobian(ctrl_model_, ctrl_data_, q_bar_, ctrl_tool_, pin::LOCAL_WORLD_ALIGNED, jac);
    tool_bar_ = pin::updateFramePlacement(ctrl_model_, ctrl_data_, ctrl_tool_).translation();
    jac_ = jac.topRows<3>();
  }

  /**
   * Upper triangle of the cost Hessian. Per stage: posture and velocity tracking, the tool position linearized with
   * the Jacobian at the measured state, and torque tracking against the reference's inverse dynamics.
   */
  template <class Emit>
  void emit_cost_matrix(Emit&& emit) const {
    const Mat7 tool_hessian = kToolWeight * jac_.transpose() * jac_;
    for (int k = 1; k <= kHorizon; ++k) {
      const double s = 2.0 * (k == kHorizon ? kTerminalScale : 1.0);
      for (int j = 0; j < kDof; ++j) {
        for (int i = 0; i <= j; ++i) {
          emit(q_col(k) + i, q_col(k) + j, s * ((i == j ? kPostureWeight : 0.0) + tool_hessian(i, j)));
        }
      }
      for (int i = 0; i < kDof; ++i) emit(v_col(k) + i, v_col(k) + i, s * kVelocityWeight);
    }
    for (int k = 0; k < kHorizon; ++k) {
      for (int i = 0; i < kDof; ++i) emit(u_col(k) + i, u_col(k) + i, 2.0 * kTorqueWeight);
    }
  }

  /**
   * Constraint matrix: the measured state, the linearized dynamics between consecutive stages (semi-implicit Euler,
   * q' = q + h v + h^2 a, v' = v + h a) and the joint and torque bounds.
   */
  template <class Emit>
  void emit_constraints(Emit&& emit) const {
    const double h = kStage, h2 = kStage * kStage;
    for (int i = 0; i < kNx; ++i) emit(i, i, 1.0);
    for (int k = 0; k < kHorizon; ++k) {
      const int r = kNx * (k + 1);
      for (int i = 0; i < kNx; ++i) emit(r + i, kNx * (k + 1) + i, 1.0);
      for (int j = 0; j < kDof; ++j) {
        for (int i = 0; i < kDof; ++i) {
          const double eye = i == j ? 1.0 : 0.0;
          emit(r + i, q_col(k) + j, -(eye + h2 * dq_(i, j)));
          emit(r + kDof + i, q_col(k) + j, -h * dq_(i, j));
          emit(r + i, v_col(k) + j, -(h * eye + h2 * dv_(i, j)));
          emit(r + kDof + i, v_col(k) + j, -(eye + h * dv_(i, j)));
          emit(r + i, u_col(k) + j, -h2 * minv_(i, j));
          emit(r + kDof + i, u_col(k) + j, -h * minv_(i, j));
        }
      }
    }
    int r = kNx * (kHorizon + 1);
    for (int k = 1; k <= kHorizon; ++k) {
      for (int i = 0; i < kNx; ++i) emit(r++, kNx * k + i, 1.0);
    }
    for (int k = 0; k < kHorizon; ++k) {
      for (int i = 0; i < kDof; ++i) emit(r++, u_col(k) + i, 1.0);
    }
  }

  /// Linear cost term and the bounds that change every cycle (measured state, dynamics offset).
  void fill_vectors() {
    const Vec7 drift = a_bar_ - dq_ * q_bar_ - dv_ * v_bar_ - minv_ * u_bar_;
    const Vec3 tool_offset = tool_bar_ - jac_ * q_bar_;
    for (int i = 0; i < kDof; ++i) {
      lower_[i] = upper_[i] = q_bar_[i];
      lower_[kDof + i] = upper_[kDof + i] = v_bar_[i];
    }
    for (int k = 0; k < kHorizon; ++k) {
      const int r = kNx * (k + 1);
      for (int i = 0; i < kDof; ++i) {
        lower_[r + i] = upper_[r + i] = kStage * kStage * drift[i];
        lower_[r + kDof + i] = upper_[r + kDof + i] = kStage * drift[i];
      }
    }
    for (int k = 1; k <= kHorizon; ++k) {
      const RefSample& ref = ref_at(k * kStageTicks);
      const double s = 2.0 * (k == kHorizon ? kTerminalScale : 1.0);
      cost_.segment<kDof>(q_col(k)) =
          -s * (kPostureWeight * ref.q + kToolWeight * jac_.transpose() * (ref.tool - tool_offset));
      cost_.segment<kDof>(v_col(k)) = -s * kVelocityWeight * ref.v;
    }
    for (int k = 0; k < kHorizon; ++k) {
      cost_.segment<kDof>(u_col(k)) = -2.0 * kTorqueWeight * ref_at(k * kStageTicks).tau;
    }
  }

  pin::Model ctrl_model_, plant_model_;
  pin::Data ctrl_data_, plant_data_;
  pin::FrameIndex ctrl_tool_, plant_tool_;
  std::vector<RefSample> ref_;

  std::uint64_t tick_ = 0;
  Vec7 q_, v_, command_;
  double error_ = 0;

  Vec7 q_bar_, v_bar_, u_bar_, a_bar_;
  Mat7 dq_, dv_, minv_;
  Mat37 jac_;
  Vec3 tool_bar_;

  SparseMatrix P_, A_;
  std::vector<OSQPInt> p_slots_, a_slots_;
  std::vector<OSQPFloat> px_, ax_;
  Eigen::VectorXd cost_, lower_, upper_;
  OSQPSolver* solver_ = nullptr;
};

}  // namespace

std::unique_ptr<ControlLoop> ControlLoop::create(std::string& error) {
  try {
    auto loop = std::make_unique<MpcLoop>();
    if (!loop->setup(error)) return nullptr;
    return loop;
  } catch (const std::exception& e) {
    error = std::string("robot model setup failed: ") + e.what();
    return nullptr;
  }
}

}  // namespace cpu_robot_control
