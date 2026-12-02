#include "slam_map.hpp"

#include <ceres/rotation.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace cpu_slam_ba {

namespace {

constexpr double kPi = 3.14159265358979323846;

// The corridor loops around a rectangular building core (half extents in metres). The rig walks its centre line.
constexpr double kCoreX = 17.0;
constexpr double kCoreY = 9.0;
constexpr double kCorridor = 6.0;
constexpr double kCeiling = 3.0;

constexpr std::uint32_t kLaps = 2;
constexpr std::uint32_t kKeyframesPerLap = 160;
constexpr std::uint32_t kLandmarks = 40000;
// Landmarks per square metre on the floor and ceiling relative to the walls, which carry more texture.
constexpr double kFloorDensity = 0.25;

constexpr StereoCamera kCamera{460.0, 460.0, 376.0, 240.0, 0.2, 752, 480};

constexpr double kMinDepth = 0.4;
constexpr double kMaxDepth = 10.0;
// Features are not matched on surfaces seen at more than ~75 degrees from their normal.
constexpr double kMinViewCos = 0.25;
constexpr double kDetectRate = 0.6;
constexpr double kPixelSigma = 1.0;
constexpr double kOutlierRate = 0.02;
constexpr std::uint32_t kMinKeyframes = 3;
// Distance in pixels of a wrong match from the true projection.
constexpr double kMismatchMin = 8.0;
constexpr double kMismatchMax = 40.0;
// Remaining image space error of a landmark after local bundle adjustment.
constexpr double kRefinedSigma = 0.3;

constexpr std::uint64_t kSeed = 0x5eedb1a20f5a1a3bULL;

struct Vec3 {
  double x, y, z;
};
Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec3 operator*(double s, Vec3 a) { return {s * a.x, s * a.y, s * a.z}; }
double dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec3 cross(Vec3 a, Vec3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
Vec3 normalized(Vec3 a) { return (1.0 / std::sqrt(dot(a, a))) * a; }

/// splitmix64 with its own uniform and normal sampling, so the map does not depend on the standard library.
class Rng {
 public:
  explicit Rng(std::uint64_t seed) : s_(seed) {}
  std::uint64_t next() {
    std::uint64_t z = (s_ += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  double uniform() { return double(next() >> 11) * 0x1.0p-53; }
  double uniform(double a, double b) { return a + (b - a) * uniform(); }
  double normal() {
    const double u1 = 1.0 - uniform();
    const double u2 = uniform();
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * kPi * u2);
  }

 private:
  std::uint64_t s_;
};

/// A point on the closed curve at distance r around the core, with its unit tangent and outward normal (z = 0).
struct RingPoint {
  Vec3 pos, tangent, outward;
};

double ring_length(double r) { return 4.0 * (kCoreX + kCoreY) + 2.0 * kPi * r; }

// Counter-clockwise: four straight sides, each followed by a quarter circle around a core corner.
RingPoint ring(double s, double r) {
  static constexpr double kCorners[4][2] = {{kCoreX, -kCoreY}, {kCoreX, kCoreY}, {-kCoreX, kCoreY}, {-kCoreX, -kCoreY}};
  s = std::fmod(s, ring_length(r));
  if (s < 0) s += ring_length(r);
  for (int k = 0; k < 4; ++k) {
    const double normal_angle = -0.5 * kPi + 0.5 * kPi * k;
    const Vec3 n{std::cos(normal_angle), std::sin(normal_angle), 0.0};
    const Vec3 t{-n.y, n.x, 0.0};
    const double side = (k % 2 == 0) ? 2.0 * kCoreX : 2.0 * kCoreY;
    if (s <= side) {
      const double* c = kCorners[(k + 3) % 4];
      return {Vec3{c[0], c[1], 0.0} + r * n + s * t, t, n};
    }
    s -= side;
    const double arc = 0.5 * kPi * r;
    if (s <= arc || k == 3) {
      const double phi = normal_angle + (r > 0.0 ? std::min(s, arc) / r : 0.0);
      const Vec3 o{std::cos(phi), std::sin(phi), 0.0};
      return {Vec3{kCorners[k][0], kCorners[k][1], 0.0} + r * o, Vec3{-o.y, o.x, 0.0}, o};
    }
    s -= arc;
  }
  return {};
}

/// Whether the line of sight between two points (in the floor plan) passes through the building core.
bool core_blocks(Vec3 a, Vec3 b) {
  constexpr double kEps = 0.01;
  const double lo[2] = {-kCoreX + kEps, -kCoreY + kEps};
  const double hi[2] = {kCoreX - kEps, kCoreY - kEps};
  const double p[2] = {a.x, a.y};
  const double d[2] = {b.x - a.x, b.y - a.y};
  double t0 = 0.0, t1 = 1.0;
  for (int i = 0; i < 2; ++i) {
    if (std::abs(d[i]) < 1e-12) {
      if (p[i] < lo[i] || p[i] > hi[i]) return false;
      continue;
    }
    double ta = (lo[i] - p[i]) / d[i];
    double tb = (hi[i] - p[i]) / d[i];
    if (ta > tb) std::swap(ta, tb);
    t0 = std::max(t0, ta);
    t1 = std::min(t1, tb);
    if (t0 > t1) return false;
  }
  return true;
}

struct Frame {
  Vec3 center;
  Vec3 rows[3];  ///< world to camera rotation: camera x (right), y (down), z (forward) in world coordinates
};

Frame make_frame(Vec3 center, double yaw, double pitch, double roll) {
  const Vec3 f{std::cos(yaw) * std::cos(pitch), std::sin(yaw) * std::cos(pitch), std::sin(pitch)};
  const Vec3 right = normalized(cross(f, Vec3{0.0, 0.0, 1.0}));
  const Vec3 down = cross(f, right);
  const double c = std::cos(roll), s = std::sin(roll);
  return {center, {c * right + s * down, c * down - s * right, f}};
}

Pose to_pose(const Frame& fr) {
  const double m[9] = {fr.rows[0].x, fr.rows[0].y, fr.rows[0].z, fr.rows[1].x, fr.rows[1].y,
                       fr.rows[1].z, fr.rows[2].x, fr.rows[2].y, fr.rows[2].z};
  Pose pose{};
  ceres::RotationMatrixToAngleAxis(ceres::RowMajorAdapter3x3(m), pose.data());
  for (int i = 0; i < 3; ++i) pose[3 + i] = -dot(fr.rows[i], fr.center);
  return pose;
}

Vec3 to_camera(const Frame& fr, Vec3 p) {
  const Vec3 d = p - fr.center;
  return {dot(fr.rows[0], d), dot(fr.rows[1], d), dot(fr.rows[2], d)};
}

Vec3 to_world(const Frame& fr, Vec3 pc) {
  return fr.center + pc.x * fr.rows[0] + pc.y * fr.rows[1] + pc.z * fr.rows[2];
}

/// Smooth error of a tracking estimate along the travelled distance, a sum of slow sinusoids with random phases.
class Drift {
 public:
  explicit Drift(Rng& rng) {
    for (auto& p : phase_) p = rng.uniform(0.0, 2.0 * kPi);
  }
  double operator()(int channel, double distance, double amplitude) const {
    static constexpr double kWavelengths[3] = {41.0, 93.0, 177.0};
    double v = 0.0;
    for (int j = 0; j < 3; ++j) v += std::sin(2.0 * kPi * distance / kWavelengths[j] + phase_[channel * 3 + j]);
    return amplitude * v / 3.0;
  }

 private:
  double phase_[6 * 3];
};

}  // namespace

bool project(const StereoCamera& cam, const Pose& pose, const Point& p, int camera, double& u, double& v) {
  double pc[3];
  ceres::AngleAxisRotatePoint(pose.data(), p.data(), pc);
  pc[0] += pose[3] - (camera == 1 ? cam.baseline : 0.0);
  pc[1] += pose[4];
  pc[2] += pose[5];
  if (pc[2] <= 0.0) return false;
  u = cam.fx * pc[0] / pc[2] + cam.cx;
  v = cam.fy * pc[1] / pc[2] + cam.cy;
  return true;
}

SlamMap generate_map() {
  Rng rng(kSeed);
  SlamMap map;
  map.camera = kCamera;

  // Keyframes: the rig follows the corridor centre line with a sway, bob and head motion, keeping to the inner
  // side on the first lap and to the outer side on the second.
  const double centre_r = 0.5 * kCorridor;
  const double lap_length = ring_length(centre_r);
  Drift drift(rng);
  std::vector<Frame> frames_true, frames_init;
  for (std::uint32_t lap = 0; lap < kLaps; ++lap) {
    const double side = lap == 0 ? -0.5 : 0.5;
    for (std::uint32_t i = 0; i < kKeyframesPerLap; ++i) {
      const double s = lap_length * double(i) / kKeyframesPerLap;
      const double travelled = lap * lap_length + s;
      const RingPoint rp = ring(s, centre_r);
      const double sway = side + 0.3 * std::sin(2.0 * kPi * s / 9.0 + lap);
      const Vec3 c = rp.pos + sway * rp.outward + Vec3{0.0, 0.0, 1.4 + 0.08 * std::sin(2.0 * kPi * s / 5.3 + lap)};
      const double yaw = std::atan2(rp.tangent.y, rp.tangent.x) + 0.1 * std::sin(2.0 * kPi * s / 13.0 + 1.3 * lap);
      const double pitch = 0.05 * std::sin(2.0 * kPi * s / 7.1);
      const double roll = 0.025 * std::sin(2.0 * kPi * s / 4.3 + lap);
      frames_true.push_back(make_frame(c, yaw, pitch, roll));

      constexpr double kDeg = kPi / 180.0;
      const Vec3 dc{drift(0, travelled, 0.06) + 0.01 * rng.normal(), drift(1, travelled, 0.06) + 0.01 * rng.normal(),
                    drift(2, travelled, 0.03) + 0.01 * rng.normal()};
      const double dyaw = drift(3, travelled, 0.3 * kDeg) + 0.05 * kDeg * rng.normal();
      const double dpitch = drift(4, travelled, 0.15 * kDeg) + 0.05 * kDeg * rng.normal();
      const double droll = drift(5, travelled, 0.15 * kDeg) + 0.05 * kDeg * rng.normal();
      frames_init.push_back(make_frame(c + dc, yaw + dyaw, pitch + dpitch, roll + droll));
    }
  }
  // The first keyframe anchors the map and is held fixed by the solver.
  frames_init[0] = frames_true[0];
  for (std::size_t k = 0; k < frames_true.size(); ++k) {
    map.poses_true.push_back(to_pose(frames_true[k]));
    map.poses_init.push_back(to_pose(frames_init[k]));
  }

  // Landmarks, spread by area over the inner and outer walls and (thinner) over the floor and ceiling.
  const double outer_r = kCorridor;
  const double inner_wall = ring_length(0.0) * kCeiling;
  const double outer_wall = ring_length(outer_r) * kCeiling;
  const double floor_area = 0.5 * (ring_length(0.0) + ring_length(outer_r)) * kCorridor;
  const double weights[3] = {inner_wall, outer_wall, 2.0 * kFloorDensity * floor_area};
  const double total = weights[0] + weights[1] + weights[2];

  struct Landmark {
    Vec3 p, n;
  };
  std::vector<Landmark> landmarks;
  landmarks.reserve(kLandmarks);
  while (landmarks.size() < kLandmarks) {
    const double pick = rng.uniform(0.0, total);
    if (pick < weights[0] + weights[1]) {
      const bool inner = pick < weights[0];
      const double r = inner ? 0.0 : outer_r;
      const RingPoint rp = ring(rng.uniform(0.0, ring_length(r)), r);
      const Vec3 n = inner ? rp.outward : -1.0 * rp.outward;
      landmarks.push_back({rp.pos + Vec3{0.0, 0.0, rng.uniform(0.05, kCeiling - 0.05)}, n});
    } else {
      // Uniform over the corridor's floor plan: rings further out are longer.
      const double r = rng.uniform(0.0, outer_r);
      if (rng.uniform() * ring_length(outer_r) > ring_length(r)) continue;
      const RingPoint rp = ring(rng.uniform(0.0, ring_length(r)), r);
      const bool ceiling = rng.uniform() < 0.5;
      landmarks.push_back({rp.pos + Vec3{0.0, 0.0, ceiling ? kCeiling : 0.0}, Vec3{0.0, 0.0, ceiling ? -1.0 : 1.0}});
    }
  }

  // Observations: every keyframe that sees a landmark in both images matches it with kDetectRate, and a share of the
  // matches are wrong. Like a SLAM front end, the map culls landmarks with fewer than kMinKeyframes correct matches.
  const StereoCamera& cam = map.camera;
  auto in_image = [&](double u, double v) { return u >= 0.0 && u < cam.width && v >= 0.0 && v < cam.height; };
  std::vector<Observation> obs;
  for (const Landmark& lm : landmarks) {
    obs.clear();
    std::uint32_t inlier_keyframes = 0;
    const auto j = static_cast<std::uint32_t>(map.points_true.size());
    for (std::uint32_t k = 0; k < frames_true.size(); ++k) {
      const Frame& fr = frames_true[k];
      const Vec3 pc = to_camera(fr, lm.p);
      if (pc.z < kMinDepth || pc.z > kMaxDepth) continue;
      const double ul = cam.fx * pc.x / pc.z + cam.cx;
      const double ur = cam.fx * (pc.x - cam.baseline) / pc.z + cam.cx;
      const double v = cam.fy * pc.y / pc.z + cam.cy;
      if (!in_image(ul, v) || !in_image(ur, v)) continue;
      const Vec3 to_cam = fr.center - lm.p;
      if (dot(lm.n, to_cam) < kMinViewCos * std::sqrt(dot(to_cam, to_cam))) continue;
      if (core_blocks(fr.center, lm.p)) continue;
      if (rng.uniform() >= kDetectRate) continue;

      // New landmarks are verified over kMinKeyframes correct matches before wrong ones can join them.
      if (inlier_keyframes >= kMinKeyframes && rng.uniform() < kOutlierRate) {
        // A wrong match: some other feature inside the projection search window, with its own disparity.
        const double r = rng.uniform(kMismatchMin, kMismatchMax), a = rng.uniform(0.0, 2.0 * kPi);
        const double du = r * std::cos(a), dv = r * std::sin(a), dd = rng.uniform(-6.0, 6.0);
        obs.push_back({k, j, 0, true, ul + du, v + dv});
        obs.push_back({k, j, 1, true, ur + du + dd, v + dv});
      } else {
        ++inlier_keyframes;
        obs.push_back({k, j, 0, false, ul + kPixelSigma * rng.normal(), v + kPixelSigma * rng.normal()});
        obs.push_back({k, j, 1, false, ur + kPixelSigma * rng.normal(), v + kPixelSigma * rng.normal()});
      }
    }
    if (inlier_keyframes < kMinKeyframes) continue;

    // Initial position: where local bundle adjustment left the landmark relative to its first keyframe (stereo
    // triangulation refined over a few frames), placed with that keyframe's tracked pose.
    const Frame& first = frames_true[obs[0].keyframe];
    const Vec3 pc = to_camera(first, lm.p);
    const double disparity = cam.fx * cam.baseline / pc.z + kRefinedSigma * rng.normal();
    const double z = cam.fx * cam.baseline / std::max(disparity, 1.0);
    const double u = cam.fx * pc.x / pc.z + kRefinedSigma * rng.normal();
    const double v = cam.fy * pc.y / pc.z + kRefinedSigma * rng.normal();
    const Vec3 pw = to_world(frames_init[obs[0].keyframe], Vec3{u * z / cam.fx, v * z / cam.fy, z});

    map.points_true.push_back({lm.p.x, lm.p.y, lm.p.z});
    map.points_init.push_back({pw.x, pw.y, pw.z});
    map.observations.insert(map.observations.end(), obs.begin(), obs.end());
  }
  return map;
}

}  // namespace cpu_slam_ba
