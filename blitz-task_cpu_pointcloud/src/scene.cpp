#include "scene.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace cpu_pointcloud {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kRoadAmplitude = 8.0;
constexpr double kRoadPeriod = 160.0;
constexpr double kLaneOffset = -1.75;
constexpr double kSensorHeight = 1.8;
constexpr double kMinRange = 1.0;
constexpr double kRangeNoise = 0.01;
constexpr double kBeamLow = -24.8 * kPi / 180.0;
constexpr double kBeamHigh = 2.0 * kPi / 180.0;
constexpr double kGroundHalfWidth = 40.0;
// Scenery extends past both ends of the route so scans near the ends still see a full street.
constexpr double kSceneryMargin = 70.0;

std::uint64_t splitmix(std::uint64_t x) {
  x += 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}

double unit(std::uint64_t h) { return double(h >> 11) * (1.0 / 9007199254740992.0); }

class Rng {
 public:
  explicit Rng(std::uint64_t seed) : state_(seed) {}
  double uniform(double lo, double hi) { return lo + (hi - lo) * unit(state_ = splitmix(state_)); }

 private:
  std::uint64_t state_;
};

double gaussian(std::uint64_t key) {
  const double u1 = std::max(unit(splitmix(key)), 1e-12);
  const double u2 = unit(splitmix(key ^ 0x5851f42d4c957f2dull));
  return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * kPi * u2);
}

Vec3 rotate_z(const Vec3& v, double c, double s) { return {c * v.x - s * v.y, s * v.x + c * v.y, v.z}; }

// Ray/primitive intersections for a unit direction. Return the hit distance or +inf.
double hit_box(const Primitive& p, const Vec3& o, const Vec3& d) {
  const double c = std::cos(p.yaw), s = std::sin(p.yaw);
  const Vec3 lo = rotate_z(o - p.center, c, -s);
  const Vec3 ld = rotate_z(d, c, -s);
  const double oc[3] = {lo.x, lo.y, lo.z}, dc[3] = {ld.x, ld.y, ld.z}, h[3] = {p.half.x, p.half.y, p.half.z};
  double t0 = 0.0, t1 = std::numeric_limits<double>::infinity();
  for (int a = 0; a < 3; ++a) {
    if (std::abs(dc[a]) < 1e-12) {
      if (oc[a] < -h[a] || oc[a] > h[a]) return std::numeric_limits<double>::infinity();
      continue;
    }
    double ta = (-h[a] - oc[a]) / dc[a], tb = (h[a] - oc[a]) / dc[a];
    if (ta > tb) std::swap(ta, tb);
    t0 = std::max(t0, ta);
    t1 = std::min(t1, tb);
    if (t0 > t1) return std::numeric_limits<double>::infinity();
  }
  return t0 > 0.0 ? t0 : std::numeric_limits<double>::infinity();
}

double hit_cylinder(const Primitive& p, const Vec3& o, const Vec3& d) {
  const double r = p.half.x, zlo = p.center.z - p.half.z, zhi = p.center.z + p.half.z;
  const double ox = o.x - p.center.x, oy = o.y - p.center.y;
  double best = std::numeric_limits<double>::infinity();
  const double a = d.x * d.x + d.y * d.y;
  if (a > 1e-12) {
    const double b = ox * d.x + oy * d.y;
    const double c = ox * ox + oy * oy - r * r;
    const double disc = b * b - a * c;
    if (disc >= 0.0) {
      const double t = (-b - std::sqrt(disc)) / a;
      const double z = o.z + t * d.z;
      if (t > 0.0 && z >= zlo && z <= zhi) best = t;
    }
  }
  if (std::abs(d.z) > 1e-12) {
    const double t = (zhi - o.z) / d.z;
    const double x = ox + t * d.x, y = oy + t * d.y;
    if (t > 0.0 && t < best && x * x + y * y <= r * r) best = t;
  }
  return best;
}

double hit_sphere(const Primitive& p, const Vec3& o, const Vec3& d) {
  const Vec3 oc = o - p.center;
  const double b = dot(oc, d);
  const double c = dot(oc, oc) - p.half.x * p.half.x;
  const double disc = b * b - c;
  if (disc < 0.0) return std::numeric_limits<double>::infinity();
  const double t = -b - std::sqrt(disc);
  return t > 0.0 ? t : std::numeric_limits<double>::infinity();
}

}  // namespace

Scene::Scene() { generate(); }

double Scene::road_y(double x) const { return kRoadAmplitude * std::sin(2.0 * kPi * x / kRoadPeriod); }

double Scene::road_heading(double x) const {
  return std::atan(kRoadAmplitude * 2.0 * kPi / kRoadPeriod * std::cos(2.0 * kPi * x / kRoadPeriod));
}

Pose Scene::sensor_pose(double s) const {
  const double yaw = road_heading(s);
  const double roll = 0.6 * kPi / 180.0 * std::sin(s / 7.0);
  const double pitch = 0.8 * kPi / 180.0 * std::sin(s / 11.0);
  Pose pose;
  pose.r = rotation_rpy(roll, pitch, yaw);
  pose.t = {s - kLaneOffset * std::sin(yaw), road_y(s) + kLaneOffset * std::cos(yaw), kSensorHeight};
  return pose;
}

void Scene::generate() {
  Rng rng(0x706f696e74636c64ull);
  auto beside = [this](double s, double offset, double z) {
    const double yaw = road_heading(s);
    return Vec3{s - offset * std::sin(yaw), road_y(s) + offset * std::cos(yaw), z};
  };
  auto add = [this](Primitive::Kind kind, const Vec3& c, double yaw, const Vec3& half) {
    Primitive p{kind, c, yaw, half, 0.0};
    p.bound = kind == Primitive::Kind::Box ? norm(half)
                                           : (kind == Primitive::Kind::Cylinder ? std::hypot(half.x, half.z) : half.x);
    prims_.push_back(p);
  };

  for (const double side : {-1.0, 1.0}) {
    for (double s = -kSceneryMargin + rng.uniform(0.0, 10.0); s < kRouteLength + kSceneryMargin;) {
      const double width = rng.uniform(8.0, 24.0), depth = rng.uniform(8.0, 18.0);
      const double height = rng.uniform(5.0, 24.0), setback = rng.uniform(11.0, 14.0);
      const double sc = s + 0.5 * width;
      add(Primitive::Kind::Box, beside(sc, side * (setback + 0.5 * depth), 0.5 * height), road_heading(sc),
          {0.5 * width, 0.5 * depth, 0.5 * height});
      s += width + rng.uniform(1.0, 7.0);
    }
    for (double s = -kSceneryMargin + rng.uniform(0.0, 12.0); s < kRouteLength + kSceneryMargin;
         s += rng.uniform(22.0, 28.0)) {
      add(Primitive::Kind::Cylinder, beside(s, side * 7.0, 4.0), 0.0, {0.15, 0.0, 4.0});
    }
    for (double s = -kSceneryMargin + rng.uniform(0.0, 8.0); s < kRouteLength + kSceneryMargin;
         s += rng.uniform(12.0, 20.0)) {
      const double offset = side * rng.uniform(8.0, 9.0), crown = rng.uniform(1.4, 2.2);
      add(Primitive::Kind::Cylinder, beside(s, offset, 1.6), 0.0, {0.25, 0.0, 1.6});
      add(Primitive::Kind::Sphere, beside(s, offset, 3.0 + 0.8 * crown), 0.0, {crown, 0.0, 0.0});
    }
    for (double s = -kSceneryMargin + rng.uniform(0.0, 6.0); s < kRouteLength + kSceneryMargin;
         s += rng.uniform(6.0, 14.0)) {
      if (rng.uniform(0.0, 1.0) < 0.4) continue;
      add(Primitive::Kind::Box, beside(s, side * 4.6, 0.75), road_heading(s) + rng.uniform(-0.05, 0.05),
          {2.2, 0.9, 0.75});
    }
  }
}

void Scene::scan(const Pose& pose, std::uint64_t scan_id, std::vector<Vec3f>& out) const {
  out.clear();
  const Vec3 o = pose.t;

  std::vector<const Primitive*> near;
  for (const Primitive& p : prims_) {
    if (std::hypot(p.center.x - o.x, p.center.y - o.y) - p.bound < kMaxRange) near.push_back(&p);
  }

  for (int beam = 0; beam < kBeams; ++beam) {
    const double el = kBeamLow + (kBeamHigh - kBeamLow) * beam / (kBeams - 1);
    const double ce = std::cos(el), se = std::sin(el);
    for (int az = 0; az < kAzimuthSteps; ++az) {
      const double a = 2.0 * kPi * az / kAzimuthSteps;
      const Vec3 ds{ce * std::cos(a), ce * std::sin(a), se};
      const Vec3 d = pose.r * ds;

      double best = d.z < 0.0 ? -o.z / d.z : std::numeric_limits<double>::infinity();
      for (const Primitive* p : near) {
        const Vec3 oc = p->center - o;
        const double tca = dot(oc, d);
        if (tca + p->bound < 0.0 || tca - p->bound > best) continue;
        if (dot(oc, oc) - tca * tca > p->bound * p->bound) continue;
        double t;
        switch (p->kind) {
          case Primitive::Kind::Box:
            t = hit_box(*p, o, d);
            break;
          case Primitive::Kind::Cylinder:
            t = hit_cylinder(*p, o, d);
            break;
          default:
            t = hit_sphere(*p, o, d);
            break;
        }
        best = std::min(best, t);
      }
      if (best < kMinRange || best > kMaxRange) continue;

      const std::uint64_t key = (scan_id << 32) | (std::uint64_t(beam) << 16) | std::uint64_t(az);
      out.push_back(to_f((best + kRangeNoise * gaussian(key)) * ds));
    }
  }
}

void Scene::sample_map(double h, std::vector<Vec3f>& points, std::vector<Vec3f>& normals) const {
  points.clear();
  normals.clear();
  std::uint64_t counter = 0x6d6170ull;
  auto jitter = [&counter] { return unit(splitmix(++counter)); };
  auto emit = [&](const Vec3& p, const Vec3& n) {
    points.push_back(to_f(p));
    normals.push_back(to_f(n));
  };
  auto cells = [h](double len) { return std::max(1, int(std::lround(len / h))); };

  // Ground strip along the road.
  const double x0 = -kSceneryMargin, x1 = kRouteLength + kSceneryMargin;
  const int nx = cells(x1 - x0), ny = cells(2.0 * kGroundHalfWidth);
  for (int i = 0; i < nx; ++i) {
    for (int j = 0; j < ny; ++j) {
      const double x = x0 + (x1 - x0) * (i + jitter()) / nx;
      const double y = road_y(x) - kGroundHalfWidth + 2.0 * kGroundHalfWidth * (j + jitter()) / ny;
      emit({x, y, 0.0}, {0.0, 0.0, 1.0});
    }
  }

  for (const Primitive& p : prims_) {
    switch (p.kind) {
      case Primitive::Kind::Box: {
        const double c = std::cos(p.yaw), s = std::sin(p.yaw);
        // Four walls and the roof. Each face: normal axis, the two in-plane axes, local half extents.
        const double hx = p.half.x, hy = p.half.y, hz = p.half.z;
        struct Face {
          Vec3 n, u, v;
          double hu, hv, off;
        };
        const Face faces[] = {
            {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, hy, hz, hx}, {{-1, 0, 0}, {0, 1, 0}, {0, 0, 1}, hy, hz, hx},
            {{0, 1, 0}, {1, 0, 0}, {0, 0, 1}, hx, hz, hy}, {{0, -1, 0}, {1, 0, 0}, {0, 0, 1}, hx, hz, hy},
            {{0, 0, 1}, {1, 0, 0}, {0, 1, 0}, hx, hy, hz},
        };
        for (const Face& f : faces) {
          const int nu = cells(2.0 * f.hu), nv = cells(2.0 * f.hv);
          for (int i = 0; i < nu; ++i) {
            for (int j = 0; j < nv; ++j) {
              const double u = -f.hu + 2.0 * f.hu * (i + jitter()) / nu;
              const double v = -f.hv + 2.0 * f.hv * (j + jitter()) / nv;
              const Vec3 local = f.off * f.n + u * f.u + v * f.v;
              emit(p.center + rotate_z(local, c, s), rotate_z(f.n, c, s));
            }
          }
        }
        break;
      }
      case Primitive::Kind::Cylinder: {
        const double r = p.half.x;
        const int nu = std::max(8, cells(2.0 * kPi * r)), nv = cells(2.0 * p.half.z);
        for (int i = 0; i < nu; ++i) {
          for (int j = 0; j < nv; ++j) {
            const double a = 2.0 * kPi * (i + jitter()) / nu;
            const double z = p.center.z - p.half.z + 2.0 * p.half.z * (j + jitter()) / nv;
            const Vec3 n{std::cos(a), std::sin(a), 0.0};
            emit({p.center.x + r * n.x, p.center.y + r * n.y, z}, n);
          }
        }
        break;
      }
      case Primitive::Kind::Sphere: {
        const double r = p.half.x;
        const int n = std::max(16, int(4.0 * kPi * r * r / (h * h)));
        const double golden = kPi * (3.0 - std::sqrt(5.0));
        for (int i = 0; i < n; ++i) {
          const double z = 1.0 - 2.0 * (i + 0.5) / n;
          const double rad = std::sqrt(1.0 - z * z);
          const Vec3 dir{rad * std::cos(golden * i), rad * std::sin(golden * i), z};
          emit(p.center + r * dir, dir);
        }
        break;
      }
    }
  }
}

}  // namespace cpu_pointcloud
