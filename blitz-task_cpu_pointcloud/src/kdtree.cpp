#include "kdtree.hpp"

#include <algorithm>
#include <limits>
#include <thread>

namespace cpu_pointcloud {

namespace {

float coord(const Vec3f& p, std::uint32_t axis) { return axis == 0 ? p.x : (axis == 1 ? p.y : p.z); }

std::uint32_t node_count(std::uint32_t n, std::uint32_t leaf) {
  if (n <= leaf) return 1;
  return 1 + node_count(n / 2, leaf) + node_count(n - n / 2, leaf);
}

struct Candidate {
  float d2;
  std::uint32_t slot;
};

}  // namespace

void KdTree::build(const Vec3f* points, std::size_t n, int parallel_depth) {
  src_ = points;
  index_.resize(n);
  for (std::size_t i = 0; i < n; ++i) index_[i] = static_cast<std::uint32_t>(i);
  nodes_.resize(n ? node_count(static_cast<std::uint32_t>(n), kLeafSize) : 0);
  if (n) build_range(0, 0, static_cast<std::uint32_t>(n), parallel_depth);
  points_.resize(n);
  for (std::size_t i = 0; i < n; ++i) points_[i] = points[index_[i]];
  src_ = nullptr;
}

void KdTree::build_range(std::uint32_t node, std::uint32_t begin, std::uint32_t end, int parallel_depth) {
  Node& nd = nodes_[node];
  const std::uint32_t n = end - begin;
  if (n <= kLeafSize) {
    nd = {0.0f, begin, n, 0};
    return;
  }

  float lo[3] = {std::numeric_limits<float>::max(), std::numeric_limits<float>::max(),
                 std::numeric_limits<float>::max()};
  float hi[3] = {std::numeric_limits<float>::lowest(), std::numeric_limits<float>::lowest(),
                 std::numeric_limits<float>::lowest()};
  for (std::uint32_t i = begin; i < end; ++i) {
    const Vec3f& p = src_[index_[i]];
    lo[0] = std::min(lo[0], p.x), hi[0] = std::max(hi[0], p.x);
    lo[1] = std::min(lo[1], p.y), hi[1] = std::max(hi[1], p.y);
    lo[2] = std::min(lo[2], p.z), hi[2] = std::max(hi[2], p.z);
  }
  std::uint32_t axis = 0;
  for (std::uint32_t a = 1; a < 3; ++a)
    if (hi[a] - lo[a] > hi[axis] - lo[axis]) axis = a;

  const std::uint32_t mid = begin + n / 2;
  const Vec3f* src = src_;
  std::nth_element(index_.begin() + begin, index_.begin() + mid, index_.begin() + end,
                   [src, axis](std::uint32_t a, std::uint32_t b) { return coord(src[a], axis) < coord(src[b], axis); });

  const std::uint32_t left = node + 1;
  const std::uint32_t right = left + node_count(n / 2, kLeafSize);
  nd = {coord(src_[index_[mid]], axis), right, 0, axis};

  if (parallel_depth > 0) {
    std::thread worker([&] { build_range(right, mid, end, parallel_depth - 1); });
    build_range(left, begin, mid, parallel_depth - 1);
    worker.join();
  } else {
    build_range(left, begin, mid, 0);
    build_range(right, mid, end, 0);
  }
}

int KdTree::knn(const Vec3f& q, int k, std::uint32_t* slots, float* dist2) const {
  if (nodes_.empty() || k <= 0) return 0;
  k = std::min(k, kMaxK);

  Candidate best[kMaxK];
  int found = 0;
  float worst = std::numeric_limits<float>::max();

  struct Entry {
    std::uint32_t node;
    float bound;
  };
  Entry stack[64];
  int top = 0;
  stack[top++] = {0, 0.0f};

  while (top > 0) {
    const Entry e = stack[--top];
    if (e.bound >= worst) continue;
    std::uint32_t node = e.node;
    for (;;) {
      const Node& nd = nodes_[node];
      if (nd.count) {
        for (std::uint32_t s = nd.first; s < nd.first + nd.count; ++s) {
          const Vec3f& p = points_[s];
          const float dx = p.x - q.x, dy = p.y - q.y, dz = p.z - q.z;
          const float d2 = dx * dx + dy * dy + dz * dz;
          if (d2 >= worst) continue;
          int pos = found < k ? found++ : k - 1;
          while (pos > 0 && best[pos - 1].d2 > d2) {
            best[pos] = best[pos - 1];
            --pos;
          }
          best[pos] = {d2, s};
          if (found == k) worst = best[k - 1].d2;
        }
        break;
      }
      const float diff = coord(q, nd.axis) - nd.split;
      const std::uint32_t near_child = diff < 0.0f ? node + 1 : nd.first;
      const std::uint32_t far_child = diff < 0.0f ? nd.first : node + 1;
      const float bound = diff * diff;
      if (bound < worst) stack[top++] = {far_child, bound};
      node = near_child;
    }
  }

  for (int i = 0; i < found; ++i) {
    slots[i] = best[i].slot;
    dist2[i] = best[i].d2;
  }
  return found;
}

std::int64_t KdTree::nearest(const Vec3f& q, float max_dist2, float* dist2) const {
  if (nodes_.empty()) return -1;
  std::int64_t best_slot = -1;
  float worst = max_dist2;

  struct Entry {
    std::uint32_t node;
    float bound;
  };
  Entry stack[64];
  int top = 0;
  stack[top++] = {0, 0.0f};

  while (top > 0) {
    const Entry e = stack[--top];
    if (e.bound >= worst) continue;
    std::uint32_t node = e.node;
    for (;;) {
      const Node& nd = nodes_[node];
      if (nd.count) {
        for (std::uint32_t s = nd.first; s < nd.first + nd.count; ++s) {
          const Vec3f& p = points_[s];
          const float dx = p.x - q.x, dy = p.y - q.y, dz = p.z - q.z;
          const float d2 = dx * dx + dy * dy + dz * dz;
          if (d2 < worst) {
            worst = d2;
            best_slot = s;
          }
        }
        break;
      }
      const float diff = coord(q, nd.axis) - nd.split;
      const std::uint32_t near_child = diff < 0.0f ? node + 1 : nd.first;
      const std::uint32_t far_child = diff < 0.0f ? nd.first : node + 1;
      const float bound = diff * diff;
      if (bound < worst) stack[top++] = {far_child, bound};
      node = near_child;
    }
  }
  if (best_slot >= 0 && dist2) *dist2 = worst;
  return best_slot;
}

std::size_t KdTree::memory_bytes() const {
  return nodes_.size() * sizeof(Node) + points_.size() * sizeof(Vec3f) + index_.size() * sizeof(std::uint32_t);
}

}  // namespace cpu_pointcloud
