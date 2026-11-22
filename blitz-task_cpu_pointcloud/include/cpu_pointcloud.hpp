#pragma once

#include <blitz_task.h>

#include <blitz_task.hpp>
#include <cstdint>

namespace cpu_pointcloud {

/**
 * @class CpuPointcloud
 * @brief Lidar localisation front end on all cores.
 *
 * Simulates a sequence of 128 beam lidar scans of a procedural street scene and aligns every scan against a surface
 * sampled map of that scene: voxel grid downsampling, normal estimation from k nearest neighbours and point-to-plane
 * ICP over a k-d tree. Each thread aligns whole scans. Reported in scans aligned per second.
 */
class CPP_TASK_DEMO_EXPORT CpuPointcloud : public blitz::Task {
 public:
  CpuPointcloud();
  ~CpuPointcloud() override;

  [[nodiscard]] std::string_view info_json() const noexcept override;
  blitz::Result configure(const blitz::DataConfig& cfg) override;
  blitz::Result set_timeout(std::uint64_t timeout_ms) override;
  blitz::Result run(const blitz::Callbacks& cb) override;

 private:
  std::uint64_t timeout_ms_;
  std::uint64_t iterations_{0};
};

}  // namespace cpu_pointcloud

extern "C" {
/**
 * @brief Creates a cpu_pointcloud task behind the C task interface.
 * @return new task, owned by the caller
 */
CPP_TASK_DEMO_EXPORT BlitzTask* cpu_pointcloud_new(void);
}
