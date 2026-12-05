#pragma once

#include <blitz_task.h>
#include <gpu_harness.h>

#include <blitz_task.hpp>
#include <cstdint>
#include <gpgpu/setup.hpp>
#include <optional>
#include <vector>

namespace gpu_fillrate {

/**
 * @class GpuFillrate
 * @brief Measures the pixel fill rate of the GPU's raster pipeline.
 *
 * Every frame clears a 3840x2160 RGBA8 render target and draws 16 full screen layers over it. Each layer samples a
 * small, cache resident texture, tints it and alpha blends into the target, so the frame is bound by how fast the
 * GPU shades, blends and writes pixels. Runs on Vulkan and Metal, the backends with a raster pipeline. Reported in
 * million pixels per second, higher is better.
 */
class CPP_TASK_DEMO_EXPORT GpuFillrate : public blitz::Task {
 public:
  GpuFillrate();
  ~GpuFillrate() override;

  [[nodiscard]] std::string_view info_json() const noexcept override;
  blitz::Result configure(const blitz::DataConfig& cfg) override;
  blitz::Result set_timeout(std::uint64_t timeout_ms) override;
  blitz::Result run(const blitz::Callbacks& cb) override;

  /**
   * @brief Runs each setup once and returns the results, best first.
   *
   * Only Vulkan and Metal setups can rasterize; the other backends come back as unsupported.
   *
   * @param setups candidate setups, typically from gpgpu::Runtime::query()
   * @return one result per distinct (device, backend) pair
   */
  [[nodiscard]] std::vector<bench::gpu::ProbeResult> probeSetups(const std::vector<gpgpu::Setup>& setups) const;

  /**
   * @brief Pins the setup run() measures. Mandatory before run().
   * @param setup a Vulkan or Metal setup present on this host
   * @return `BLITZ_OK` or `BLITZ_ERR_UNSUPPORTED` when the setup is not available
   */
  blitz::Result setSetup(const gpgpu::Setup& setup);

 private:
  std::uint64_t timeout_ms_;
  std::optional<gpgpu::Setup> setup_{};
};

}  // namespace gpu_fillrate

extern "C" {
/**
 * @brief Creates a gpu_fillrate task behind the C task interface.
 * @return new task, owned by the caller
 */
CPP_TASK_DEMO_EXPORT BlitzTask* gpu_fillrate_new(void);
}
