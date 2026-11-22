#pragma once

#include <blitz_task.h>
#include <gpu_harness.h>

#include <blitz_task.hpp>
#include <cstdint>
#include <functional>
#include <gpgpu/setup.hpp>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace gpu_image_filters {

class FilterContext;
struct PhotoSet;

/** @brief One filtered photo during the run, see GpuImageFilters::setPreview(). */
struct PreviewFrame {
  int width;
  int height;
  const std::uint8_t* rgba;    ///< width * height * 4 bytes, filtered sRGB, valid only during the callback
  const std::uint8_t* source;  ///< the unfiltered photo in the same layout, valid only during the callback
  const char* name;            ///< file name of the photo
  std::uint64_t images_done;   ///< photos filtered since the measurement started
  double elapsed_s;            ///< time since the measurement started
};

/**
 * @class GpuImageFilters
 * @brief Photo filter chain on the GPU, including the transfers to and from the device.
 *
 * Every bundled photo is uploaded as 8 bit RGBA, decoded to linear fp16, denoised with a bilateral filter, blurred
 * with a separable Gaussian, sharpened by unsharp masking against the blurred copy, tone mapped, encoded back to
 * 8 bit sRGB and downloaded. Reported in filtered images per minute, higher is better.
 */
class CPP_TASK_DEMO_EXPORT GpuImageFilters : public blitz::Task {
 public:
  GpuImageFilters();
  ~GpuImageFilters() override;

  [[nodiscard]] std::string_view info_json() const noexcept override;
  blitz::Result configure(const blitz::DataConfig& cfg) override;
  blitz::Result set_timeout(std::uint64_t timeout_ms) override;
  blitz::Result run(const blitz::Callbacks& cb) override;

  /**
   * @brief Runs each setup once on a single photo and returns the results as sorted list.
   *
   * @param setups candidate setups
   * @return probe results, best first
   */
  [[nodiscard]] std::vector<bench::gpu::ProbeResult> probeSetups(const std::vector<gpgpu::Setup>& setups) const;

  /**
   * @brief Pin a setup so `run()` only runs for the provided setup.
   *
   * It is mandatory to explicitly provide a setup here.
   *
   * @param setup setup to benchmark
   * @return BLITZ_OK if the setup is available on this host
   */
  blitz::Result setSetup(const gpgpu::Setup& setup);

  /**
   * @brief Enables previews of the filtered photos during run(), for a GUI that shows the work being done.
   *
   * The callback runs on the thread that called run(), between two photos, with the photo that was filtered last,
   * and once more before on_complete. Its duration is taken out of the measurement, but copying a 20 megapixel frame
   * every few milliseconds still costs the host memory bandwidth; the metric reports `preview: on`.
   *
   * @param callback receives each preview, an empty function disables previews
   * @param interval_ms minimum time between two previews
   */
  void setPreview(std::function<void(const PreviewFrame&)> callback, std::uint32_t interval_ms = 250);

 private:
  [[nodiscard]] bool ensure_photos(std::string& error) const;

  std::uint64_t timeout_ms_;
  std::uint64_t iterations_{0};
  std::optional<gpgpu::Setup> setup_{};
  mutable std::shared_ptr<PhotoSet> photos_;
  mutable std::vector<std::uint32_t> output_;
  std::unique_ptr<FilterContext> context_;
  std::function<void(const PreviewFrame&)> preview_;
  std::uint32_t preview_interval_ms_{250};
};

}  // namespace gpu_image_filters

extern "C" {
/**
 * @brief Creates a gpu_image_filters task behind the C task interface.
 * @return new task, owned by the caller
 */
CPP_TASK_DEMO_EXPORT BlitzTask* gpu_image_filters_new(void);
}
