#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace gpu_image_filters {

/// Decoded 8 bit RGBA photo, one std::uint32_t per pixel with R in the lowest byte.
struct Image {
  std::string name;
  int width{0};
  int height{0};
  std::vector<std::uint32_t> pixels;

  [[nodiscard]] std::size_t pixel_count() const { return static_cast<std::size_t>(width) * height; }
};

/**
 * @class FilterContext
 * @brief Device, buffers and compiled kernels of one backend, kept alive across harness rounds.
 *
 * The buffers are sized once for the largest image of the set, so process() never allocates.
 */
class FilterContext {
 public:
  FilterContext() = default;
  FilterContext(const FilterContext&) = delete;
  FilterContext& operator=(const FilterContext&) = delete;
  virtual ~FilterContext() = default;

  /**
   * @brief Uploads @p src, runs the filter chain on it and downloads the result into @p dst.
   *
   * Blocks until the result is in @p dst.
   *
   * @param src photo to filter
   * @param dst src.pixel_count() output pixels
   * @param error set when false is returned
   * @return true on success
   */
  virtual bool process(const Image& src, std::uint32_t* dst, std::string& error) = 0;

  std::string device_id;
  std::size_t max_pixels{0};
  /// What runs, e.g. "cuda(sm_89)", reported as RunResult::path.
  std::string path;
};

using FilterContextPtr = std::unique_ptr<FilterContext>;

}  // namespace gpu_image_filters
