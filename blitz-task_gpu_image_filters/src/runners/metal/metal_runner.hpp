#pragma once

#include <cstddef>
#include <gpgpu/setup.hpp>
#include <string>

#include "filter_context.hpp"

namespace bench {

/**
 * @brief Builds the Metal filter context for @p setup (macOS only). The lib target sets GPU_IMAGE_FILTERS_HAVE_METAL,
 * which gates inclusion from the task's dispatch.
 *
 * @param setup device to run on
 * @param max_pixels pixel count of the largest image the context has to hold
 * @param out the new context
 * @param error set when false is returned
 * @return true on success
 */
bool make_gpu_image_filters_metal(const gpgpu::Setup& setup, std::size_t max_pixels,
                                  gpu_image_filters::FilterContextPtr& out, std::string& error);

}  // namespace bench
