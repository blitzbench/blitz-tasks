#pragma once

#include <bench/result.hpp>
#include <gpgpu/setup.hpp>

namespace gpu_fillrate {

/**
 * @brief Measures fill rate through the Vulkan graphics pipeline. The Vulkan runtime is bound at run time through
 *        gpgpu::vendor, so a machine without it only loses this backend.
 * @param setup device to render on, backend Vulkan
 * @return score in million pixels per second, work = pixels blended in the timed frames
 */
bench::RunResult run_fillrate_vulkan(const gpgpu::Setup& setup);

}  // namespace gpu_fillrate
