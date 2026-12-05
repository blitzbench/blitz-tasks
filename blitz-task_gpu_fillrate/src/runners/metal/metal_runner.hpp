#pragma once

#include <bench/result.hpp>
#include <gpgpu/setup.hpp>

namespace gpu_fillrate {

/**
 * @brief Measures fill rate through the Metal render pipeline (macOS only).
 * @param setup device to render on, backend Metal
 * @return score in million pixels per second, work = pixels blended in the timed frames
 */
bench::RunResult run_fillrate_metal(const gpgpu::Setup& setup);

}  // namespace gpu_fillrate
