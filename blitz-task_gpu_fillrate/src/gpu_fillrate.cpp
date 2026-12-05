#include "gpu_fillrate.hpp"

#include <gpu_harness.h>

#include <bench/result.hpp>
#include <cstdint>
#include <gpgpu/setup.hpp>
#include <memory>
#include <string>
#include <vector>

#if defined(GPU_FILLRATE_HAVE_VULKAN)
#include "runners/vulkan/vulkan_runner.hpp"
#endif
#if defined(GPU_FILLRATE_HAVE_METAL)
#include "runners/metal/metal_runner.hpp"
#endif

extern "C" const char* GPU_FILLRATE_INFO_JSON;

namespace gpu_fillrate {

namespace {

constexpr std::uint64_t DEFAULT_BUDGET_MS = 2000;

bench::RunResult not_available(const std::string& why) {
  bench::RunResult r;
  r.supported = false;
  r.path = "n/a";
  r.error = why;
  return r;
}

bench::RunResult dispatch(const gpgpu::Setup& setup) {
  switch (setup.backend.id()) {
    case gpgpu::BackendId::Vulkan:
#if defined(GPU_FILLRATE_HAVE_VULKAN)
      return run_fillrate_vulkan(setup);
#else
      return not_available("Vulkan runner not built into this binary");
#endif
    case gpgpu::BackendId::Metal:
#if defined(GPU_FILLRATE_HAVE_METAL)
      return run_fillrate_metal(setup);
#else
      return not_available("Metal runner not built into this binary");
#endif
    default:
      return not_available("fill rate needs a raster pipeline, available on the Vulkan and Metal backends");
  }
}

}  // namespace

GpuFillrate::GpuFillrate() : timeout_ms_(DEFAULT_BUDGET_MS) {}

GpuFillrate::~GpuFillrate() = default;

std::string_view GpuFillrate::info_json() const noexcept { return GPU_FILLRATE_INFO_JSON; }

blitz::Result GpuFillrate::configure(const blitz::DataConfig&) { return BLITZ_OK; }

blitz::Result GpuFillrate::set_timeout(const std::uint64_t timeout_ms) {
  timeout_ms_ = timeout_ms;
  return BLITZ_OK;
}

blitz::Result GpuFillrate::setSetup(const gpgpu::Setup& setup) {
  gpgpu::Setup resolved;
  const blitz::Result r = bench::gpu::validate_setup(setup, resolved);
  if (r == BLITZ_OK) setup_ = resolved;
  return r;
}

std::vector<bench::gpu::ProbeResult> GpuFillrate::probeSetups(const std::vector<gpgpu::Setup>& setups) const {
  return bench::gpu::probe_setups(setups, dispatch);
}

blitz::Result GpuFillrate::run(const blitz::Callbacks& cb) {
  if (!setup_) {
    if (cb.on_error) cb.on_error(BLITZ_ERR_INVALID_CONFIG, "no GPU setup selected; call setSetup() first");
    if (cb.on_status) cb.on_status(BLITZ_STATUS_FAILED);
    return BLITZ_ERR_INVALID_CONFIG;
  }
  return bench::gpu::run_gpu_benchmark(cb, timeout_ms_, "fillrate", "mpixels/s", BLITZ_DIR_HIGHER_IS_BETTER,
                                       dispatch, *setup_);
}

}  // namespace gpu_fillrate

extern "C" ::BlitzTask* gpu_fillrate_new(void) {
  return blitz::make_c_task(std::make_unique<gpu_fillrate::GpuFillrate>());
}
