#include "gpu_image_filters.hpp"

#include <gpu_harness.h>

#include <algorithm>
#include <bench/result.hpp>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <gpgpu/setup.hpp>
#include <memory>
#include <string>
#include <vector>

#include "filter_context.hpp"
#include "photos.hpp"

#if defined(GPU_IMAGE_FILTERS_HAVE_CUDA)
#include "runners/cuda/cuda_runner.hpp"
#endif
#if defined(GPU_IMAGE_FILTERS_HAVE_ROCM)
#include "runners/rocm/rocm_runner.hpp"
#endif
#if defined(GPU_IMAGE_FILTERS_HAVE_OPENCL)
#include "runners/opencl/opencl_runner.hpp"
#endif
#if defined(GPU_IMAGE_FILTERS_HAVE_VULKAN)
#include "runners/vulkan/vulkan_runner.hpp"
#endif
#if defined(GPU_IMAGE_FILTERS_HAVE_METAL)
#include "runners/metal/metal_runner.hpp"
#endif

extern "C" const char* GPU_IMAGE_FILTERS_INFO_JSON;

namespace gpu_image_filters {

namespace {

// Decoding the photos takes about a second before the first round.
constexpr std::uint64_t DEFAULT_BUDGET_MS = 6000;
// A round passes over the whole set until it took at least this long.
constexpr double kMinRoundSeconds = 0.5;

using Clock = std::chrono::steady_clock;

std::string photo_dir() {
  if (const char* env = std::getenv("BLITZ_IMAGE_FILTERS_ASSETS")) return env;
#ifdef BLITZ_IMAGE_FILTERS_ASSETS_DIR
  return BLITZ_IMAGE_FILTERS_ASSETS_DIR;
#else
  return "assets";
#endif
}

/**
 * @brief Build the context of the runner matching the setup's backend, guarded by the
 *        GPU_IMAGE_FILTERS_HAVE_<BACKEND> defines the linked runner libs export.
 *
 * @param setup
 * @param max_pixels
 * @param out
 * @param error
 * @param supported cleared when no runner for the backend is built into this binary
 * @return
 */
bool make_context(const gpgpu::Setup& setup, std::size_t max_pixels, FilterContextPtr& out, std::string& error,
                  bool& supported) {
  auto missing = [&](const char* name) {
    supported = false;
    error = std::string(name) + " runner not built into this binary";
    return false;
  };
  switch (setup.backend.id()) {
    case gpgpu::BackendId::CUDA:
#if defined(GPU_IMAGE_FILTERS_HAVE_CUDA)
      return bench::make_gpu_image_filters_cuda(setup, max_pixels, out, error);
#else
      return missing("CUDA");
#endif
    case gpgpu::BackendId::ROCm:
#if defined(GPU_IMAGE_FILTERS_HAVE_ROCM)
      return bench::make_gpu_image_filters_rocm(setup, max_pixels, out, error);
#else
      return missing("ROCm");
#endif
    case gpgpu::BackendId::OneAPI:
      return missing("OneAPI");
    case gpgpu::BackendId::OpenCL:
#if defined(GPU_IMAGE_FILTERS_HAVE_OPENCL)
      return bench::make_gpu_image_filters_opencl(setup, max_pixels, out, error);
#else
      return missing("OpenCL");
#endif
    case gpgpu::BackendId::Vulkan:
#if defined(GPU_IMAGE_FILTERS_HAVE_VULKAN)
      return bench::make_gpu_image_filters_vulkan(setup, max_pixels, out, error);
#else
      return missing("Vulkan");
#endif
    case gpgpu::BackendId::Metal:
#if defined(GPU_IMAGE_FILTERS_HAVE_METAL)
      return bench::make_gpu_image_filters_metal(setup, max_pixels, out, error);
#else
      return missing("Metal");
#endif
  }
  return missing("unknown");
}

std::string fmt(const char* format, double v) {
  char buf[64];
  std::snprintf(buf, sizeof(buf), format, v);
  return buf;
}

/// Preview state of one run(), shared by its rounds.
struct Preview {
  std::function<void(const PreviewFrame&)> callback;
  Clock::duration interval{};
  Clock::time_point start{};
  Clock::time_point last{};
  std::uint64_t images{0};
  const Photo* photo{nullptr};  // filtered last, its result is in the output buffer

  void emit(const std::vector<std::uint32_t>& output) {
    if (!photo) return;
    const Image& img = photo->image;
    const Clock::time_point now = Clock::now();
    callback(PreviewFrame{img.width, img.height, reinterpret_cast<const std::uint8_t*>(output.data()),
                          reinterpret_cast<const std::uint8_t*>(img.pixels.data()), img.name.c_str(), images,
                          std::chrono::duration<double>(now - start).count()});
    last = Clock::now();
  }
};

/**
 * @brief One harness round: filters the first @p photo_limit photos, repeatedly, and checks every result.
 *
 * The clock brackets upload, filter chain and download of every photo, which is what an export or a batch edit
 * waits for.
 *
 * @param setup
 * @param ctx reused while it belongs to @p setup, rebuilt otherwise
 * @param set
 * @param photo_limit
 * @param pinned_passes passes over the photos per round, 0 to fill kMinRoundSeconds
 * @param output scratch space for one filtered photo
 * @param preview previews to emit between photos, outside the measured time, or nullptr
 * @return
 */
bench::RunResult run_round(const gpgpu::Setup& setup, FilterContextPtr& ctx, const PhotoSet& set,
                           std::size_t photo_limit, std::uint64_t pinned_passes, std::vector<std::uint32_t>& output,
                           Preview* preview) {
  bench::RunResult r;
  r.device_id = setup.device.id();
  r.device_name = setup.device.name();
  r.backend = setup.backend.id();
  r.preferred = setup.preferred;
  r.score_unit = "items/min";
  r.path = "n/a";

  std::string error;
  if (!ctx || ctx->device_id != setup.device.id() || ctx->max_pixels < set.max_pixels) {
    ctx.reset();
    if (!make_context(setup, set.max_pixels, ctx, error, r.supported)) {
      ctx.reset();
      r.error = error;
      return r;
    }
    // First launches compile and page in; keep them out of the measurement.
    output.resize(set.max_pixels);
    if (!ctx->process(set.photos[0].image, output.data(), error)) {
      ctx.reset();
      r.error = error;
      return r;
    }
  }
  r.path = ctx->path;
  output.resize(set.max_pixels);

  const std::size_t count = std::min(photo_limit, set.photos.size());
  std::uint64_t images = 0, pixels = 0, passes = 0;
  const Clock::time_point start = Clock::now();
  Clock::duration paused{};
  double secs = 0.0;
  do {
    for (std::size_t i = 0; i < count; ++i) {
      const Photo& photo = set.photos[i];
      if (!ctx->process(photo.image, output.data(), error)) {
        r.error = error;
        return r;
      }
      if (!check_output(photo, output.data(), error)) {
        r.error = error;
        return r;
      }
      ++images;
      pixels += photo.image.pixel_count();
      if (preview) {
        ++preview->images;
        preview->photo = &photo;
        const Clock::time_point now = Clock::now();
        if (now - preview->last >= preview->interval) {
          preview->emit(output);
          paused += Clock::now() - now;
        }
      }
    }
    ++passes;
    secs = std::chrono::duration<double>(Clock::now() - start - paused).count();
  } while (pinned_passes ? passes < pinned_passes : secs < kMinRoundSeconds);

  r.work = images;
  r.measured = std::chrono::duration<double>{secs};
  r.timings.total = r.measured;
  r.score = secs > 0.0 ? double(images) / secs * 60.0 : 0.0;
  r.correct = true;
  r.info = {
      {"preview", preview ? "on" : "off"},
      {"photos", std::to_string(count)},
      {"images_per_round", std::to_string(images)},
      {"megapixels_per_sec", fmt("%.1f", secs > 0.0 ? double(pixels) / secs / 1e6 : 0.0)},
      {"max_image_megapixels", fmt("%.1f", double(set.max_pixels) / 1e6)},
  };
  return r;
}

}  // namespace

GpuImageFilters::GpuImageFilters() : timeout_ms_(DEFAULT_BUDGET_MS) {}

GpuImageFilters::~GpuImageFilters() = default;

std::string_view GpuImageFilters::info_json() const noexcept { return GPU_IMAGE_FILTERS_INFO_JSON; }

blitz::Result GpuImageFilters::configure(const blitz::DataConfig& cfg) {
  iterations_ = cfg.iterations;
  return BLITZ_OK;
}

blitz::Result GpuImageFilters::set_timeout(const std::uint64_t timeout_ms) {
  timeout_ms_ = timeout_ms;
  return BLITZ_OK;
}

blitz::Result GpuImageFilters::setSetup(const gpgpu::Setup& setup) {
  gpgpu::Setup resolved;
  const blitz::Result r = bench::gpu::validate_setup(setup, resolved);
  if (r == BLITZ_OK) {
    setup_ = resolved;
    context_.reset();
  }
  return r;
}

bool GpuImageFilters::ensure_photos(std::string& error) const {
  if (photos_) return true;
  auto set = std::make_shared<PhotoSet>();
  const std::string dir = photo_dir();
  if (!load_photos(dir, *set, error)) {
    error += " (set BLITZ_IMAGE_FILTERS_ASSETS to the directory of the bundled photos)";
    return false;
  }
  photos_ = std::move(set);
  return true;
}

std::vector<bench::gpu::ProbeResult> GpuImageFilters::probeSetups(const std::vector<gpgpu::Setup>& setups) const {
  std::string error;
  const bool loaded = ensure_photos(error);
  FilterContextPtr probe_ctx;
  return bench::gpu::probe_setups(setups, [&](const gpgpu::Setup& s) {
    if (!loaded) {
      bench::RunResult r;
      r.path = "n/a";
      r.error = error;
      return r;
    }
    // Each candidate owns the device it just built on; do not carry it to the next.
    bench::RunResult r = run_round(s, probe_ctx, *photos_, 1, 1, output_, nullptr);
    probe_ctx.reset();
    return r;
  });
}

blitz::Result GpuImageFilters::run(const blitz::Callbacks& cb) {
  auto fail = [&](blitz::Result code, const std::string& msg) {
    if (cb.on_error) cb.on_error(code, msg);
    if (cb.on_status) cb.on_status(BLITZ_STATUS_FAILED);
    return code;
  };
  if (!setup_) return fail(BLITZ_ERR_INVALID_CONFIG, "no GPU setup selected; call setSetup() first");

  std::string error;
  if (!ensure_photos(error)) return fail(BLITZ_ERR_RESOURCE, error);

  const PhotoSet& set = *photos_;
  Preview preview{preview_, std::chrono::milliseconds(preview_interval_ms_), Clock::now(), Clock::now()};
  Preview* active = preview_ ? &preview : nullptr;
  blitz::Callbacks callbacks = cb;
  if (active) {
    // The last photo of the run is always shown, right before the result.
    callbacks.on_complete = [&](const std::vector<blitz::Metric>& metrics) {
      preview.emit(output_);
      if (cb.on_complete) cb.on_complete(metrics);
    };
  }
  return bench::gpu::run_gpu_benchmark(
      callbacks, timeout_ms_, "items_per_min", "items/min", BLITZ_DIR_HIGHER_IS_BETTER,
      [&](const gpgpu::Setup& s) {
        return run_round(s, context_, set, set.photos.size(), iterations_, output_, active);
      },
      *setup_);
}

void GpuImageFilters::setPreview(std::function<void(const PreviewFrame&)> callback, std::uint32_t interval_ms) {
  preview_ = std::move(callback);
  preview_interval_ms_ = interval_ms;
}

}  // namespace gpu_image_filters

extern "C" ::BlitzTask* gpu_image_filters_new(void) {
  return blitz::make_c_task(std::make_unique<gpu_image_filters::GpuImageFilters>());
}
