#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

#include "gpu_image_filters.hpp"

#include <gpgpu/runtime.hpp>

namespace {

// Binary PPM: no image library needed.
void write_ppm(const std::filesystem::path& path, int width, int height, const std::uint8_t* rgba) {
    std::ofstream out(path, std::ios::binary);
    out << "P6\n" << width << " " << height << "\n255\n";
    const std::size_t pixels = static_cast<std::size_t>(width) * height;
    for (std::size_t i = 0; i < pixels; ++i) out.write(reinterpret_cast<const char*>(rgba + 4 * i), 3);
}

}  // namespace

// Usage: gpu_image_filters_app [preview_dir]
// With preview_dir, a preview is requested every second and the filtered photo is written there as
// preview_<device>_NNN.ppm, next to the unfiltered one as source_<device>_NNN.ppm.
int main(int argc, const char **argv) {
    gpu_image_filters::GpuImageFilters task;
    const std::filesystem::path preview_dir = argc > 1 ? argv[1] : "";
    if (!preview_dir.empty()) std::filesystem::create_directories(preview_dir);
    int device_index = 0;
    std::cout << "Blitz-Task: GPU photo filter processing\n"
              << "=======================================" << std::endl;
    blitz::Callbacks cb{
        .on_status=[](blitz::Status status) { std::cout << "Received status " << status << std::endl; },
        .on_start=[]{ std::cout << "Started..." << std::endl; },
        .on_progress=[](const blitz::Metric& metric) { std::cout << "\r -> " << metric.value << " " << metric.unit << "        " << std::flush; },
        .on_complete=[](const std::vector<blitz::Metric>& metrics) {
            std::cout << "\n => Done: ";
            for (const auto& metric : metrics) {
                std::cout << "  " << metric.direction << " | " << metric.name << " | " << metric.value << " " << metric.unit << "\n";
                for (const auto& [key, value] : metric.info) {
                    std::cout << "        " << key << ": " << value << "\n";
                }
            }
            std::cout << std::flush;
        },
        .on_error=[](blitz::Result result, const std::string& msg) { std::cout << "Received error " << result << ": " << msg << std::endl; }
    };

    const gpgpu::Report report = gpgpu::Runtime::query();
    if (report.setups().empty()) {
        std::cout << "No GPU setup found." << std::endl;
        return 1;
    }
    const std::vector<bench::gpu::ProbeResult> probed = task.probeSetups(report.setups());
    std::cout << "Probe results (best first):" << std::endl;
    for (const auto& p : probed) {
        std::cout << "  " << p.setup.device.name()
                  << " [" << gpgpu::to_string(p.setup.backend.id()) << "]: ";
        if (p.result.correct) std::cout << p.result.score << " items/min";
        else if (!p.result.supported) std::cout << "unsupported";
        else std::cout << "failed: " << (p.result.error.empty() ? "incorrect result" : p.result.error);
        std::cout << std::endl;
    }

    // Pin each device's best probed setup and run the full benchmark on it.
    for (const gpgpu::Device& device : report.devices()) {
        for (const auto& p : probed) {
            if (p.setup.device.id() != device.id()) continue;
            if (!p.result.correct) {
                std::cout << "\nSkipping " << device.name() << ": no working backend" << std::endl;
                break;
            }
            std::cout << "\nBenchmarking " << device.name()
                      << " [" << gpgpu::to_string(p.setup.backend.id()) << "]" << std::endl;
            ++device_index;
            if (!preview_dir.empty()) {
                task.setPreview(
                    [&preview_dir, device_index, n = 0](const gpu_image_filters::PreviewFrame& f) mutable {
                        char name[48];
                        std::snprintf(name, sizeof(name), "_%d_%03d.ppm", device_index, n++);
                        write_ppm(preview_dir / (std::string("preview") + name), f.width, f.height, f.rgba);
                        write_ppm(preview_dir / (std::string("source") + name), f.width, f.height, f.source);
                        std::cout << "\n  preview " << f.name << " after " << f.images_done << " photos, "
                                  << f.elapsed_s << " s" << std::flush;
                    },
                    1000);
            }
            if (task.setSetup(p.setup) != BLITZ_OK) {
                std::cout << "Setup no longer available." << std::endl;
                break;
            }
            task.run(cb);
            break;
        }
    }
}
