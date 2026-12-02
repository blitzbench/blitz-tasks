# blitz-tasks

Source-available benchmark task framework used by [BlitzBench](https://blitzbench.de)
(per-task licensing — see [License](#license)).

This repository ships:

- **`task-lib/{rust,c,cpp}/`**: the `Task` class API in each supported language.
  Tasks are libraries with injected callbacks (status / start / progress / complete / error),
  configurable runtime budget, and configurable data parameters. No transport, no signing,
  no key material lives here.

  The runtime that drives these tasks over the wire (the lifecycle protocol with
  Ed25519 signing on the final result) lives proprietarily inside BlitzBench's
  `blitz-lib` and is not part of this repository.
- **`catalog/{metrics,domains}.json`**: the canonical metric and domain registries
  referenced from every `TASK.json`.
- **One directory per task** (`<task_name>/`), each containing `TASK.json` (catalogue
  metadata: title, description, metric, baselines per machine type, weights per domain,
  the task's own license, and third-party library declarations — see
  [TASK.json metadata](#taskjson-metadata)), the per-task build (Cargo.toml for Rust,
  CMakeLists.txt for C/C++), and the source.
- **`build.py`**: top-level driver that builds every task as a static or shared library
  across Linux, macOS, and Windows.

This repository contains **no signing keys** and has **no dependency on any BlitzBench
private code**. It can be cloned, built, and used standalone.

## Building
You can either use `build.py` to build all tasks (check `./build.py --help` for more information) or you can build each
task separately. Rust based tasks use cargo, C and C++ based tasks use cmake.

Each demo task ships a small CLI sample app that drives the task in-process
and prints every lifecycle event to stdout. For C and C++ tasks, pass
`-DBUILD_SAMPLE_APP=1` to cmake; the resulting `<task_name>_app` binary lands
under `<build_dir>/app/`. For Rust tasks, run
`cargo run --release --example <task_name>_app` from inside the task
directory.

### Extra build dependencies

Most tasks need only the language toolchain (cargo, or CMake ≥ 3.20 + a C++17
compiler). A few link a third-party workload library and need more:

- **`cpu_zstd`** links the Zstandard compressor (BSD-3-Clause) from the
  `external/zstd` submodule. zstd ships a first-class CMake build, so no extra
  tooling is needed beyond the normal C++ toolchain.

- **`cpu_crypto_{aes,sha,chacha,sign}`** link OpenSSL (`libcrypto`, Apache-2.0) for
  hardware-accelerated crypto, pinned to 3.5.5 via `common/cpp/cmake/BuildOpenSSL.cmake`.
  The default lane is platform-aware: **Windows** auto-downloads a pinned prebuilt
  (FireDaemon, shared — the `libcrypto-3-x64.dll` is copied next to sample apps and must
  ship alongside the binaries); **Linux/macOS** build the pinned source and static-link it
  (needs a full Perl + nasm on Windows if you switch to the source lane there — Strawberry
  Perl, not Git's MSYS perl). Override with `-DBLITZ_OPENSSL_LANE=source|download|system`,
  or supply your own prebuilt via `-DBLITZ_OPENSSL_LIB` / `-DBLITZ_OPENSSL_INCLUDE`
  (plus `-DBLITZ_OPENSSL_SSL_LIB` for `OpenSSL::SSL`).

- **`gpu_*`** build a ROCm runner when the HIP SDK (`find_package(hip)` plus a HIP
  compiler) is found. It links `libamdhip64`, whose kernel registration runs before
  `main`, so a binary carrying it does not start without ROCm; pass
  `-DBLITZ_GPU_ROCM=OFF` to leave the ROCm runners out (AMD GPUs are then measured
  through OpenCL / Vulkan). The kernels are compiled for the AMD targets listed in
  `common/cpp/cmake/BlitzGpuRunners.cmake` (CDNA2, CDNA3, RDNA2, RDNA3, RDNA4) unless
  `-DCMAKE_HIP_ARCHITECTURES=...` is given. The CUDA, OpenCL, Vulkan and Level Zero
  runtimes are bound at run time and never needed for a binary to start.
  Only the kernel-free tasks (`gpu_pcie_*`, `gpu_vram_copy`) have a oneAPI (Level Zero)
  runner. Intel GPUs run the compute tasks through OpenCL and Vulkan, which share
  Intel's compiler with Level Zero.

- **`disk_db_oltp`** links SQLite (public domain) from the `external/sqlite` submodule, a
  mirror of the official SQLite sources. The single-file amalgamation is generated once per
  build tree with SQLite's own build (`configure && make sqlite3.c`, or
  `nmake /f Makefile.msc sqlite3.c` on Windows), which needs `make`/`nmake` and a C
  compiler but no TCL installation.

- **`disk_asset_load`** links zstd like `cpu_zstd`.

- **`cpu_raytrace`** links Intel Embree (Apache-2.0) from the `external/embree` submodule,
  built by `common/cpp/cmake/BuildEmbree.cmake` as a static library with its internal
  tasking system (no TBB, no ISPC). It also compiles the header only libraries cgltf
  (`external/cgltf`, MIT), nlohmann/json (`external/nlohmann_json`, MIT) and stb
  (`external/stb`, MIT / public domain). Embree's per-ISA
  kernels are memory hungry to compile, so keep the build parallelism moderate
  (e.g. `CMAKE_BUILD_PARALLEL_LEVEL=4`).

- **`cpu_llm_infer`** links llama.cpp (MIT) from the `external/llama.cpp` submodule, built by
  `common/cpp/cmake/BuildLlamaCpp.cmake`. ggml picks its CPU kernels at runtime only when every ISA
  variant is a separate backend module, so llama, ggml, ggml-base and the `ggml-cpu-<variant>`
  modules are shared libraries in both build modes and have to ship next to the task (`build.py`
  copies them from `<build>/bin`). The Qwen2.5-0.5B model (Apache-2.0, about 490 MB) is downloaded
  once at configure time into `common/assets/models/` and verified by SHA256; pass
  `-DBLITZ_LLM_MODEL_FILE=<path>` to build offline.

- **`gpu_path_trace`** uses the same scene libraries (cgltf, stb, nlohmann/json, from
  `common/cpp/raytrace`) and builds Embree like `cpu_raytrace`, which provides the BVH builder of
  its compute fallback for GPUs without ray query support. Its shaders need `glslangValidator`
  like every Vulkan runner.

- **`gpu_image_filters`** compiles stb_image (`external/stb`, MIT / public domain) to decode its bundled
  photos (`assets/`, CC0 Poly Haven backplates), found through the source path compiled in or the
  `BLITZ_IMAGE_FILTERS_ASSETS` environment variable. The per pixel math in `src/kernels/` is shared by every
  backend: CUDA and HIP include it, OpenCL and Metal compile it at runtime from strings embedded at configure
  time, and the Vulkan shaders include `filter_math.h`.

- **`cpu_hpc_fft`** compiles the header only PocketFFT (BSD-3-Clause, `external/pocketfft`) into
  every SIMD tier, each under its own namespace. MSVC lacks the GCC vector extensions PocketFFT
  vectorizes with, so MSVC builds run its scalar code; build Windows with clang-cl for comparable
  scores.

- **`cpu_audio_dsp`** compiles PocketFFT into every SIMD tier like `cpu_hpc_fft` (for its convolution reverb)
  and stb_vorbis (`external/stb`) to decode its samples. It plays five recordings from `assets/`
  (`drum_loop`, `percussion_loop`, `bass`, `keys`, `guitar`, each `.wav`; WAV or Ogg Vorbis content) and
  generates the reverb impulse response at runtime.
  The score renders the large session; the metric info adds real time verdicts (99.9th percentile block time
  against the 2.67 ms deadline) for a small, medium and large session.

- **`cpu_cad_solver`** compiles the header only AMGCL (MIT, `external/amgcl`), which parallelizes
  with OpenMP. `common/cpp/cmake/BlitzOpenMP.cmake` uses the compiler's OpenMP runtime (libgomp,
  linked dynamically, vcomp on MSVC). AppleClang ships none, so on macOS LLVM's libomp is built
  as a static library from the `external/llvm-project` submodule (shallow, only `openmp/` is
  built); `-DBLITZ_BUNDLED_LIBOMP=ON` forces that path elsewhere. The finite element model
  `assets/bracket.mesh` is generated offline by `tools/gen_model.py` with gmsh, which is not
  needed to build or run the task.

- **`cpu_robot_control`** uses Pinocchio (BSD-2-Clause, `external/pinocchio`) header only, on top of
  Eigen (MPL-2.0, `external/eigen`) and Boost's header libraries (BSL-1.0, `external/boost`), and
  links OSQP (Apache-2.0, `external/osqp`) with QDLDL (`external/qdldl`, replaces OSQP's download).
  `common/cpp/cmake/BuildPinocchio.cmake` and `BuildOSQP.cmake` wire them up. Boost is the
  superproject; only the libraries Pinocchio needs have to be checked out, and CMake prints the exact
  `git submodule` commands when something is missing. The Pinocchio TU alone takes about 4.5 GB of
  RAM to compile. The KUKA iiwa 14 parameters come from Drake's model and live in the source.

- **`cpu_slam_ba`** links the Ceres Solver (BSD-3-Clause with two Apache-2.0 Abseil headers, `external/ceres-solver`, 2.2.0) on top of Eigen
  (`external/eigen`). `common/cpp/cmake/BuildCeres.cmake` compiles the Ceres sources directly instead of using
  Ceres' own CMake project, which would download a Gerrit hook at configure time and probe the system for
  optional dependencies. The configuration is the same everywhere: Eigen sparse only, miniglog, all Schur
  specializations. The SLAM map is generated at runtime from a fixed seed, so the task has no assets.

## Disk tasks

Disk tasks measure the storage device behind a directory, so the caller selects one before
running them. Each `disk_*` task class has

```cpp
blitz::Result setTarget(const std::filesystem::path& dir);
```

which creates the task's test data in `dir` (an existing, writable directory on the device
to measure) and must succeed before `run()`. It is not part of the C ABI: a host constructs
the concrete class, as it does for the GPU tasks' `setSetup`. The test data is deleted when
the task is destroyed. The test files of all tasks except `disk_db_oltp` have no name in the
directory, so even a crashed run leaves nothing behind.

- I/O bypasses the OS page cache (`O_DIRECT` / `F_NOCACHE` / `FILE_FLAG_NO_BUFFERING`), and
  writes are flushed to the device (`fdatasync` / `F_FULLFSYNC` / `FlushFileBuffers`) at the
  end of each measured `disk_seq_write` run, inside the timed window.
  `disk_db_oltp` goes through SQLite, which uses the page cache for reads but commits every
  transaction durably.
- A filesystem that refuses uncached I/O, any memory-backed filesystem (tmpfs, ramfs) and,
  for every task except `disk_db_oltp`, OpenZFS before 2.3 (which accepts `O_DIRECT` but
  serves it from its RAM cache) is rejected with `BLITZ_ERR_UNSUPPORTED`.
- Free space needed in the target: about 1 GiB for `disk_seq_read`, `disk_seq_write`,
  `disk_rand_read` and `disk_seek`, about 700 MiB for `disk_asset_load` and 256 MiB for
  `disk_db_oltp`.

## Rendered image (`cpu_raytrace`, `gpu_path_trace`)

The ray tracing tasks render the same bundled scene (`common/assets/raytrace_scene`) with the
same integrator, one on the CPU and one on the GPU, and keep the frame they rendered during
`run()`, so a host can show it to the user, side by side if it ran both. `CpuRaytrace` and
`GpuPathTrace` have

```cpp
blitz::Result writeImage(const std::filesystem::path& path) const;  // tonemapped 8 bit sRGB PNG
const std::vector<float>& image() const;                           // linear RGB, width() x height()
float exposure() const;                                            // EV to apply before tonemapping
```

Like `setTarget`, these are not part of the C ABI; a host constructs the concrete class.
The image quality grows with the time budget: every tile pass (CPU) or frame (GPU) adds
samples to the same image, so within the same budget a faster device shows a cleaner picture.

A GUI can also show the image while it converges:

```cpp
task.setPreview([](const PreviewFrame& f) {  // f.rgba: width x height RGBA8, valid during the call
  // copy f.rgba and hand it to the UI thread; f.samples_per_pixel, f.elapsed_s for an overlay
}, 66);                                     // minimum interval in ms, about 15 previews per second
```

The callback runs on the thread that called `run()` and fires once more with the final frame
before `on_complete`. The GPU task tonemaps on the device outside the timed interval, so its
score is unaffected; the CPU task builds the preview on its monitoring thread while the
workers keep rendering (about 1% of the score at 15 Hz). Runs with previews report
`preview: on`.

## Filtered photos (`gpu_image_filters`)

`GpuImageFilters` hands the photos it filtered to a GUI in the same way:

```cpp
task.setPreview([](const PreviewFrame& f) {  // f.rgba: filtered, f.source: original, width x height RGBA8
  // copy what you show and hand it to the UI thread; f.name, f.images_done, f.elapsed_s for an overlay
}, 250);                                    // minimum interval in ms
```

The callback runs on the thread that called `run()`, between two photos, with the photo filtered
last, and once more before `on_complete`. Both buffers are only valid during the call. Its time is
taken out of the measurement; runs with previews report `preview: on`.

## Layout

```
.
├-- build.py
├-- catalog/
│   ├-- metrics.json
│   └-- domains.json
├-- task-lib/
│   ├-- rust/
│   ├-- c/
│   └-- cpp/
├-- LICENSES/                  # verbatim license texts (one per SPDX id)
├-- third_party/
│   ├-- licenses/<lib>/        # vendored third-party license texts
│   └-- infrastructure.json    # build-infrastructure dependency manifest
├-- scripts/
│   └-- gen_third_party_notices.py   # validates license metadata, generates
│                                    # THIRD_PARTY_NOTICES.md + LICENSING.md
└-- <task_name>/
    ├-- TASK.json
    ├-- Cargo.toml | CMakeLists.txt
    └-- src/
```

## TASK.json metadata

Besides the catalogue metadata (title, description, metric, baselines, weights),
every `TASK.json` carries licensing metadata:

- **`license`** (required) — the license of the task's own source:

  ```json
  "license": {
    "spdx": "LicenseRef-BlitzBench-Source-Available",
    "file": "LICENSES/LicenseRef-BlitzBench-Source-Available.txt"
  }
  ```

  `spdx` is an SPDX id (custom licenses use the `LicenseRef-…` convention; the
  repository default is `LicenseRef-BlitzBench-Source-Available`), `file` points
  to the verbatim text under `LICENSES/`, `notes` is optional.

- **`libraries`** (optional) — the third-party libraries whose code the task
  actually exercises. Real-world tasks deliberately build on real production
  software (zstd, OpenSSL, OpenCV, ONNX Runtime, …) so scores reflect software
  people actually run. One entry per library:

  ```json
  "libraries": [
    {
      "name": "zstd",
      "homepage": "https://github.com/facebook/zstd",
      "source": "https://github.com/facebook/zstd",
      "version": "1.5.6",
      "license": "BSD-3-Clause",
      "license_file": "third_party/licenses/zstd/LICENSE",
      "linkage": "static",
      "role": "workload",
      "usage": "Compresses the bundled corpus at a fixed level; the compression loop is the measured workload.",
      "notes": "Built as a static library from the pinned submodule; no source modifications."
    }
  ]
  ```

  `linkage` states how the library reaches the task: `static` (compiled or
  linked into the task binary, so it ships with it), `runtime` (never linked;
  resolved with dlopen/LoadLibrary at runtime if present, and the task still
  loads without it) or `bundled` (a file shipped alongside the task and read
  from disk at runtime, e.g. a data corpus). Whether a `runtime` library is
  also redistributed is stated in `notes`.

  `role` is `workload` (the library's code is what the benchmark measures) or
  `support` (auxiliary use inside the task, e.g. data loading). All fields
  except `notes` are required. Build infrastructure (task-lib, gpu_runtime,
  Khronos headers, …) is *not* declared per task; it lives in
  `third_party/infrastructure.json`.

GPU tasks (`"component": "gpu"`) additionally declare the device capabilities
they cannot run without:

- **`gpu_requires`** (required on GPU tasks, forbidden on all others) — an array
  of distinct tokens from `fp16`, `fp64`, `int8`, `tensor_cores` and `discrete`.
  The first four name gpu_runtime's `Device` capability flags (`supports_fp16()`,
  `supports_fp64()`, `supports_int8()`, `supports_tensor_cores()`). `discrete`
  excludes devices whose `Device::type()` is `Integrated` or `Cpu`; the
  `gpu_pcie_*` tasks carry it because a GPU sharing system memory has no host link
  to measure. A capability is listed only if
  every backend runner of the task needs it; a runner with a fallback path for a
  missing capability keeps it off the list. `[]` means the task needs nothing
  beyond a GPU. A host uses it to skip a device that lacks a capability before
  running the task:

  ```json
  "gpu_requires": ["fp64"]
  ```

Real-world tasks additionally declare which components limit them:

- **`component_sensitivity`** (required on real-world tasks, optional on
  synthetic ones) — an object mapping components (`cpu`, `gpu`, `ram`, `disk`)
  to the share of the result explained by that component. Shares are in
  `(0, 1]`, sum to 1, and must include the task's own `component` (which stays
  the *primary* component: folder name, `gpu_requires`, TaskInfo). Absent means
  `{ "<component>": 1.0 }`. It is metadata, not a scoring input for the task's
  own result: the server counts only synthetic tasks toward component scores
  and uses the shares to explain results ("held back by RAM") and to predict
  real-world tasks from component scores. The hand-authored values are a prior,
  to be refitted from results data later.

  ```json
  "component_sensitivity": { "cpu": 0.35, "ram": 0.65 }
  ```

After touching any license metadata, `gpu_requires` or `component_sensitivity`, run

```
python3 scripts/gen_third_party_notices.py
```

to re-validate (existence of license texts, cross-task consistency,
task-vs-library license compatibility, `gpu_requires` tokens, `component_sensitivity` shares) and regenerate
`THIRD_PARTY_NOTICES.md` and `LICENSING.md`. CI can use `--check`. For Apache-2.0 libraries, a `NOTICE` file
next to the license file is reproduced in `THIRD_PARTY_NOTICES.md` as well.

## License

This repository is **source-available with per-task licensing** — it is not
open source as a whole. The default license
(`LICENSES/LicenseRef-BlitzBench-Source-Available.txt`) permits viewing and
local evaluation only; any other use requires explicit written approval.
Individual tasks may carry a different license (e.g. one dictated by a
copyleft workload library they link) as declared in their `TASK.json`. See
`LICENSE` for the model,
`LICENSING.md` for the generated per-task summary, and
`THIRD_PARTY_NOTICES.md` for third-party attributions.