# Project description

blitz-tasks is a collection of computer component benchmark tasks.
We have two types of tasks:
1. synthetic tasks: measuring peak hardware component capabilities (e.g. ram read/write speed, cpu flops, gpu flops, gpu device-host-transfer speed, ...)
2. real world tasks: covering more realistic workloads (e.g. text compression using zstd, encryption and decryption, ...)

Each task has its own folder in this repository and is implemented in Rust (cargo) or C/C++ (cmake) on top of the
task-lib, which provides implementations for Rust, C and C++.
The repository is source available with per task licensing, not open source as a whole. `README.md` documents the
licensing model and the `TASK.json` metadata format in detail.

## Repository layout
```
build.py                  # builds all tasks as static/shared libs (--mode, --task, --out-dir, --build-examples)
catalog/                  # metrics.json, domains.json (+ localized variants) - registries every TASK.json references
task-lib/{rust,c,cpp}/    # the Task API (callbacks, budget, data params)
common/cpp/               # header only helpers + cmake modules, see common/cpp/README.md
external/                 # submodules (gpu_runtime, hwinfo)
third_party/              # license texts + infrastructure.json
scripts/                  # gen_third_party_notices.py
blitz-task_<component>_<name>/
    TASK.json             # catalogue + licensing metadata, also the task discovery marker for build.py
    translations/         # de_DE, es_ES, fr_FR, it_IT, pt_PT
    CMakeLists.txt | Cargo.toml
    include/              # public header
    src/                  # implementation
    app/                  # sample CLI (BUILD_SAMPLE_APP / cargo example)
```
Note: only a part of the task folders is implemented. The rest currently holds TASK.json + translations only, these are
planned tasks, not broken ones.

## Implementation rules
- if a task is hardware and/or vendor dependant (e.g. gpu tasks, cpu tasks using intrinsics for SIMD, ...), we provide an implementation for each major platform/ architecture (x86, aarch64 - MacOSX, Linux, Windows)
- the task is implemented on top of the task-lib and can be built as shared and static lib on the supported platforms (windows, linux, mac)
- the task provides a sample executable that runs the task and reports to stdout
- tasks are selfcontained (within this repository - they only depend on external/, common/ and task-lib)
- if (real world) tasks require external dependencies, they are added as git submodule to external/ and declared under
  `libraries` in the task's TASK.json
- never compile a whole task with an ISA flag like `-mavx2`: only kernel TUs carry tier flags (`blitz_add_kernel_tier`),
  everything else stays at the scalar baseline. See common/cpp/README.md
- cmake conventions: cmake >= 3.20, `TASK_NAME` without the `blitz-task_` prefix, `BLITZ_BUILD_MODE` for static/shared,
  TASK.json embedded via `src/info.cpp.in`, hidden visibility + PIC, C++17 for cpu tasks, C++20 for gpu tasks
- C/C++ code is formatted with the repo `.clang-format`
- there is no test infrastructure for tasks, verification means building and running the sample app

## Adding a task
1. `TASK.json`: id, name, component, benchmark_type, license, title, short_description, structured_text, metric,
   baselines (any/desktop/notebook/mobile), weights per domain with explanations. `metric.id` and every `domain_*` key
   must exist in `catalog/`. Real-world tasks also need `component_sensitivity` (shares per cpu/gpu/ram/disk summing
   to 1, including the task's own component), see `README.md`
2. `translations/`: all five locales, kept in sync with TASK.json
3. build + sources following the reference tasks
4. if third party code is involved: license text under `third_party/licenses/<lib>/`, then run
   `python3 scripts/gen_third_party_notices.py` (CI uses `--check`)

## reference tasks
We have reference tasks showcasing a clean implementation for several different task types:
- gpgpu multi backend: blitz-task\_gpu\_fp16 shows how to use our external gpu\_runtime library to implement the task in different backends (cuda, rocm, intel oneAPI, opencl, vulkan, metal) and deciding what to use at runtime
- cpu architecture sensible tasks: blitz-task\_cpu\_fp32\_single shows how to use our runtime architecture dispatcher to run the fastest possible SIMD kernel on any CPU (aarch64, x86 with different extensions)

## comment guidlines
- add a doxygen style doc string for each funtion/method in public headers
- only write absolutely necessary comments (e.g. if something needs technical explanations, not repeating the code in natural language)
- never write comments containing justifications based on the available compile host (e.g nothing like "cannot verify on this host as, ..." or "on this host, ...")
- stick with the style in the reference tasks
- write human like comments, no obvious AI stuff (em-dash etc.)

## others
- whenever something was not explicitely states in your task, you ask how to do it (except it is super obvious). examples
  - when to ask: we need text data for e.g. a compression task and your task description does not clarify it: should we creating mock text data in runtime from a fixed set of words vs. downloading text vs. providing text as asset vs. ...
