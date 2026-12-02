# Builds the vendored external/ceres-solver submodule as a static library and exposes it as Ceres::ceres, on top of the
# header only Eigen from external/eigen.
#
# Ceres' own CMake project is not used: it downloads a Gerrit commit hook into the submodule's git directory at
# configure time and searches the system for SuiteSparse, LAPACK, CUDA, gflags and glog. This module compiles the
# library sources directly with a fixed configuration that is the same on every platform:
# - Eigen as the only sparse linear algebra library (no SuiteSparse, Accelerate, METIS, LAPACK or CUDA)
# - miniglog instead of glog, no gflags
# - all fixed size Schur specializations and the custom small BLAS
# The generated config.h and export.h replace the ones Ceres' build would write.

include_guard(GLOBAL)

if(TARGET Ceres::ceres)
    return()
endif()

get_filename_component(_ext "${CMAKE_CURRENT_LIST_DIR}/../../../external" ABSOLUTE)
set(_ceres_src "${_ext}/ceres-solver")
if(NOT EXISTS "${_ceres_src}/include/ceres/ceres.h" OR NOT EXISTS "${_ext}/eigen/Eigen/Core")
    message(FATAL_ERROR
        "Ceres or Eigen submodule not found.\n"
        "Run:  git submodule update --init external/ceres-solver external/eigen")
endif()

find_package(Threads REQUIRED)

set(_ceres_gen "${CMAKE_BINARY_DIR}/ceres_generated")
set(_ceres_options
    CERES_USE_EIGEN_SPARSE CERES_NO_LAPACK CERES_NO_SUITESPARSE CERES_NO_CUDA CERES_NO_ACCELERATE_SPARSE
    CERES_NO_CHOLMOD_PARTITION CERES_NO_EIGEN_METIS)
file(READ "${_ceres_src}/cmake/config.h.in" _ceres_config)
string(REGEX MATCHALL "@[A-Z_]+@" _ceres_placeholders "${_ceres_config}")
foreach(_ph IN LISTS _ceres_placeholders)
    string(REPLACE "@" "" _opt "${_ph}")
    if(_opt IN_LIST _ceres_options)
        string(REPLACE "${_ph}" "#define ${_opt}" _ceres_config "${_ceres_config}")
    else()
        string(REPLACE "${_ph}" "// #define ${_opt}" _ceres_config "${_ceres_config}")
    endif()
endforeach()
file(CONFIGURE OUTPUT "${_ceres_gen}/ceres/internal/config.h" CONTENT "${_ceres_config}" @ONLY)

file(GLOB _ceres_sources "${_ceres_src}/internal/ceres/*.cc")
list(FILTER _ceres_sources EXCLUDE REGEX "(_test|_benchmark|_test_utils|test_util|gmock_[a-z_]+|\\.cu)\\.cc$")
file(GLOB _ceres_schur "${_ceres_src}/internal/ceres/generated/*.cc")

add_library(blitz_ceres STATIC ${_ceres_sources} ${_ceres_schur} "${_ceres_src}/internal/ceres/miniglog/glog/logging.cc")

include(GenerateExportHeader)
generate_export_header(blitz_ceres BASE_NAME ceres EXPORT_FILE_NAME "${_ceres_gen}/ceres/internal/export.h")

target_include_directories(blitz_ceres SYSTEM BEFORE PUBLIC
    "${_ceres_src}/internal/ceres/miniglog"
    "${_ceres_gen}"
    "${_ceres_src}/include"
    "${_ext}/eigen"
)
target_include_directories(blitz_ceres PRIVATE "${_ceres_src}/internal")
target_compile_definitions(blitz_ceres
    PUBLIC CERES_STATIC_DEFINE EIGEN_MPL2_ONLY MAX_LOG_LEVEL=-2 $<$<BOOL:${WIN32}>:NOMINMAX>
    PRIVATE $<$<CXX_COMPILER_ID:MSVC>:_CRT_SECURE_NO_WARNINGS>
)
target_compile_options(blitz_ceres
    PUBLIC $<$<CXX_COMPILER_ID:MSVC>:/bigobj>
    PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/wd4018 /wd4244 /wd4267 /wd4800>
            $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-w>
)
target_compile_features(blitz_ceres PUBLIC cxx_std_17)
target_link_libraries(blitz_ceres PUBLIC Threads::Threads)
# The objects end up inside the task library, shared builds included.
set_target_properties(blitz_ceres PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
)

add_library(Ceres::ceres ALIAS blitz_ceres)

# Keeps the symbols of the static Ceres archive out of a shared task library's export table.
function(blitz_hide_ceres_symbols target)
    get_target_property(_type ${target} TYPE)
    if(_type STREQUAL "SHARED_LIBRARY" AND UNIX AND NOT APPLE)
        target_link_options(${target} PRIVATE "LINKER:--exclude-libs,ALL")
    endif()
endfunction()
