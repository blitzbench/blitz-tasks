# Headers come from gpu_runtime's vendored OpenCL-Headers and every entry point is
# resolved at run time (gpgpu/vendor.hpp), so no OpenCL SDK is needed to build.
add_library(gpu_image_filters_opencl STATIC opencl_runner.cpp)
target_link_libraries(gpu_image_filters_opencl PUBLIC bench_common)
target_include_directories(gpu_image_filters_opencl
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${GR_SRC_DIR}
    PRIVATE ${GPU_IMAGE_FILTERS_SOURCES_INCDIR}
)
target_compile_features(gpu_image_filters_opencl PUBLIC cxx_std_20)
target_compile_definitions(gpu_image_filters_opencl PRIVATE CL_TARGET_OPENCL_VERSION=300)
set_target_properties(gpu_image_filters_opencl PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CXX_VISIBILITY_PRESET     hidden
)
target_compile_definitions(gpu_image_filters_opencl INTERFACE GPU_IMAGE_FILTERS_HAVE_OPENCL)
set(GPU_IMAGE_FILTERS_HAVE_OPENCL TRUE PARENT_SCOPE)
