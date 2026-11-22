find_package(CUDAToolkit QUIET)
if(NOT CUDAToolkit_FOUND)
    set(GPU_IMAGE_FILTERS_HAVE_CUDA FALSE PARENT_SCOPE)
    return()
endif()

include(CheckLanguage)
check_language(CUDA)
if(NOT CMAKE_CUDA_COMPILER)
    set(GPU_IMAGE_FILTERS_HAVE_CUDA FALSE PARENT_SCOPE)
    return()
endif()
enable_language(CUDA)

add_library(gpu_image_filters_cuda STATIC cuda_runner.cu)
target_link_libraries(gpu_image_filters_cuda PUBLIC bench_common CUDA::cudart_static)
target_include_directories(gpu_image_filters_cuda
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${GR_SRC_DIR}
    PRIVATE ${GR_SRC_DIR}/kernels
)
target_compile_features(gpu_image_filters_cuda PUBLIC cxx_std_20)
set_target_properties(gpu_image_filters_cuda PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CUDA_STANDARD             20
    CUDA_STANDARD_REQUIRED    ON
    CUDA_ARCHITECTURES        "all"
)
target_compile_definitions(gpu_image_filters_cuda INTERFACE GPU_IMAGE_FILTERS_HAVE_CUDA)
set(GPU_IMAGE_FILTERS_HAVE_CUDA TRUE PARENT_SCOPE)
