if(NOT GPU_IMAGE_FILTERS_HAVE_SHADER)
    message(STATUS "    VULKAN: skipped (shader build unavailable)")
    set(GPU_IMAGE_FILTERS_HAVE_VULKAN FALSE PARENT_SCOPE)
    return()
endif()

# Headers come from gpu_runtime's vendored Vulkan-Headers (VK_NO_PROTOTYPES) and every
# entry point is resolved at run time (gpgpu/vendor.hpp); only the shader build needs
# a tool from the Vulkan SDK.
add_library(gpu_image_filters_vulkan STATIC vulkan_runner.cpp)
add_dependencies(gpu_image_filters_vulkan gpu_image_filters_shaders)
target_link_libraries(gpu_image_filters_vulkan PUBLIC bench_common)
target_include_directories(gpu_image_filters_vulkan
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${GR_SRC_DIR}
    PRIVATE ${GPU_IMAGE_FILTERS_SHADER_INCDIR} ${GR_SRC_DIR}/kernels
)
target_compile_features(gpu_image_filters_vulkan PUBLIC cxx_std_20)
set_target_properties(gpu_image_filters_vulkan PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CXX_VISIBILITY_PRESET     hidden
)
target_compile_definitions(gpu_image_filters_vulkan INTERFACE GPU_IMAGE_FILTERS_HAVE_VULKAN)
set(GPU_IMAGE_FILTERS_HAVE_VULKAN TRUE PARENT_SCOPE)
