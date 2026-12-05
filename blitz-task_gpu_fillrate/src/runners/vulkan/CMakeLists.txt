if(NOT GPU_FILLRATE_HAVE_SHADER)
    message(STATUS "    VULKAN: skipped (shader build unavailable)")
    set(GPU_FILLRATE_HAVE_VULKAN FALSE PARENT_SCOPE)
    return()
endif()

# Headers come from gpu_runtime's vendored Vulkan-Headers (VK_NO_PROTOTYPES) and every entry point is resolved at run
# time (gpgpu/vendor.hpp); only the shader build needs a tool from the Vulkan SDK.
add_library(gpu_fillrate_vulkan STATIC vulkan_runner.cpp)
add_dependencies(gpu_fillrate_vulkan gpu_fillrate_shaders)
target_link_libraries(gpu_fillrate_vulkan PUBLIC bench_common gpu_fillrate_core)
target_include_directories(gpu_fillrate_vulkan PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${GPU_FILLRATE_SHADER_INCDIR}
)
target_compile_features(gpu_fillrate_vulkan PUBLIC cxx_std_20)
set_target_properties(gpu_fillrate_vulkan PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CXX_VISIBILITY_PRESET     hidden
)
target_compile_definitions(gpu_fillrate_vulkan INTERFACE GPU_FILLRATE_HAVE_VULKAN)
set(GPU_FILLRATE_HAVE_VULKAN TRUE PARENT_SCOPE)
