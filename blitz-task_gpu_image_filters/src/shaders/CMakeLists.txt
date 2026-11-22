# Shader build for the Vulkan gpu_image_filters runner. Every shader includes common.glsl, which pulls in the per
# pixel math shared with the other backends (../kernels/filter_math.h).
include(${CMAKE_CURRENT_LIST_DIR}/../../../common/cpp/cmake/BenchShaders.cmake)

bench_add_shaders(
    TARGET       gpu_image_filters_shaders
    VAR_PREFIX   GPU_IMAGE_FILTERS
    NAMESPACE    gpu_image_filters_shader
    SHADERS      decode.comp denoise.comp blur_h.comp blur_v.comp finish.comp
    DEPENDS      common.glsl blur.glsl ../kernels/filter_math.h
    GLSLANG_ARGS --target-env vulkan1.1)

set(GPU_IMAGE_FILTERS_HAVE_SHADER ${GPU_IMAGE_FILTERS_HAVE_SHADER} PARENT_SCOPE)
if(GPU_IMAGE_FILTERS_HAVE_SHADER)
    set(GPU_IMAGE_FILTERS_SHADER_INCDIR ${GPU_IMAGE_FILTERS_SHADER_INCDIR} PARENT_SCOPE)
endif()
