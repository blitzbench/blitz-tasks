# Shader build for the Vulkan runner: a full screen triangle per layer and the textured, tinted fragment stage.
include(${CMAKE_CURRENT_LIST_DIR}/../../../common/cpp/cmake/BenchShaders.cmake)

bench_add_shaders(
    TARGET       gpu_fillrate_shaders
    VAR_PREFIX   GPU_FILLRATE
    NAMESPACE    gpu_fillrate_shader
    SHADERS      fillrate_vs.vert fillrate_fs.frag
    GLSLANG_ARGS --target-env vulkan1.1)

set(GPU_FILLRATE_HAVE_SHADER ${GPU_FILLRATE_HAVE_SHADER} PARENT_SCOPE)
if(GPU_FILLRATE_HAVE_SHADER)
    set(GPU_FILLRATE_SHADER_INCDIR ${GPU_FILLRATE_SHADER_INCDIR} PARENT_SCOPE)
endif()
