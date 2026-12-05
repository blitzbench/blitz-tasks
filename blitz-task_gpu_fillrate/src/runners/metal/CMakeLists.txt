enable_language(OBJCXX)

add_library(gpu_fillrate_metal STATIC metal_runner.mm)
target_link_libraries(gpu_fillrate_metal PUBLIC
    bench_common
    gpu_fillrate_core
    "-framework Foundation"
    "-framework Metal"
)
target_include_directories(gpu_fillrate_metal PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(gpu_fillrate_metal PRIVATE -fobjc-arc)
target_compile_features(gpu_fillrate_metal PUBLIC cxx_std_20)
set_target_properties(gpu_fillrate_metal PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CXX_VISIBILITY_PRESET     hidden
)
target_compile_definitions(gpu_fillrate_metal INTERFACE GPU_FILLRATE_HAVE_METAL)
set(GPU_FILLRATE_HAVE_METAL TRUE PARENT_SCOPE)
