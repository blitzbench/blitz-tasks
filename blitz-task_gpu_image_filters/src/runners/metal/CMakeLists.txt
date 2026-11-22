enable_language(OBJCXX)

add_library(gpu_image_filters_metal STATIC metal_runner.mm)
target_link_libraries(gpu_image_filters_metal PUBLIC bench_common "-framework Foundation" "-framework Metal")
target_include_directories(gpu_image_filters_metal
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${GR_SRC_DIR}
    PRIVATE ${GPU_IMAGE_FILTERS_SOURCES_INCDIR}
)
target_compile_features(gpu_image_filters_metal PUBLIC cxx_std_20)
set_target_properties(gpu_image_filters_metal PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CXX_VISIBILITY_PRESET     hidden
)
target_compile_definitions(gpu_image_filters_metal INTERFACE GPU_IMAGE_FILTERS_HAVE_METAL)
set(GPU_IMAGE_FILTERS_HAVE_METAL TRUE PARENT_SCOPE)
