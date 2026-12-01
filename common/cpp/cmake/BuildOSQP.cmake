# Builds the vendored external/osqp submodule as a static library and exposes it as osqp::osqp.
# OSQP fetches its QDLDL linear system solver with FetchContent; FETCHCONTENT_SOURCE_DIR_QDLDL points that at the
# external/qdldl submodule (the tag OSQP pins), so the build never downloads anything. Double precision, 64 bit
# indices, no printing, profiling, interrupt handler, code generation or derivatives.

include_guard(GLOBAL)

if(TARGET osqp::osqp)
    return()
endif()

get_filename_component(_osqp_src "${CMAKE_CURRENT_LIST_DIR}/../../../external/osqp" ABSOLUTE)
get_filename_component(_qdldl_src "${CMAKE_CURRENT_LIST_DIR}/../../../external/qdldl" ABSOLUTE)
if(NOT EXISTS "${_osqp_src}/include/public/osqp.h" OR NOT EXISTS "${_qdldl_src}/include/qdldl.h")
    message(FATAL_ERROR
        "OSQP or QDLDL submodule not found.\n"
        "Run:  git submodule update --init external/osqp external/qdldl")
endif()

enable_language(C)

set(OSQP_BUILD_SHARED_LIB OFF CACHE BOOL "" FORCE)
set(OSQP_BUILD_STATIC_LIB ON CACHE BOOL "" FORCE)
set(OSQP_BUILD_DEMO_EXE OFF CACHE BOOL "" FORCE)
set(OSQP_BUILD_UNITTESTS OFF CACHE BOOL "" FORCE)
set(OSQP_ALGEBRA_BACKEND "builtin" CACHE STRING "" FORCE)
set(OSQP_ENABLE_PRINTING OFF CACHE BOOL "" FORCE)
set(OSQP_ENABLE_PROFILING OFF CACHE BOOL "" FORCE)
set(OSQP_ENABLE_INTERRUPT OFF CACHE BOOL "" FORCE)
set(OSQP_CODEGEN OFF CACHE BOOL "" FORCE)
set(OSQP_ENABLE_DERIVATIVES OFF CACHE BOOL "" FORCE)
set(OSQP_USE_FLOAT OFF CACHE BOOL "" FORCE)
set(FETCHCONTENT_SOURCE_DIR_QDLDL "${_qdldl_src}" CACHE PATH "" FORCE)

add_subdirectory("${_osqp_src}" "${CMAKE_BINARY_DIR}/osqp_build" EXCLUDE_FROM_ALL)

# The objects end up inside the task library, shared builds included.
foreach(_osqp_target OSQPLIB qdldlobject osqpstatic)
    if(TARGET ${_osqp_target})
        set_target_properties(${_osqp_target} PROPERTIES
            POSITION_INDEPENDENT_CODE ON
            C_VISIBILITY_PRESET hidden
        )
    endif()
endforeach()

add_library(osqp::osqp ALIAS osqpstatic)

# Keeps OSQP's symbols out of a shared task library's export table.
function(blitz_hide_osqp_symbols target)
    get_target_property(_type ${target} TYPE)
    if(NOT _type STREQUAL "SHARED_LIBRARY")
        return()
    endif()
    if(APPLE)
        target_link_options(${target} PRIVATE "LINKER:-unexported_symbol,_osqp_*"
                                              "LINKER:-unexported_symbol,_OSQP*"
                                              "LINKER:-unexported_symbol,_QDLDL_*")
    elseif(UNIX)
        target_link_options(${target} PRIVATE "LINKER:--exclude-libs,ALL")
    endif()
endfunction()
