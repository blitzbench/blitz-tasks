# Exposes Pinocchio header only as pinocchio::headers, together with Eigen and the Boost header libraries it needs,
# all from submodules (external/pinocchio, external/eigen, external/boost). The core algorithms (kinematics, RNEA,
# CRBA, ABA and their derivatives) are templates and need no compiled Pinocchio or Boost library.
#
# Pinocchio's own build generates config.hpp, deprecated.hpp and warning.hpp. This module supplies its own versions of
# them (cmake/pinocchio/), so Pinocchio's cmake/ submodule is not needed. The compile definitions match Pinocchio's
# pinocchio_headers interface target.
#
# Boost is the boostorg/boost superproject; only the libraries in BLITZ_PINOCCHIO_BOOST_LIBS need to be checked out.

include_guard(GLOBAL)

if(TARGET pinocchio::headers)
    return()
endif()

set(BLITZ_PINOCCHIO_BOOST_LIBS
    asio assert bind concept_check config container container_hash core detail foreach function_types fusion integer
    io iostreams iterator lexical_cast math move mp11 mpl predef preprocessor range serialization smart_ptr
    static_assert throw_exception type_index type_traits utility variant
)

get_filename_component(_ext "${CMAKE_CURRENT_LIST_DIR}/../../../external" ABSOLUTE)
set(_pin_src "${_ext}/pinocchio")

set(_boost_init "")
set(_boost_includes "")
foreach(_lib IN LISTS BLITZ_PINOCCHIO_BOOST_LIBS)
    string(APPEND _boost_init " libs/${_lib}")
    list(APPEND _boost_includes "${_ext}/boost/libs/${_lib}/include")
    if(NOT EXISTS "${_ext}/boost/libs/${_lib}/include/boost")
        set(_boost_missing TRUE)
    endif()
endforeach()

if(NOT EXISTS "${_pin_src}/include/pinocchio/multibody.hpp"
   OR NOT EXISTS "${_ext}/eigen/Eigen/Core" OR _boost_missing)
    message(FATAL_ERROR
        "Pinocchio, Eigen or Boost submodules not found.\n"
        "Run:  git submodule update --init external/pinocchio external/eigen external/boost\n"
        "      git -C external/boost submodule update --init --depth 1${_boost_init}")
endif()

file(STRINGS "${_pin_src}/package.xml" _pin_version_line REGEX "<version>")
string(REGEX MATCH "([0-9]+)\\.([0-9]+)\\.([0-9]+)" PIN_VERSION "${_pin_version_line}")
set(PIN_MAJOR ${CMAKE_MATCH_1})
set(PIN_MINOR ${CMAKE_MATCH_2})
set(PIN_PATCH ${CMAKE_MATCH_3})
set(_pin_gen "${CMAKE_BINARY_DIR}/pinocchio_generated")
configure_file("${CMAKE_CURRENT_LIST_DIR}/pinocchio/config.hpp.in" "${_pin_gen}/pinocchio/config.hpp" @ONLY)
configure_file("${CMAKE_CURRENT_LIST_DIR}/pinocchio/deprecated.hpp" "${_pin_gen}/pinocchio/deprecated.hpp" COPYONLY)
configure_file("${CMAKE_CURRENT_LIST_DIR}/pinocchio/warning.hpp" "${_pin_gen}/pinocchio/warning.hpp" COPYONLY)

add_library(blitz_pinocchio_headers INTERFACE)
target_include_directories(blitz_pinocchio_headers SYSTEM INTERFACE
    "${_pin_src}/include"
    "${_pin_gen}"
    "${_ext}/eigen"
    ${_boost_includes}
)
target_compile_definitions(blitz_pinocchio_headers INTERFACE
    PINOCCHIO_STATIC
    BOOST_MPL_LIMIT_LIST_SIZE=30
    BOOST_MPL_LIMIT_VECTOR_SIZE=30
    BOOST_MPL_CFG_NO_PREPROCESSED_HEADERS
    BOOST_FUSION_INVOKE_MAX_ARITY=12
    BOOST_ALL_NO_LIB
    EIGEN_MPL2_ONLY
    $<$<CXX_COMPILER_ID:MSVC>:NOMINMAX>
)
target_compile_options(blitz_pinocchio_headers INTERFACE $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
add_library(pinocchio::headers ALIAS blitz_pinocchio_headers)
